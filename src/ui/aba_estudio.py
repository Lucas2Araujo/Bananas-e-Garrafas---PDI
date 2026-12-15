"""Aba 1 do Estúdio PDI: controles de pipeline, esteira de 6 etapas, inspetor matemático e predição."""

import os
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.core.caracteristicas import (
    extrair_codigo_cadeia,
    extrair_haralick_glcm,
    extrair_lbp,
    extrair_momentos_hu,
    extrair_vetor_caracteristicas,
    gerar_histograma_lbp_10bins,
    gerar_visualizacao_forma_invariante,
)
from src.core.processamento import gerar_histograma_canal
from src.core.segmentacao import executar_pipeline_unificado
from src.core.validacao_metricas import DATASET_DIR, nomes_features
from src.core.validar_segmentacao import calcular_iou_dice
from src.esteira import MODELOS_DEMO_DIR, PRESETS_DEMO, carregar_modelo as carregar_modelo_demo
from src.experimentos.benchmark_pipelines import PRESETS_PIPELINES
from src.ui.renderizadores import (
    classificar_grupo_feature,
    exportar_imagem_300dpi,
    renderizar_figura_hu,
    renderizar_figura_pca_svm,
    renderizar_figura_vetor,
)
from src.ui.tema import IMG_EXTS, carregar_gt_para_arquivo, cv2_to_qpixmap
from src.ui.widgets import EtapaCard


class AbaEstudioMixin:
    """Constrói e controla a Aba 1 (Estúdio Visual: Pipeline + Inspetor + Predição + Webcam)."""

    def _construir_aba_estudio(self):
        layout = QHBoxLayout(self.tab_estudio)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # --- Sidebar Esquerda (Controles em ScrollArea) ---
        scroll_ctrl = QScrollArea()
        scroll_ctrl.setWidgetResizable(True)
        scroll_ctrl.setFixedWidth(295)
        scroll_ctrl.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_ctrl.setFrameShape(QFrame.Shape.NoFrame)

        ctrl_widget = QWidget()
        ctrl_widget.setMaximumWidth(276)
        ctrl_lay = QVBoxLayout(ctrl_widget)
        ctrl_lay.setContentsMargins(2, 2, 6, 2)
        ctrl_lay.setSpacing(6)

        # Bloco 0: Presets de Pipeline
        grp_preset = QGroupBox("0. Presets de Pipeline")
        lay_preset = QVBoxLayout(grp_preset)
        self.cmb_preset = QComboBox()
        self._preset_keys = [
            (spec["titulo"], f"demo:{chave}") for chave, spec in PRESETS_DEMO.items()
        ] + [
            ("C (Antes 256px — LBP)", "C_antes_256_morf5"),
            ("B (Antes 256px — Legado)", "B_antes_256_morf5"),
            ("A2 (Controle GRAY + Morf 7x7)", "A2_controle_GRAY_morf7"),
            ("A1 (Controle Canal S + Morf 21x21)", "A1_controle_S_morf21"),
            ("Personalizado", None),
        ]
        self.cmb_preset.addItems([lbl for lbl, _ in self._preset_keys])
        self.cmb_preset.currentIndexChanged.connect(self._ao_selecionar_preset)
        lay_preset.addWidget(self.cmb_preset)
        ctrl_lay.addWidget(grp_preset)

        # Bloco 1: ROI + Escala
        grp_roi = QGroupBox("1. Detecção de ROI && Escala")
        lay_roi = QVBoxLayout(grp_roi)
        self.cmb_roi = QComboBox()
        self.cmb_roi.addItems(["YOLO + Fallback PDI", "PDI Clássico", "Sem ROI"])
        self.cmb_roi.currentTextChanged.connect(self._agendar_recalculo)
        lay_roi.addWidget(QLabel("Método de ROI:"))
        lay_roi.addWidget(self.cmb_roi)

        self.lbl_pad = QLabel("Padding da ROI: 10%")
        self.sld_pad = QSlider(Qt.Orientation.Horizontal)
        self.sld_pad.setRange(0, 30)
        self.sld_pad.setValue(10)
        self.sld_pad.valueChanged.connect(lambda v: (self.lbl_pad.setText(f"Padding da ROI: {v}%"), self._agendar_recalculo()))
        lay_roi.addWidget(self.lbl_pad)
        lay_roi.addWidget(self.sld_pad)

        self.cmb_resize = QComboBox()
        self.cmb_resize.addItems(["Antes Seg (512px)", "Antes Seg (384px)", "Antes Seg (256px)", "Após Morf (256px)", "Sem Resize (Bruto)"])
        self.cmb_resize.setCurrentText("Antes Seg (512px)")
        self.cmb_resize.currentTextChanged.connect(self._agendar_recalculo)
        lay_roi.addWidget(QLabel("Normalização de Escala (Proporcional):"))
        lay_roi.addWidget(self.cmb_resize)
        ctrl_lay.addWidget(grp_roi)

        # Bloco 2: Pré-processamento
        grp_pre = QGroupBox("2. Cor && Pré-processamento")
        lay_pre = QVBoxLayout(grp_pre)
        self.cmb_canal = QComboBox()
        self.cmb_canal.addItems(["GRAY", "S", "V", "H", "R", "G", "B"])
        self.cmb_canal.setCurrentText("V")
        self.cmb_canal.currentTextChanged.connect(self._agendar_recalculo)
        lay_pre.addWidget(QLabel("Canal de Intensidade:"))
        lay_pre.addWidget(self.cmb_canal)

        self.lbl_gamma = QLabel("Correção Gama (γ): 2.0")
        self.sld_gamma = QSlider(Qt.Orientation.Horizontal)
        self.sld_gamma.setRange(2, 30)
        self.sld_gamma.setValue(20)
        self.sld_gamma.valueChanged.connect(lambda v: (self.lbl_gamma.setText(f"Correção Gama (γ): {v/10:.1f}"), self._agendar_recalculo()))
        lay_pre.addWidget(self.lbl_gamma)
        lay_pre.addWidget(self.sld_gamma)

        self.cmb_filtro = QComboBox()
        self.cmb_filtro.addItems(["Gaussiano", "Nenhum", "Mediana", "Bilateral"])
        self.cmb_filtro.setCurrentText("Mediana")
        self.cmb_filtro.currentTextChanged.connect(self._agendar_recalculo)
        lay_pre.addWidget(QLabel("Filtro Espacial:"))
        lay_pre.addWidget(self.cmb_filtro)

        self.lbl_fk = QLabel("Kernel do Filtro: 5x5")
        self.sld_fk = QSlider(Qt.Orientation.Horizontal)
        self.sld_fk.setRange(1, 15)
        self.sld_fk.setSingleStep(2)
        self.sld_fk.setValue(5)
        self.sld_fk.valueChanged.connect(self._ao_mudar_fk)
        lay_pre.addWidget(self.lbl_fk)
        lay_pre.addWidget(self.sld_fk)

        self.cmb_ordem_pre = QComboBox()
        self.cmb_ordem_pre.addItems(["Filtro → Gama", "Gama → Filtro"])
        self.cmb_ordem_pre.setCurrentText("Filtro → Gama")
        self.cmb_ordem_pre.currentTextChanged.connect(self._agendar_recalculo)
        lay_pre.addWidget(QLabel("Ordem Pré-processamento:"))
        lay_pre.addWidget(self.cmb_ordem_pre)
        ctrl_lay.addWidget(grp_pre)

        # Bloco 3: Segmentação
        grp_seg = QGroupBox("3. Segmentação")
        lay_seg = QVBoxLayout(grp_seg)
        self.cmb_seg = QComboBox()
        self.cmb_seg.addItems(["Otsu", "Adaptativa", "Watershed", "GrabCut"])
        self.cmb_seg.setCurrentText("Otsu")
        self.cmb_seg.currentTextChanged.connect(self._agendar_recalculo)
        lay_seg.addWidget(QLabel("Algoritmo:"))
        lay_seg.addWidget(self.cmb_seg)

        self.cmb_orient = QComboBox()
        self.cmb_orient.addItems(["Auto (Bordas)", "Normal", "Inverter"])
        self.cmb_orient.currentTextChanged.connect(self._agendar_recalculo)
        lay_seg.addWidget(QLabel("Orientação Objeto/Fundo:"))
        lay_seg.addWidget(self.cmb_orient)
        ctrl_lay.addWidget(grp_seg)

        # Bloco 4: Morfologia Matemática
        grp_morf = QGroupBox("4. Morfologia Matemática")
        lay_morf = QVBoxLayout(grp_morf)
        self.cmb_morf = QComboBox()
        self.cmb_morf.addItems(["Fechamento", "Nenhuma", "Abertura", "Fechamento + Abertura"])
        self.cmb_morf.setCurrentText("Fechamento")
        self.cmb_morf.currentTextChanged.connect(self._agendar_recalculo)
        lay_morf.addWidget(QLabel("Operação:"))
        lay_morf.addWidget(self.cmb_morf)

        self.lbl_mk = QLabel("Kernel Morfológico: 5x5")
        self.sld_mk = QSlider(Qt.Orientation.Horizontal)
        self.sld_mk.setRange(3, 21)
        self.sld_mk.setSingleStep(2)
        self.sld_mk.setValue(5)
        self.sld_mk.valueChanged.connect(self._ao_mudar_mk)
        lay_morf.addWidget(self.lbl_mk)
        lay_morf.addWidget(self.sld_mk)

        self.chk_region_filling = QCheckBox("Preencher Buracos (Region Filling)")
        self.chk_region_filling.setChecked(True)
        self.chk_region_filling.stateChanged.connect(self._agendar_recalculo)
        lay_morf.addWidget(self.chk_region_filling)
        ctrl_lay.addWidget(grp_morf)

        # Bloco 5: Features
        grp_feat = QGroupBox("5. Extratores (Classificador)")
        lay_feat = QVBoxLayout(grp_feat)
        lay_feat.setSpacing(4)
        self.chk_forma_inv = QCheckBox("Forma Invariante (11): Diff+Comp+Sol+AR")
        self.chk_forma_inv.setChecked(True)
        self.chk_lbp_roi = QCheckBox("LBP ROI Intacta — Textura (10)")
        self.chk_lbp_roi.setChecked(True)
        self.chk_chain = QCheckBox("Chain Legado — c/ Perímetro (19)")
        self.chk_chain.setChecked(False)
        self.chk_lbp = QCheckBox("LBP Legado — c/ bitwise_and (10)")
        self.chk_lbp.setChecked(False)
        self.chk_hu = QCheckBox("Momentos de Hu — Forma (7)")
        self.chk_har = QCheckBox("Haralick GLCM — Textura (4)")
        self.chk_gabor = QCheckBox("Filtros de Gabor — Textura (16)")
        for chk in (self.chk_forma_inv, self.chk_lbp_roi, self.chk_chain, self.chk_lbp, self.chk_hu, self.chk_har, self.chk_gabor):
            chk.stateChanged.connect(self._ao_alterar_extratores_manual)
            lay_feat.addWidget(chk)
        ctrl_lay.addWidget(grp_feat)

        ctrl_lay.addStretch()
        scroll_ctrl.setWidget(ctrl_widget)
        layout.addWidget(scroll_ctrl)

        # --- Área Direita: Esteira + Inspetor + Predição ---
        right_lay = QVBoxLayout()
        right_lay.setSpacing(10)

        esteira_box = QGroupBox("Esteira Interativa do Pipeline (clique em qualquer etapa para inspecionar)")
        esteira_scroll = QScrollArea()
        esteira_scroll.setWidgetResizable(True)
        esteira_scroll.setFixedHeight(196)
        esteira_scroll.setFrameShape(QFrame.Shape.NoFrame)

        esteira_inner = QWidget()
        esteira_row = QHBoxLayout(esteira_inner)
        esteira_row.setContentsMargins(4, 4, 4, 4)
        esteira_row.setSpacing(6)

        specs_cards = [
            ("img_entrada", "1. Entrada", "#475569"),
            ("roi_vis", "2. ROI", "#0284c7"),
            ("preproc_full", "3. Pré-proc", "#7c3aed"),
            ("mask_seg", "4. Máscara", "#d97706"),
            ("mask_final", "5. Morfologia", "#0d9488"),
            ("entrada_rf", "6. Entrada RF", "#16a34a"),
        ]
        self.cards: dict[str, EtapaCard] = {}
        for idx, (chave, titulo, cor) in enumerate(specs_cards):
            card = EtapaCard(chave, titulo, cor)
            card.clicked.connect(self._selecionar_etapa)
            self.cards[chave] = card
            esteira_row.addWidget(card)
            if idx < len(specs_cards) - 1:
                seta = QLabel("➜")
                seta.setStyleSheet("font-size: 16px; color: #94a3b8; font-weight: 800;")
                esteira_row.addWidget(seta)
        esteira_row.addStretch()
        esteira_scroll.setWidget(esteira_inner)

        eb_lay = QVBoxLayout(esteira_box)
        eb_lay.setContentsMargins(6, 8, 6, 4)
        eb_lay.addWidget(esteira_scroll)
        right_lay.addWidget(esteira_box)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        insp_box = QGroupBox("Inspetor Visual && Explicação Matemática")
        insp_lay = QVBoxLayout(insp_box)

        modo_row = QHBoxLayout()
        self.btn_m_vis = QPushButton("🔍 Visual")
        self.btn_m_hist = QPushButton("📊 Histograma")
        self.btn_m_geom = QPushButton("📐 Geometria")
        self.btn_m_heat = QPushButton("🔥 LBP + GLCM")
        self.btn_m_feat = QPushButton("🧬 Chain/LBP")
        self.btn_m_hu = QPushButton("🌀 Momentos Hu")
        self.btn_m_vec = QPushButton("📦 Vetor Final")
        self.btn_m_pca = QPushButton("🎯 PCA / SVM")
        for b, m in [
            (self.btn_m_vis, "visual"),
            (self.btn_m_hist, "hist"),
            (self.btn_m_geom, "geom"),
            (self.btn_m_heat, "heatmap"),
            (self.btn_m_feat, "features"),
            (self.btn_m_hu, "hu"),
            (self.btn_m_vec, "vetor"),
            (self.btn_m_pca, "pca_svm"),
        ]:
            b.setProperty("variant", "secondary")
            b.clicked.connect(lambda _=False, modo=m: self._mudar_modo_inspetor(modo))
            modo_row.addWidget(b)
        modo_row.addStretch()
        insp_lay.addLayout(modo_row)

        export_row = QHBoxLayout()
        self.btn_export_slide = QPushButton("💾 Exportar figura para slide (PNG)")
        self.btn_export_slide.setProperty("variant", "primary")
        self.btn_export_slide.clicked.connect(self._exportar_figura_slide)
        export_row.addWidget(self.btn_export_slide)
        self.lbl_export_status = QLabel("")
        self.lbl_export_status.setStyleSheet("color: #047857; font-size: 11px; font-weight: 600;")
        export_row.addWidget(self.lbl_export_status, stretch=1)
        insp_lay.addLayout(export_row)

        self.lbl_insp_img = QLabel("Selecione ou abra uma imagem")
        self.lbl_insp_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_insp_img.setMinimumHeight(250)
        self.lbl_insp_img.setStyleSheet("background-color: #0f172a; color: #94a3b8; border-radius: 8px;")
        insp_lay.addWidget(self.lbl_insp_img, stretch=1)

        self.tbl_vetor = QTableWidget(0, 3)
        self.tbl_vetor.setHorizontalHeaderLabels(["Feature", "Grupo", "Valor"])
        self.tbl_vetor.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl_vetor.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_vetor.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_vetor.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_vetor.setAlternatingRowColors(True)
        self.tbl_vetor.setMinimumHeight(250)
        self.tbl_vetor.setVisible(False)
        insp_lay.addWidget(self.tbl_vetor, stretch=1)

        self.lbl_math = QLabel("Fórmula e dados matemáticos da etapa selecionada aparecerão aqui.")
        self.lbl_math.setWordWrap(True)
        self.lbl_math.setStyleSheet(
            "background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; color: #1e293b; font-size: 12px;"
        )
        insp_lay.addWidget(self.lbl_math)
        splitter.addWidget(insp_box)

        pred_box = QGroupBox("Decisão do Classificador")
        pred_lay = QVBoxLayout(pred_box)

        self.lbl_pred_titulo = QLabel("Aguardando imagem...")
        self.lbl_pred_titulo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_pred_titulo.setStyleSheet(
            "background-color: #f8fafc; border: 2px solid #cbd5e1; border-radius: 10px; padding: 12px; font-size: 20px; font-weight: 800; color: #334155;"
        )
        pred_lay.addWidget(self.lbl_pred_titulo)

        pred_lay.addWidget(QLabel("🍾 Probabilidade Garrafa (0):"))
        self.bar_garrafa = QProgressBar()
        self.bar_garrafa.setRange(0, 100)
        self.bar_garrafa.setStyleSheet("QProgressBar::chunk { background-color: #2563eb; border-radius: 5px; }")
        pred_lay.addWidget(self.bar_garrafa)

        pred_lay.addWidget(QLabel("🍌 Probabilidade Banana (1):"))
        self.bar_banana = QProgressBar()
        self.bar_banana.setRange(0, 100)
        self.bar_banana.setStyleSheet("QProgressBar::chunk { background-color: #d97706; border-radius: 5px; }")
        pred_lay.addWidget(self.bar_banana)

        self.lbl_gt_badge = QLabel("GT (Gabarito): —")
        self.lbl_gt_badge.setStyleSheet(
            "background: #ecfeff; border: 1px solid #a5f3fc; color: #155e75; border-radius: 6px; padding: 6px 8px; font-weight: 700;"
        )
        pred_lay.addWidget(self.lbl_gt_badge)

        self.txt_rastreio = QTextEdit()
        self.txt_rastreio.setReadOnly(True)
        self.txt_rastreio.setMinimumHeight(170)
        pred_lay.addWidget(self.txt_rastreio, stretch=1)

        splitter.addWidget(pred_box)
        splitter.setSizes([640, 440])
        right_lay.addWidget(splitter, stretch=1)

        layout.addLayout(right_lay, stretch=1)
        self.cards[self.etapa_selecionada].set_selecionado(True)

    def _ao_mudar_fk(self, val: int):
        k = val if val % 2 == 1 else val + 1
        self.lbl_fk.setText(f"Kernel do Filtro: {k}x{k}")
        self._agendar_recalculo()

    def _ao_mudar_mk(self, val: int):
        k = val if val % 2 == 1 else val + 1
        self.lbl_mk.setText(f"Kernel Morfológico: {k}x{k}")
        self._agendar_recalculo()

    def _ao_selecionar_preset(self, idx: int):
        if idx < 0 or idx >= len(self._preset_keys):
            return
        _, chave = self._preset_keys[idx]
        if chave is None:
            return
        if chave.startswith("demo:"):
            dk = chave.split(":", 1)[1]
            if dk not in PRESETS_DEMO:
                return
            spec = PRESETS_DEMO[dk]
            self.cmb_modelo_topo.setCurrentIndex(1 if spec["tipo_modelo"] == "svm" else 0)
            if hasattr(self, "cmb_modelo_bench"):
                self.cmb_modelo_bench.setCurrentIndex(1 if spec["tipo_modelo"] == "svm" else 0)
            self.extratores_preset_ativos = tuple(spec["extratores"])
            self.features_selecionadas_ativas = (
                tuple(spec["features_selecionadas"]) if spec.get("features_selecionadas") else None
            )
            pkl = MODELOS_DEMO_DIR / f"{dk}.pkl"
            if pkl.exists():
                try:
                    import pickle as _pk
                    with open(pkl, "rb") as _f:
                        meta = _pk.load(_f)
                    if isinstance(meta, dict) and "modelo" in meta:
                        self.rf_modelo = meta["modelo"]
                        self.modelo_meta = meta
                        if meta.get("pca_viz") is not None:
                            self.pca_viz_atual = meta["pca_viz"]
                    else:
                        mod, _, _ = carregar_modelo_demo(pkl)
                        self.rf_modelo = mod
                        self.modelo_meta = {"tipo_modelo": spec["tipo_modelo"], "extratores": spec["extratores"], "features_selecionadas": spec.get("features_selecionadas")}
                except Exception:
                    pass
        elif chave in PRESETS_PIPELINES:
            spec = PRESETS_PIPELINES[chave]
            self.extratores_preset_ativos = None
            self.features_selecionadas_ativas = None
        else:
            return
        cfg = spec["cfg"]
        exts = set(spec["extratores"])

        self._carregando_preset = True
        try:
            self.cmb_roi.setCurrentText(cfg["modo_roi"])
            self.sld_pad.setValue(int(cfg["padding_roi"]))
            rpos = cfg.get("resize_pos", "nenhum")
            rmax = int(cfg.get("resize_max_lado") or 256)
            if rpos == "antes_seg":
                if rmax >= 512:
                    self.cmb_resize.setCurrentText("Antes Seg (512px)")
                elif rmax >= 384:
                    self.cmb_resize.setCurrentText("Antes Seg (384px)")
                else:
                    self.cmb_resize.setCurrentText("Antes Seg (256px)")
            elif rpos == "apos_morf":
                self.cmb_resize.setCurrentText("Após Morf (256px)")
            else:
                self.cmb_resize.setCurrentText("Sem Resize (Bruto)")
            self.cmb_canal.setCurrentText(cfg["canal"])
            self.sld_gamma.setValue(int(round(cfg["gamma"] * 10)))
            self.cmb_filtro.setCurrentText(cfg["filtro"])
            self.sld_fk.setValue(int(cfg["filtro_ksize"]))
            self.cmb_ordem_pre.setCurrentText(
                "Filtro → Gama" if cfg.get("ordem_preproc") == "filtro_gamma" else "Gama → Filtro"
            )
            self.cmb_seg.setCurrentText(cfg["metodo_seg"])
            self.cmb_orient.setCurrentText(cfg["orientacao"])
            self.cmb_morf.setCurrentText(cfg["morfologia"])
            self.sld_mk.setValue(int(cfg["morf_ksize"]))
            self.chk_region_filling.setChecked(bool(cfg.get("region_filling", False)))

            tem_forma_atomica = bool(exts & {"solidez", "compacidade", "chain_inv", "aspect_ratio", "excentricidade"})
            self.chk_forma_inv.setChecked("forma_inv" in exts or tem_forma_atomica)
            self.chk_lbp_roi.setChecked("lbp_roi" in exts)
            self.chk_chain.setChecked("chain" in exts)
            self.chk_lbp.setChecked("lbp" in exts)
            self.chk_hu.setChecked("hu" in exts)
            self.chk_har.setChecked("haralick" in exts)
            self.chk_gabor.setChecked("gabor" in exts)
        finally:
            self._carregando_preset = False
        self._agendar_recalculo()

    def _ao_alterar_extratores_manual(self):
        if not self._carregando_preset:
            self.extratores_preset_ativos = None
            self.features_selecionadas_ativas = None
        self._agendar_recalculo()

    def _extratores_ativos(self) -> tuple[str, ...]:
        if self.extratores_preset_ativos is not None:
            return self.extratores_preset_ativos
        ativos = []
        if self.chk_forma_inv.isChecked():
            ativos.append("forma_inv")
        if self.chk_lbp_roi.isChecked():
            ativos.append("lbp_roi")
        if self.chk_chain.isChecked():
            ativos.append("chain")
        if self.chk_lbp.isChecked():
            ativos.append("lbp")
        if self.chk_hu.isChecked():
            ativos.append("hu")
        if self.chk_har.isChecked():
            ativos.append("haralick")
        if self.chk_gabor.isChecked():
            ativos.append("gabor")
        return tuple(ativos) if ativos else ("forma_inv", "lbp_roi")

    def _cfg_pipeline_atual(self) -> dict:
        fk = self.sld_fk.value()
        fk = fk if fk % 2 == 1 else fk + 1
        mk = self.sld_mk.value()
        mk = mk if mk % 2 == 1 else mk + 1
        r_txt = self.cmb_resize.currentText()
        if r_txt.startswith("Antes"):
            if "512" in r_txt:
                resize_pos, resize_max = "antes_seg", 512
            elif "384" in r_txt:
                resize_pos, resize_max = "antes_seg", 384
            else:
                resize_pos, resize_max = "antes_seg", 256
        elif r_txt.startswith("Após"):
            resize_pos, resize_max = "apos_morf", 256
        else:
            resize_pos, resize_max = "nenhum", None
        ordem = "filtro_gamma" if self.cmb_ordem_pre.currentText().startswith("Filtro") else "gamma_filtro"
        return {
            "modo_roi": self.cmb_roi.currentText(),
            "padding_roi": self.sld_pad.value(),
            "canal": self.cmb_canal.currentText(),
            "gamma": self.sld_gamma.value() / 10.0,
            "filtro": self.cmb_filtro.currentText(),
            "filtro_ksize": fk,
            "ordem_preproc": ordem,
            "metodo_seg": self.cmb_seg.currentText(),
            "orientacao": self.cmb_orient.currentText(),
            "morfologia": self.cmb_morf.currentText(),
            "morf_ksize": mk,
            "region_filling": self.chk_region_filling.isChecked(),
            "resize_max_lado": resize_max,
            "resize_pos": resize_pos,
        }

    def _agendar_recalculo(self):
        if self._carregando_preset:
            return
        cfg = self._cfg_pipeline_atual()
        fill_txt = "+Fill" if cfg["region_filling"] else ""
        res_txt = f"Resize={cfg['resize_max_lado']}({cfg['resize_pos']})" if cfg["resize_max_lado"] else "Sem Resize"
        self.lbl_cfg_herdado.setText(
            f"ROI={cfg['modo_roi']} | {res_txt} | Canal={cfg['canal']} | γ={cfg['gamma']:.1f} | "
            f"Filtro={cfg['filtro']}({cfg['filtro_ksize']}) | Seg={cfg['metodo_seg']} | "
            f"Morf={cfg['morfologia']}({cfg['morf_ksize']}){fill_txt} | Features={', '.join(self._extratores_ativos())}"
        )
        if not self.timer_webcam.isActive():
            self.timer_recalc.start(100)

    def _carregar_dataset_inicial(self):
        self.lista_imagens = []
        for sub in ("organico", "reciclavel"):
            pasta = DATASET_DIR / sub
            if pasta.exists():
                for p in sorted(pasta.iterdir()):
                    if p.suffix.lower() in IMG_EXTS:
                        self.lista_imagens.append(p)
        if self.lista_imagens:
            self._carregar_arquivo(str(self.lista_imagens[0]), indice=0)
        self._agendar_recalculo()

    def _abrir_imagem_dialog(self):
        pasta_ini = str(DATASET_DIR) if DATASET_DIR.exists() else str(Path.cwd())
        caminho, _ = QFileDialog.getOpenFileName(
            self, "Escolher Imagem", pasta_ini, "Imagens (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if not caminho:
            return
        if self.timer_webcam.isActive():
            self._alternar_webcam()
        pasta = Path(caminho).parent
        self.lista_imagens = [p for p in sorted(pasta.iterdir()) if p.suffix.lower() in IMG_EXTS]
        idx = self.lista_imagens.index(Path(caminho)) if Path(caminho) in self.lista_imagens else -1
        self._carregar_arquivo(caminho, indice=idx)

    def _navegar_imagem(self, delta: int):
        if not self.lista_imagens:
            return
        if self.timer_webcam.isActive():
            self._alternar_webcam()
        self.indice_img = (self.indice_img + delta) % len(self.lista_imagens)
        self._carregar_arquivo(str(self.lista_imagens[self.indice_img]), indice=self.indice_img)

    def _carregar_arquivo(self, caminho: str, indice: int = -1):
        img = cv2.imread(caminho)
        if img is None:
            QMessageBox.warning(self, "Erro", f"Não foi possível abrir:\n{caminho}")
            return
        self.caminho_atual = caminho
        self.indice_img = indice
        self.img_bgr_atual = img
        self.gt_mask_atual = carregar_gt_para_arquivo(caminho)
        h, w = img.shape[:2]
        pos_txt = f" [{indice + 1}/{len(self.lista_imagens)}]" if indice >= 0 else ""
        self.lbl_arquivo.setText(f"📄 {os.path.basename(caminho)} ({w}x{h}px){pos_txt}")
        self._executar_e_renderizar()

    def _executar_e_renderizar(self):
        if self.img_bgr_atual is None:
            return
        cfg = self._cfg_pipeline_atual()
        res = executar_pipeline_unificado(self.img_bgr_atual, **cfg)
        self.ultimo_res = res

        orient_badge = "Invertido" if res["foi_invertida"] else "Normal"
        lim_txt = f"T={res['limiar_otsu']:.0f} • " if res["limiar_otsu"] is not None else ""
        delta_px = res["px_depois_morf"] - res["px_antes_morf"]
        sinal = "+" if delta_px >= 0 else ""

        self.cards["img_entrada"].atualizar(res["img_entrada"], f"{self.img_bgr_atual.shape[1]}x{self.img_bgr_atual.shape[0]}")
        self.cards["roi_vis"].atualizar(res["roi_vis"], res["label_roi"])
        self.cards["preproc_full"].atualizar(res["preproc_full"], f"{cfg['canal']} • γ={cfg['gamma']:.1f} • {cfg['filtro']}")
        self.cards["mask_seg"].atualizar(res["mask_seg"], f"{cfg['metodo_seg']} • {lim_txt}{orient_badge}")
        fill_badge = " + Fill" if cfg["region_filling"] else ""
        self.cards["mask_final"].atualizar(res["mask_final"], f"{cfg['morfologia']}{fill_badge} ({sinal}{delta_px} px)")
        self.cards["entrada_rf"].atualizar(res["entrada_rf"], f"Área: {res['pct_cobertura']:.1f}%")

        self._atualizar_predicao(cfg, res)
        self._atualizar_inspetor()

    def _selecionar_etapa(self, chave: str):
        self.etapa_selecionada = chave
        for k, card in self.cards.items():
            card.set_selecionado(k == chave)
        self._atualizar_inspetor()

    def _mudar_modo_inspetor(self, modo: str):
        self.modo_inspetor = modo
        self._atualizar_inspetor()

    def _exportar_figura_slide(self):
        if self._ultima_img_inspetor is None:
            QMessageBox.information(self, "Exportar", "Carregue uma imagem antes de exportar a figura.")
            return
        out_dir = Path(__file__).resolve().parents[2] / "resultados" / "slides_export"
        stem = Path(self.caminho_atual).stem if self.caminho_atual else "webcam"
        out_path = exportar_imagem_300dpi(
            self._ultima_img_inspetor, out_dir, stem, self.modo_inspetor, self._ultimo_titulo_export
        )
        self.lbl_export_status.setText(f"✅ Salvo (300 DPI): resultados/slides_export/{out_path.name}")

    def _atualizar_inspetor(self):
        if self.ultimo_res is None:
            return
        res = self.ultimo_res
        cfg = self._cfg_pipeline_atual()
        nome_arq = Path(self.caminho_atual).name if self.caminho_atual else "Webcam"

        self.lbl_insp_img.setVisible(self.modo_inspetor != "vetor")
        self.tbl_vetor.setVisible(self.modo_inspetor == "vetor")

        if self.modo_inspetor == "hist":
            hist_img = gerar_histograma_canal(
                res["preproc_roi"],
                nome_canal=f"Canal {cfg['canal']} (pós-Gama/Filtro)",
                cor=(37, 99, 235),
                max_val=256,
                mostrar_otsu=True,
            )
            hist_bgr = cv2.cvtColor(hist_img, cv2.COLOR_RGB2BGR)
            self._ultima_img_inspetor = hist_bgr
            self._ultimo_titulo_export = f"Histograma Canal {cfg['canal']} — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(hist_bgr, 600, 320))
        elif self.modo_inspetor == "geom":
            geom_bgr, g_info, _ = gerar_visualizacao_forma_invariante(res["mask_feat"])
            self._ultima_img_inspetor = geom_bgr
            self._ultimo_titulo_export = f"Geometria Invariante — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(geom_bgr, 620, 320))
            self.lbl_math.setText(
                f"<b>📐 Explicabilidade Geométrica (Pipeline C — Invariante à Escala e Rotação):</b><br>"
                f"• <b>Solidez</b> = Área / Área(ConvexHull) = <b>{g_info['solidez']:.4f}</b> "
                f"(região vermelha = concavidade; banana curva tem Solidez menor, garrafa reta tende a ~1.0).<br>"
                f"• <b>Compacidade</b> = P² / A = <b>{g_info['compacidade']:.2f}</b> "
                f"(círculo perfeito ≈ 12.57; quanto maior, mais alongado ou irregular é o contorno).<br>"
                f"• <b>Aspect Ratio (minAreaRect azul)</b> = min(w,h)/max(w,h) = <b>{g_info['aspect_ratio']:.4f}</b> "
                f"(independe do ângulo do objeto; 1.0 = quadrado, valores baixos = alongado)."
            )
            return
        elif self.modo_inspetor == "heatmap":
            roi_f = res["roi_bgr_feat"]
            mask_f = res["mask_feat"]
            gray_roi = cv2.cvtColor(roi_f, cv2.COLOR_BGR2GRAY)
            lbp_res = extrair_lbp(gray_roi, mask_f)
            har_res = extrair_haralick_glcm(gray_roi, mask_f)
            mapa_bgr = cv2.resize(cv2.cvtColor(lbp_res["mapa_lbp"], cv2.COLOR_RGB2BGR), (300, 240))
            glcm_bgr = cv2.resize(cv2.cvtColor(har_res["img_heatmap"], cv2.COLOR_RGB2BGR), (240, 240))
            cv2.putText(mapa_bgr, "Mapa Espacial LBP (INFERNO)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(glcm_bgr, "GLCM Media 4-dir (VIRIDIS)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            sep = np.full((240, 8, 3), 15, dtype=np.uint8)
            combo = np.hstack([mapa_bgr, sep, glcm_bgr])
            self._ultima_img_inspetor = combo
            self._ultimo_titulo_export = f"Textura LBP + GLCM 4 Direcoes — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(combo, 640, 300))
            m = har_res["metricas"]
            self.lbl_math.setText(
                f"<b>🔥 Mapas de Calor de Textura (LBP Espacial + GLCM Invariante à Rotação — 4 direções: 0°, 45°, 90°, 135°):</b><br>"
                f"• <b>Mapa LBP (esquerda)</b>: cada pixel codifica micro-bordas/vincos/reflexos na vizinhança 3×3.<br>"
                f"• <b>Heatmap GLCM média (direita)</b>: concentração na diagonal = superfície homogênea. "
                f"<b>Contraste</b>={m['Contraste']:.2f} | <b>Dissim.</b>={m['Dissimilaridade']:.2f} | "
                f"<b>Homog.</b>={m['Homogeneidade']:.3f} | <b>Energia</b>={m['Energia']:.3f} | "
                f"<b>ASM</b>={m['ASM']:.4f} | <b>Correlação</b>={m['Correlacao']:.3f}."
            )
            return
        elif self.modo_inspetor == "features":
            ativos = self._extratores_ativos()
            roi_f = res["roi_bgr_feat"]
            mask_f = res["mask_feat"]
            if "forma_inv" in ativos or "lbp_roi" in ativos:
                _, _, h_diff_rgb = gerar_visualizacao_forma_invariante(mask_f)
                _, lbp10_rgb = gerar_histograma_lbp_10bins(roi_f, mask_f, sem_bitwise_previo=("lbp_roi" in ativos))
                h_img = cv2.resize(cv2.cvtColor(h_diff_rgb, cv2.COLOR_RGB2BGR), (310, 220))
                l_img = cv2.resize(cv2.cvtColor(lbp10_rgb, cv2.COLOR_RGB2BGR), (310, 220))
            else:
                cadeia = extrair_codigo_cadeia(mask_f)
                gray_m = cv2.cvtColor(cv2.bitwise_and(roi_f, roi_f, mask=mask_f), cv2.COLOR_BGR2GRAY)
                lbp = extrair_lbp(gray_m, mask_f)
                h_img = cv2.resize(cv2.cvtColor(cadeia["img_histograma"], cv2.COLOR_RGB2BGR), (310, 220))
                l_img = cv2.resize(cv2.cvtColor(lbp["img_histograma"], cv2.COLOR_RGB2BGR), (310, 220))
            combo = np.hstack([h_img, l_img])
            self._ultima_img_inspetor = combo
            self._ultimo_titulo_export = f"Descritores Chain/LBP — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(combo, 640, 300))
        elif self.modo_inspetor == "hu":
            hu_res = extrair_momentos_hu(res["mask_feat"])
            hu_log = hu_res["log"]
            hu_bgr = renderizar_figura_hu(hu_log, titulo_img=nome_arq)
            self._ultima_img_inspetor = hu_bgr
            self._ultimo_titulo_export = f"Momentos de Hu (Escala Log) — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(hu_bgr, 640, 320))
            vals_str = " | ".join([f"<b>φ{i+1}</b>={v:.3f}" for i, v in enumerate(hu_log)])
            self.lbl_math.setText(
                f"<b>🌀 7 Momentos Invariantes de Hu (Escala Log — Invariantes a Translação, Escala e Rotação):</b><br>"
                f"{vals_str}<br>"
                f"<b>Legenda:</b> "
                f"<span style='color:#2563eb'><b>φ₁</b>: espalhamento/inércia</span> · "
                f"<span style='color:#0891b2'><b>φ₂</b>: alongamento</span> · "
                f"<span style='color:#7c3aed'><b>φ₃–φ₆</b>: assimetria</span> · "
                f"<span style='color:#dc2626'><b>φ₇</b>: reflexão (muda de sinal em espelhamento)</span>."
            )
            return
        elif self.modo_inspetor == "vetor":
            ativos = self._extratores_ativos()
            nomes_all = nomes_features(ativos)
            vetor_all = extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=ativos)
            sel = self.features_selecionadas_ativas
            if sel:
                idx_map = {n: i for i, n in enumerate(nomes_all)}
                sel_idxs = [idx_map[f] for f in sel if f in idx_map]
                nomes = [nomes_all[i] for i in sel_idxs]
                vetor = vetor_all[sel_idxs]
            else:
                nomes, vetor = nomes_all, vetor_all
            self.tbl_vetor.setRowCount(len(nomes))
            n_forma, n_tex = 0, 0
            for idx, (nm, val) in enumerate(zip(nomes, vetor)):
                grp = classificar_grupo_feature(nm)
                if grp == "Forma":
                    n_forma += 1
                else:
                    n_tex += 1
                self.tbl_vetor.setItem(idx, 0, QTableWidgetItem(nm))
                self.tbl_vetor.setItem(idx, 1, QTableWidgetItem(grp))
                it_val = QTableWidgetItem(f"{float(val):.5f}")
                it_val.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.tbl_vetor.setItem(idx, 2, it_val)
            self._ultima_img_inspetor = renderizar_figura_vetor(nomes, vetor, titulo_img=nome_arq)
            self._ultimo_titulo_export = f"Vetor Final ({len(nomes)} features) — {nome_arq}"
            self.lbl_math.setText(
                f"<b>📦 Vetor Final Concatenado (Entrada do Classificador):</b> "
                f"<b>{len(nomes)} features</b> no total — "
                f"<span style='color:#2563eb'><b>{n_forma} de Forma</b></span> + "
                f"<span style='color:#9333ea'><b>{n_tex} de Textura</b></span> "
                f"(Extratores ativos: <code>{', '.join(ativos)}</code>). "
                f"Use o botão acima para exportar o gráfico completo deste vetor em 300 DPI."
            )
            return
        elif self.modo_inspetor == "pca_svm":
            if self.pca_viz_atual is None:
                self._ultima_img_inspetor = None
                self.lbl_insp_img.setPixmap(self.lbl_insp_img.pixmap())
                self.lbl_insp_img.setText("Execute '🧠 Treinar Modelo Atual' ou '▶ Executar Benchmark Completo' (SVM) para gerar a Nuvem PCA 2D.")
                self.lbl_math.setText("<b>🎯 Nuvem PCA 2D + Fronteira SVM RBF:</b> nenhuma projeção PCA carregada ainda.")
                return
            pca_bgr = renderizar_figura_pca_svm(
                self.pca_viz_atual,
                x_atual=self._ultimo_x_vetor,
                pred_atual=self._ultima_pred,
                conf_atual=self._ultima_conf,
                titulo_extra=nome_arq,
            )
            self._ultima_img_inspetor = pca_bgr
            self._ultimo_titulo_export = f"Nuvem PCA 2D SVM RBF — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(pca_bgr, 660, 340))
            v1 = self.pca_viz_atual.get("var1", 0.0)
            v2 = self.pca_viz_atual.get("var2", 0.0)
            nd = self.pca_viz_atual.get("n_dims", 13)
            self.lbl_math.setText(
                f"<b>🎯 Espaço PCA 2D ({nd} features → {v1 + v2:.1f}% da variância) + Fronteira Curva SVM (RBF):</b><br>"
                f"A estrela mostra onde <b>{nome_arq}</b> caiu em relação às 569 amostras do dataset. "
                f"Fundo <span style='color:#1E4E79'><b>azul</b></span> = zona Garrafa PET; fundo <span style='color:#C98A1A'><b>âmbar</b></span> = zona Banana; "
                f"linha sólida preta = limiar de decisão."
            )
            return
        else:
            mat = res.get(self.etapa_selecionada)
            self._ultima_img_inspetor = mat
            self._ultimo_titulo_export = f"Etapa {self.etapa_selecionada} — {nome_arq}"
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(mat, 600, 320))

        chave = self.etapa_selecionada
        if chave == "img_entrada":
            h, w = res["img_entrada"].shape[:2]
            txt = f"<b>1. Entrada:</b> Imagem RGB de {w}×{h} pixels ({w*h:,} pixels totais). Clique nas etapas ao lado para acompanhar cada transformação matemática."
        elif chave == "roi_vis":
            x, y, rw, rh = res["rect_roi"]
            txt = f"<b>2. ROI ({res['label_roi']}):</b> Retângulo (x={x}, y={y}, w={rw}, h={rh}) com padding {cfg['padding_roi']}%. Reduz ruído de fundo antes da segmentação."
        elif chave == "preproc_full":
            txt = (
                f"<b>3. Pré-processamento:</b> Canal <b>{cfg['canal']}</b> → Correção Gama <code>s = 255·(r/255)^(1/{cfg['gamma']:.1f})</code> "
                f"(Média: {res['media_antes']:.1f} → {res['media_depois']:.1f} | Desvio: {res['std_antes']:.1f} → {res['std_depois']:.1f}) "
                f"→ Filtro <b>{cfg['filtro']} {cfg['filtro_ksize']}×{cfg['filtro_ksize']}</b>."
            )
        elif chave == "mask_seg":
            lim_str = f"Limiar ótimo de Otsu <b>T = {res['limiar_otsu']:.0f}</b> (maximiza variância inter-classe σ²_B). " if res["limiar_otsu"] is not None else ""
            inv_str = "INVERTIDA" if res["foi_invertida"] else "MANTIDA"
            txt = (
                f"<b>4. Segmentação ({cfg['metodo_seg']}):</b> {lim_str}"
                f"Heurística de Bordas (<b>{cfg['orientacao']}</b>): {res['pct_borda']:.1f}% das bordas externas estavam brancas → Máscara <b>{inv_str}</b>."
            )
        elif chave == "mask_final":
            delta = res["px_depois_morf"] - res["px_antes_morf"]
            fill_info = " + <b>Region Filling</b> (preenchimento de buracos internos)" if cfg["region_filling"] else ""
            txt = (
                f"<b>5. Morfologia ({cfg['morfologia']} {cfg['morf_ksize']}×{cfg['morf_ksize']}){fill_info}:</b> "
                f"Pixels ativos antes = {res['px_antes_morf']:,} → depois = {res['px_depois_morf']:,} "
                f"(<b>{delta:+,} px</b>). Fechamento (Dilatação → Erosão) tapa buracos internos; Abertura remove ruídos isolados."
            )
        else:
            h, w = res["img_entrada"].shape[:2]
            txt = (
                f"<b>6. Entrada do Classificador:</b> <code>bitwise_and(Imagem, Máscara)</code> — "
                f"a máscara ocupa <b>{res['pct_cobertura']:.1f}% da foto inteira</b> ({res['px_depois_morf']:,} de {w*h:,} px totais). "
                f"Note: isso é a fração do quadro total (fundo + objeto); para saber se cobriu 100% do objeto, olhe o <b>IoU</b> ao lado!"
            )
        self.lbl_math.setText(txt)

    def _atualizar_predicao(self, cfg: dict, res: dict):
        mask = res["mask_final"]

        if self.gt_mask_atual is not None and self.gt_mask_atual.shape == mask.shape:
            iou, dice = calcular_iou_dice(mask, self.gt_mask_atual)
            self.lbl_gt_badge.setText(f"✅ GT Encontrado — IoU: {iou:.4f}  |  Dice: {dice:.4f}")
        else:
            self.lbl_gt_badge.setText("ℹ️ Sem máscara GT (Gabarito) cadastrada para esta imagem.")

        if self.rf_modelo is None:
            self.lbl_pred_titulo.setText("⚠️ Treine o Classificador")
            self.bar_garrafa.setValue(0)
            self.bar_banana.setValue(0)
            self.txt_rastreio.setPlainText("Clique em '🧠 Treinar Modelo Atual' na barra superior para ativar a classificação.")
            return

        ativos = self._extratores_ativos()
        x = extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=ativos).reshape(1, -1)
        self._ultimo_x_vetor = x[0].copy()
        n_esperado = getattr(self.rf_modelo, "n_features_in_", None)
        if n_esperado is not None and x.shape[1] != n_esperado:
            self._ultima_pred = None
            self._ultima_conf = None
            self.lbl_pred_titulo.setText("⚠️ Re-treine para estes extratores")
            self.bar_garrafa.setValue(0)
            self.bar_banana.setValue(0)
            self.txt_rastreio.setPlainText(
                f"Os extratores marcados ({', '.join(ativos)}) geram {x.shape[1]} features,\n"
                f"mas o modelo salvo espera {n_esperado}.\n"
                "Clique em '🧠 Treinar Modelo Atual' na barra superior."
            )
            return

        probs = self.rf_modelo.predict_proba(x)[0]
        p_garrafa = float(probs[0]) * 100.0
        p_banana = float(probs[1]) * 100.0
        pred = int(probs.argmax())
        self._ultima_pred = pred
        self._ultima_conf = p_banana if pred == 1 else p_garrafa

        if pred == 1:
            self.lbl_pred_titulo.setText(f"🍌 BANANA (1) — {p_banana:.1f}%")
            self.lbl_pred_titulo.setStyleSheet(
                "background-color: #fef3c7; border: 2px solid #d97706; border-radius: 10px; padding: 12px; font-size: 20px; font-weight: 800; color: #92400e;"
            )
        else:
            self.lbl_pred_titulo.setText(f"🍾 GARRAFA (0) — {p_garrafa:.1f}%")
            self.lbl_pred_titulo.setStyleSheet(
                "background-color: #dbeafe; border: 2px solid #2563eb; border-radius: 10px; padding: 12px; font-size: 20px; font-weight: 800; color: #1e3a8a;"
            )

        self.bar_garrafa.setValue(int(round(p_garrafa)))
        self.bar_garrafa.setFormat(f"{p_garrafa:.1f}%")
        self.bar_banana.setValue(int(round(p_banana)))
        self.bar_banana.setFormat(f"{p_banana:.1f}%")

        nomes_all = nomes_features(ativos)
        sel = self.features_selecionadas_ativas
        if sel:
            idx_map = {n: i for i, n in enumerate(nomes_all)}
            sel_idxs = [idx_map[f] for f in sel if f in idx_map]
            nomes = [nomes_all[i] for i in sel_idxs]
            vals_exibir = x[0][sel_idxs]
        else:
            nomes = nomes_all
            vals_exibir = x[0]
        nome_arq = os.path.basename(self.caminho_atual) if self.caminho_atual else "Webcam Live"
        fill_pipe = "+Fill" if cfg["region_filling"] else ""
        linhas = [
            f"Arquivo: {nome_arq}",
            f"Pipeline: {cfg['modo_roi']} -> {cfg['canal']} (γ={cfg['gamma']:.1f}) -> {cfg['filtro']}({cfg['filtro_ksize']}) -> {cfg['metodo_seg']} -> {cfg['morfologia']}({cfg['morf_ksize']}){fill_pipe}",
            f"Máscara: {res['px_depois_morf']:,} px ativos ({res['pct_cobertura']:.1f}%)",
            "",
            f"Vetor extraído ({len(nomes)} features):",
        ]
        for i in range(0, len(nomes), 3):
            par = [f"{n}={v:.3f}" for n, v in zip(nomes[i : i + 3], vals_exibir[i : i + 3])]
            linhas.append("  " + " | ".join(par))
        self.txt_rastreio.setPlainText("\n".join(linhas))

    def _alternar_webcam(self):
        if self.timer_webcam.isActive():
            self.timer_webcam.stop()
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.btn_webcam.setText("📹 Webcam Live")
            self.btn_webcam.setProperty("variant", "success")
            self.btn_webcam.style().unpolish(self.btn_webcam)
            self.btn_webcam.style().polish(self.btn_webcam)
            return

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            QMessageBox.warning(self, "Webcam", "Nenhuma câmera encontrada no índice 0.")
            return

        self.caminho_atual = None
        self.gt_mask_atual = None
        self._ultimo_t_frame = time.perf_counter()
        self.btn_webcam.setText("⏹ Parar Webcam")
        self.btn_webcam.setProperty("variant", "danger")
        self.btn_webcam.style().unpolish(self.btn_webcam)
        self.btn_webcam.style().polish(self.btn_webcam)
        self.timer_webcam.start(66)

    def _tick_webcam(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        agora = time.perf_counter()
        fps = 1.0 / max(agora - self._ultimo_t_frame, 1e-4)
        self._ultimo_t_frame = agora
        self.img_bgr_atual = frame
        self.lbl_arquivo.setText(f"🔴 WEBCAM LIVE — {frame.shape[1]}x{frame.shape[0]}px | {fps:.1f} FPS")
        self._executar_e_renderizar()
