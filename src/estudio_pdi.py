import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark_pipelines import PRESETS_PIPELINES
from caracteristicas import (
    extrair_codigo_cadeia,
    extrair_haralick_glcm,
    extrair_lbp,
    extrair_vetor_caracteristicas,
    gerar_histograma_lbp_10bins,
    gerar_visualizacao_forma_invariante,
)
from processamento import gerar_histograma_canal
from segmentacao import executar_pipeline_unificado
from validacao_metricas import (
    DATASET_DIR,
    _criar_classificador,
    avaliar_modelo_cv,
    executar_validacao_pipeline,
    extrair_dataset_pipeline,
    nomes_features,
)
from validar_segmentacao import calcular_iou_dice

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STYLESHEET = """
QMainWindow, QWidget {
    background-color: #f1f5f9;
    color: #0f172a;
    font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #cbd5e1;
    background: #f1f5f9;
    border-radius: 8px;
}
QTabBar::tab {
    background: #e2e8f0;
    color: #334155;
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #1d4ed8;
    border: 1px solid #cbd5e1;
    border-bottom: none;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 700;
    color: #1e293b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #1d4ed8;
}
QPushButton {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QPushButton:disabled {
    background-color: #94a3b8;
}
QPushButton[variant="secondary"] {
    background-color: #e2e8f0;
    color: #1e293b;
}
QPushButton[variant="secondary"]:hover {
    background-color: #cbd5e1;
}
QPushButton[variant="success"] {
    background-color: #16a34a;
}
QPushButton[variant="success"]:hover {
    background-color: #15803d;
}
QPushButton[variant="danger"] {
    background-color: #dc2626;
}
QPushButton[variant="danger"]:hover {
    background-color: #b91c1c;
}
QComboBox {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
}
QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background-color: #e2e8f0;
    text-align: center;
    font-weight: 700;
    height: 22px;
}
QTextEdit {
    background-color: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    padding: 8px;
    font-family: "Consolas", "Fira Code", monospace;
    font-size: 12px;
}
"""


def cv2_to_qpixmap(img: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    """Converte matriz OpenCV (Gray ou BGR/RGB) para QPixmap mantendo proporção."""
    if img is None or img.size == 0:
        return QPixmap()
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def carregar_gt_para_arquivo(caminho_img: str | None) -> np.ndarray | None:
    """Tenta localizar a máscara GT correspondente em dataset/masks/{reciclavel,organico}."""
    if not caminho_img:
        return None
    stem = Path(caminho_img).stem
    for sub in ("organico", "reciclavel"):
        cand = DATASET_DIR / "masks" / sub / f"{stem}.png"
        if cand.exists():
            return cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
    return None


class EtapaCard(QFrame):
    """Card clicável da esteira do pipeline."""

    clicked = Signal(str)

    def __init__(self, chave: str, titulo: str, cor_badge: str):
        super().__init__()
        self.chave = chave
        self.cor_badge = cor_badge
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(154)
        self.setMinimumHeight(172)
        self._selecionado = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.lbl_titulo = QLabel(titulo)
        self.lbl_titulo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_titulo.setStyleSheet(
            f"background-color: {cor_badge}; color: white; border-radius: 5px; padding: 3px 6px; font-weight: 700; font-size: 11px;"
        )
        layout.addWidget(self.lbl_titulo)

        self.lbl_img = QLabel("Sem imagem")
        self.lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_img.setFixedSize(140, 98)
        self.lbl_img.setStyleSheet("background-color: #0f172a; color: #94a3b8; border-radius: 6px; font-size: 11px;")
        layout.addWidget(self.lbl_img)

        self.lbl_badge = QLabel("—")
        self.lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_badge.setWordWrap(True)
        self.lbl_badge.setStyleSheet("color: #475569; font-size: 11px; font-weight: 600;")
        layout.addWidget(self.lbl_badge)

        self.set_selecionado(False)

    def set_selecionado(self, ativo: bool):
        self._selecionado = ativo
        borda = "2px solid #2563eb" if ativo else "1px solid #cbd5e1"
        bg = "#eff6ff" if ativo else "#ffffff"
        self.setStyleSheet(f"EtapaCard {{ background-color: {bg}; border: {borda}; border-radius: 10px; }}")

    def atualizar(self, img: np.ndarray | None, badge: str):
        if img is not None:
            self.lbl_img.setPixmap(cv2_to_qpixmap(img, 136, 94))
            self.lbl_img.setText("")
        else:
            self.lbl_img.clear()
            self.lbl_img.setText("Sem imagem")
        self.lbl_badge.setText(badge)

    def mousePressEvent(self, event):
        self.clicked.emit(self.chave)
        super().mousePressEvent(event)


class BenchmarkWorker(QThread):
    """Thread para executar o benchmark completo sem congelar a interface."""

    concluido = Signal(dict)

    def __init__(self, cfg_pipeline: dict, extratores: tuple[str, ...], modo_experimento: str, tipo_modelo: str):
        super().__init__()
        self.cfg_pipeline = cfg_pipeline
        self.extratores = extratores
        self.modo_experimento = modo_experimento
        self.tipo_modelo = tipo_modelo

    def run(self):
        res = executar_validacao_pipeline(
            cfg_pipeline=self.cfg_pipeline,
            extratores=self.extratores,
            modo_experimento=self.modo_experimento,
            tipo_modelo=self.tipo_modelo,
        )
        self.concluido.emit(res)


class EstudioPDIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Estúdio Visual PDI — Bananas vs Garrafas (Pipeline Unificado)")
        self.resize(1460, 880)
        self.setStyleSheet(STYLESHEET)

        # Estado da aplicação
        self.lista_imagens: list[Path] = []
        self.indice_img: int = -1
        self.caminho_atual: str | None = None
        self.img_bgr_atual: np.ndarray | None = None
        self.gt_mask_atual: np.ndarray | None = None
        self.ultimo_res: dict | None = None
        self.etapa_selecionada: str = "entrada_rf"
        self.modo_inspetor: str = "visual"  # "visual", "hist", "features"

        # Modelo Classificador (RF ou SVM)
        self.rf_modelo = None
        self.modelo_meta: dict = {}
        self._carregar_modelo_salvo()
        self._carregando_preset = False

        # Webcam Live
        self.cap: cv2.VideoCapture | None = None
        self.timer_webcam = QTimer(self)
        self.timer_webcam.timeout.connect(self._tick_webcam)
        self._ultimo_t_frame = time.perf_counter()

        # Debounce para sliders
        self.timer_recalc = QTimer(self)
        self.timer_recalc.setSingleShot(True)
        self.timer_recalc.timeout.connect(self._executar_e_renderizar)

        self._worker_bench: BenchmarkWorker | None = None

        self._construir_ui()
        self._carregar_dataset_inicial()

    def _carregar_modelo_salvo(self):
        for nome_arq in ("modelo_pdi.pkl", "modelo_rf.pkl"):
            caminho = DATASET_DIR / nome_arq
            if caminho.exists():
                try:
                    with open(caminho, "rb") as f:
                        obj = pickle.load(f)
                    if isinstance(obj, dict) and "modelo" in obj:
                        self.rf_modelo = obj["modelo"]
                        self.modelo_meta = obj
                    else:
                        self.rf_modelo = obj
                        self.modelo_meta = {"tipo_modelo": "rf", "extratores": None}
                    return
                except Exception:
                    self.rf_modelo = None
                    self.modelo_meta = {}

    def _construir_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(10)

        # --- Barra Superior ---
        topbar = QHBoxLayout()
        topbar.setSpacing(8)

        lbl_brand = QLabel("🧪 Estúdio Visual PDI")
        lbl_brand.setStyleSheet("font-size: 17px; font-weight: 800; color: #1e3a8a; padding-right: 12px;")
        topbar.addWidget(lbl_brand)

        btn_abrir = QPushButton("📂 Abrir Imagem")
        btn_abrir.clicked.connect(self._abrir_imagem_dialog)
        topbar.addWidget(btn_abrir)

        self.btn_ant = QPushButton("◀ Anterior")
        self.btn_ant.setProperty("variant", "secondary")
        self.btn_ant.clicked.connect(lambda: self._navegar_imagem(-1))
        topbar.addWidget(self.btn_ant)

        self.btn_prox = QPushButton("Próxima ▶")
        self.btn_prox.setProperty("variant", "secondary")
        self.btn_prox.clicked.connect(lambda: self._navegar_imagem(1))
        topbar.addWidget(self.btn_prox)

        self.lbl_arquivo = QLabel("Nenhuma imagem carregada")
        self.lbl_arquivo.setStyleSheet(
            "background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 10px; font-weight: 600; color: #334155;"
        )
        topbar.addWidget(self.lbl_arquivo, stretch=1)

        self.btn_webcam = QPushButton("📹 Webcam Live")
        self.btn_webcam.setProperty("variant", "success")
        self.btn_webcam.clicked.connect(self._alternar_webcam)
        topbar.addWidget(self.btn_webcam)

        self.cmb_modelo_topo = QComboBox()
        self.cmb_modelo_topo.addItems(["Random Forest", "SVM (RBF)"])
        self.cmb_modelo_topo.setToolTip("Classificador usado no treino ao vivo e sincronizado com o benchmark")
        topbar.addWidget(self.cmb_modelo_topo)

        self.btn_treinar = QPushButton("🧠 Treinar Modelo Atual")
        self.btn_treinar.clicked.connect(self._treinar_rf_ui)
        topbar.addWidget(self.btn_treinar)

        main_layout.addLayout(topbar)

        # --- Abas Principais ---
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, stretch=1)

        self.tab_estudio = QWidget()
        self.tab_benchmark = QWidget()
        self.tabs.addTab(self.tab_estudio, "1. Estúdio Visual (Pipeline + Tempo Real)")
        self.tabs.addTab(self.tab_benchmark, "2. Benchmark && Métricas do Dataset")

        self._construir_aba_estudio()
        self._construir_aba_benchmark()

    # =========================================================================
    # ABA 1: ESTÚDIO VISUAL
    # =========================================================================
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
            ("C (Antes 256px — Padrão)", "C_antes_256_morf5"),
            ("C (Após Morf 256px)", "C_depois_256_morf5"),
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
        self.cmb_resize.addItems(["Antes Seg (256px)", "Após Morf (256px)", "Sem Resize (Bruto)"])
        self.cmb_resize.currentTextChanged.connect(self._agendar_recalculo)
        lay_roi.addWidget(QLabel("Normalização de Escala (Proporcional):"))
        lay_roi.addWidget(self.cmb_resize)
        ctrl_lay.addWidget(grp_roi)

        # Bloco 2: Pré-processamento
        grp_pre = QGroupBox("2. Cor && Pré-processamento")
        lay_pre = QVBoxLayout(grp_pre)
        self.cmb_canal = QComboBox()
        self.cmb_canal.addItems(["GRAY", "S", "V", "H", "R", "G", "B"])
        self.cmb_canal.currentTextChanged.connect(self._agendar_recalculo)
        lay_pre.addWidget(QLabel("Canal de Intensidade:"))
        lay_pre.addWidget(self.cmb_canal)

        self.lbl_gamma = QLabel("Correção Gama (γ): 2.0")
        self.sld_gamma = QSlider(Qt.Orientation.Horizontal)
        self.sld_gamma.setRange(2, 30)  # 0.2 a 3.0
        self.sld_gamma.setValue(20)
        self.sld_gamma.valueChanged.connect(lambda v: (self.lbl_gamma.setText(f"Correção Gama (γ): {v/10:.1f}"), self._agendar_recalculo()))
        lay_pre.addWidget(self.lbl_gamma)
        lay_pre.addWidget(self.sld_gamma)

        self.cmb_filtro = QComboBox()
        self.cmb_filtro.addItems(["Gaussiano", "Nenhum", "Mediana", "Bilateral"])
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
        self.cmb_ordem_pre.currentTextChanged.connect(self._agendar_recalculo)
        lay_pre.addWidget(QLabel("Ordem Pré-processamento:"))
        lay_pre.addWidget(self.cmb_ordem_pre)
        ctrl_lay.addWidget(grp_pre)

        # Bloco 3: Segmentação
        grp_seg = QGroupBox("3. Segmentação")
        lay_seg = QVBoxLayout(grp_seg)
        self.cmb_seg = QComboBox()
        self.cmb_seg.addItems(["Otsu", "Adaptativa", "Watershed", "GrabCut"])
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
        for chk in (self.chk_forma_inv, self.chk_lbp_roi, self.chk_chain, self.chk_lbp, self.chk_hu, self.chk_har):
            chk.stateChanged.connect(self._agendar_recalculo)
            lay_feat.addWidget(chk)
        ctrl_lay.addWidget(grp_feat)

        ctrl_lay.addStretch()
        scroll_ctrl.setWidget(ctrl_widget)
        layout.addWidget(scroll_ctrl)

        # --- Área Direita: Esteira + Inspetor + Predição ---
        right_lay = QVBoxLayout()
        right_lay.setSpacing(10)

        # 1) Esteira Horizontal de 6 Cards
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

        # 2) Painel Inferior (Splitter: Inspetor Visual/Matemático | Card de Predição RF)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- Esquerda do Splitter: Inspetor ---
        insp_box = QGroupBox("Inspetor Visual && Explicação Matemática")
        insp_lay = QVBoxLayout(insp_box)

        modo_row = QHBoxLayout()
        self.btn_m_vis = QPushButton("🔍 Visual")
        self.btn_m_hist = QPushButton("📊 Histograma")
        self.btn_m_geom = QPushButton("📐 Geometria")
        self.btn_m_heat = QPushButton("🔥 Mapa LBP + GLCM")
        self.btn_m_feat = QPushButton("🧬 Gráficos Chain/LBP")
        for b, m in [
            (self.btn_m_vis, "visual"),
            (self.btn_m_hist, "hist"),
            (self.btn_m_geom, "geom"),
            (self.btn_m_heat, "heatmap"),
            (self.btn_m_feat, "features"),
        ]:
            b.setProperty("variant", "secondary")
            b.clicked.connect(lambda _=False, modo=m: self._mudar_modo_inspetor(modo))
            modo_row.addWidget(b)
        modo_row.addStretch()
        insp_lay.addLayout(modo_row)

        self.lbl_insp_img = QLabel("Selecione ou abra uma imagem")
        self.lbl_insp_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_insp_img.setMinimumHeight(250)
        self.lbl_insp_img.setStyleSheet("background-color: #0f172a; color: #94a3b8; border-radius: 8px;")
        insp_lay.addWidget(self.lbl_insp_img, stretch=1)

        self.lbl_math = QLabel("Fórmula e dados matemáticos da etapa selecionada aparecerão aqui.")
        self.lbl_math.setWordWrap(True)
        self.lbl_math.setStyleSheet(
            "background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; color: #1e293b; font-size: 12px;"
        )
        insp_lay.addWidget(self.lbl_math)
        splitter.addWidget(insp_box)

        # --- Direita do Splitter: Predição RF ---
        pred_box = QGroupBox("Decisão do Classificador (Random Forest)")
        pred_lay = QVBoxLayout(pred_box)

        self.lbl_pred_titulo = QLabel("Aguardando imagem...")
        self.lbl_pred_titulo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_pred_titulo.setStyleSheet(
            "background-color: #f8fafc; border: 2px solid #cbd5e1; border-radius: 10px; padding: 12px; font-size: 20px; font-weight: 800; color: #334155;"
        )
        pred_lay.addWidget(self.lbl_pred_titulo)

        # Barras de probabilidade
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

    # =========================================================================
    # ABA 2: BENCHMARK & MÉTRICAS DO DATASET
    # =========================================================================
    def _construir_aba_benchmark(self):
        lay = QVBoxLayout(self.tab_benchmark)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(12)

        # Banner de configuração herdada + controles
        topo_box = QGroupBox("Execução do Benchmark (usa os mesmos parâmetros configurados na Aba 1)")
        topo_lay = QHBoxLayout(topo_box)

        self.lbl_cfg_herdado = QLabel("Configuração atual: —")
        self.lbl_cfg_herdado.setWordWrap(True)
        self.lbl_cfg_herdado.setStyleSheet("font-weight: 600; color: #334155;")
        topo_lay.addWidget(self.lbl_cfg_herdado, stretch=1)

        topo_lay.addWidget(QLabel("Modelo:"))
        self.cmb_modelo_bench = QComboBox()
        self.cmb_modelo_bench.addItems(["Random Forest", "SVM (RBF + Scaler)"])
        topo_lay.addWidget(self.cmb_modelo_bench)

        topo_lay.addWidget(QLabel("Regime:"))
        self.cmb_exp = QComboBox()
        self.cmb_exp.addItems([
            "Pipeline → Pipeline (Sem Domain Shift)",
            "GT + Pipeline → Pipeline (Aumentação Treino)",
            "GT → Pipeline (Medir Domain Shift)",
            "GT → GT (Teto Teórico)",
            "GrabCut → Pipeline (Treino Automático)",
        ])
        topo_lay.addWidget(self.cmb_exp)

        self.btn_bench = QPushButton("▶ Executar Benchmark Completo")
        self.btn_bench.setProperty("variant", "success")
        self.btn_bench.clicked.connect(self._rodar_benchmark)
        topo_lay.addWidget(self.btn_bench)
        lay.addWidget(topo_box)

        # 6 Cards KPI (IoU, Dice, Acurácia, F1, Recall, Precisão)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_widgets = {}
        self.kpi_descs = {}
        kpi_specs = [
            ("iou", "IoU Médio", "Sobreposição vs GT (ideal > 0.80)", "#0284c7"),
            ("dice", "Dice Médio", "F1 de pixels vs GT", "#0d9488"),
            ("acc", "Acurácia (5-Fold)", "Média ± dp nos 5 folds", "#16a34a"),
            ("f1", "F1-Macro (5-Fold)", "Equilíbrio Garrafa vs Banana", "#7c3aed"),
            ("recall", "Recall Macro", "Garrafa: — | Banana: —", "#ea580c"),
            ("prec", "Precisão Macro", "Média ± dp nos 5 folds", "#2563eb"),
        ]
        for chave, titulo, desc, cor in kpi_specs:
            card = QFrame()
            card.setStyleSheet(f"QFrame {{ background: white; border: 1px solid #cbd5e1; border-top: 4px solid {cor}; border-radius: 10px; }}")
            cl = QVBoxLayout(card)
            t = QLabel(titulo)
            t.setStyleSheet("font-weight: 700; color: #475569; border: none; font-size: 12px;")
            v = QLabel("—")
            v.setStyleSheet(f"font-size: 20px; font-weight: 800; color: {cor}; border: none;")
            d = QLabel(desc)
            d.setWordWrap(True)
            d.setStyleSheet("font-size: 11px; color: #64748b; border: none;")
            cl.addWidget(t)
            cl.addWidget(v)
            cl.addWidget(d)
            kpi_row.addWidget(card)
            self.kpi_widgets[chave] = v
            self.kpi_descs[chave] = d
        lay.addLayout(kpi_row)

        # Inferior: Matriz de Confusão visual + Importância das Features
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(12)

        # Matriz de Confusão
        cm_box = QGroupBox("Matriz de Confusão (Diagonal Verde = Acertos | Fora = Erros)")
        cm_lay = QVBoxLayout(cm_box)
        grid_cm = QGridLayout()
        grid_cm.setSpacing(8)

        grid_cm.addWidget(QLabel("Real \\ Predito"), 0, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        h0 = QLabel("Chutou Garrafa (0)")
        h0.setStyleSheet("font-weight: 700; color: #1d4ed8;")
        h1 = QLabel("Chutou Banana (1)")
        h1.setStyleSheet("font-weight: 700; color: #b45309;")
        r0 = QLabel("Era Garrafa (0)")
        r0.setStyleSheet("font-weight: 700; color: #1d4ed8;")
        r1 = QLabel("Era Banana (1)")
        r1.setStyleSheet("font-weight: 700; color: #b45309;")
        grid_cm.addWidget(h0, 0, 1, alignment=Qt.AlignmentFlag.AlignCenter)
        grid_cm.addWidget(h1, 0, 2, alignment=Qt.AlignmentFlag.AlignCenter)
        grid_cm.addWidget(r0, 1, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        grid_cm.addWidget(r1, 2, 0, alignment=Qt.AlignmentFlag.AlignCenter)

        self.cm_cells = {}
        cell_styles = {
            (0, 0): ("background: #dcfce7; border: 2px solid #16a34a; color: #14532d;", "Acertou Garrafa ✅"),
            (0, 1): ("background: #fee2e2; border: 2px solid #dc2626; color: #7f1d1d;", "Confundiu c/ Banana ❌"),
            (1, 0): ("background: #fee2e2; border: 2px solid #dc2626; color: #7f1d1d;", "Confundiu c/ Garrafa ❌"),
            (1, 1): ("background: #dcfce7; border: 2px solid #16a34a; color: #14532d;", "Acertou Banana ✅"),
        }
        for (ri, ci), (st, legenda) in cell_styles.items():
            lbl = QLabel(f"—\n{legenda}")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(170, 95)
            lbl.setStyleSheet(f"{st} border-radius: 10px; font-size: 16px; font-weight: 800; padding: 8px;")
            grid_cm.addWidget(lbl, ri + 1, ci + 1)
            self.cm_cells[(ri, ci)] = (lbl, legenda)

        cm_lay.addLayout(grid_cm)
        self.lbl_cm_resumo = QLabel("Execute o benchmark para ver a distribuição de acertos e erros.")
        self.lbl_cm_resumo.setStyleSheet("color: #475569; padding-top: 6px; font-weight: 600;")
        cm_lay.addWidget(self.lbl_cm_resumo)

        lbl_err_tit = QLabel("🔎 Imagens erradas (clique em uma linha para abrir na Aba 1):")
        lbl_err_tit.setStyleSheet("color: #991b1b; font-weight: 700; padding-top: 8px;")
        cm_lay.addWidget(lbl_err_tit)

        self.lst_erros = QListWidget()
        self.lst_erros.setMinimumHeight(135)
        self.lst_erros.setStyleSheet(
            "QListWidget { background: #fff5f5; border: 1px solid #fecaca; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; }"
            "QListWidget::item { padding: 4px 6px; }"
            "QListWidget::item:selected { background: #fee2e2; color: #7f1d1d; }"
        )
        self.lst_erros.itemClicked.connect(self._abrir_erro_no_estudio)
        cm_lay.addWidget(self.lst_erros, stretch=1)
        bottom_row.addWidget(cm_box, stretch=1)

        # Ranking de Features + Peso Forma vs. Textura
        feat_box = QGroupBox("Peso Forma vs. Textura && Top 10 Features (Random Forest)")
        feat_outer = QVBoxLayout(feat_box)
        feat_outer.setSpacing(6)

        self.lbl_forma_tex = QLabel("Forma vs. Textura: execute o benchmark com Random Forest.")
        self.lbl_forma_tex.setStyleSheet(
            "background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 8px; font-weight: 700; color: #1e293b;"
        )
        feat_outer.addWidget(self.lbl_forma_tex)

        self.bar_forma_tex = QProgressBar()
        self.bar_forma_tex.setRange(0, 100)
        self.bar_forma_tex.setValue(0)
        self.bar_forma_tex.setFormat("—")
        self.bar_forma_tex.setStyleSheet(
            "QProgressBar { background-color: #c084fc; border-radius: 6px; color: white; font-weight: 800; }"
            "QProgressBar::chunk { background-color: #2563eb; border-radius: 6px; }"
        )
        feat_outer.addWidget(self.bar_forma_tex)

        self.feat_bars_lay = QVBoxLayout()
        self.feat_bars_lay.setSpacing(5)
        self.lbl_feat_placeholder = QLabel("Execute o benchmark para ver o ranking das características.")
        self.lbl_feat_placeholder.setStyleSheet("color: #64748b;")
        self.feat_bars_lay.addWidget(self.lbl_feat_placeholder)
        self.feat_bars_lay.addStretch()
        feat_outer.addLayout(self.feat_bars_lay, stretch=1)
        bottom_row.addWidget(feat_box, stretch=1)

        lay.addLayout(bottom_row, stretch=1)

    # =========================================================================
    # CONTROLES & NAVEGAÇÃO
    # =========================================================================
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
        if chave is None or chave not in PRESETS_PIPELINES:
            return
        spec = PRESETS_PIPELINES[chave]
        cfg = spec["cfg"]
        exts = set(spec["extratores"])

        self._carregando_preset = True
        try:
            self.cmb_roi.setCurrentText(cfg["modo_roi"])
            self.sld_pad.setValue(int(cfg["padding_roi"]))
            rpos = cfg.get("resize_pos", "nenhum")
            if rpos == "antes_seg":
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

            self.chk_forma_inv.setChecked("forma_inv" in exts)
            self.chk_lbp_roi.setChecked("lbp_roi" in exts)
            self.chk_chain.setChecked("chain" in exts)
            self.chk_lbp.setChecked("lbp" in exts)
            self.chk_hu.setChecked("hu" in exts)
            self.chk_har.setChecked("haralick" in exts)
        finally:
            self._carregando_preset = False
        self._agendar_recalculo()

    def _extratores_ativos(self) -> tuple[str, ...]:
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
        return tuple(ativos) if ativos else ("forma_inv", "lbp_roi")

    def _cfg_pipeline_atual(self) -> dict:
        fk = self.sld_fk.value()
        fk = fk if fk % 2 == 1 else fk + 1
        mk = self.sld_mk.value()
        mk = mk if mk % 2 == 1 else mk + 1
        r_txt = self.cmb_resize.currentText()
        if r_txt.startswith("Antes"):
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
        res_txt = f"Resize=256({cfg['resize_pos']})" if cfg["resize_max_lado"] else "Sem Resize"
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

    # =========================================================================
    # EXECUÇÃO DO PIPELINE & RENDERIZAÇÃO
    # =========================================================================
    def _executar_e_renderizar(self):
        if self.img_bgr_atual is None:
            return
        cfg = self._cfg_pipeline_atual()
        res = executar_pipeline_unificado(self.img_bgr_atual, **cfg)
        self.ultimo_res = res

        # Atualiza os 6 cards da esteira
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

        # Atualiza Inspetor e Predição
        self._atualizar_inspetor()
        self._atualizar_predicao(cfg, res)

    def _selecionar_etapa(self, chave: str):
        self.etapa_selecionada = chave
        for k, card in self.cards.items():
            card.set_selecionado(k == chave)
        self._atualizar_inspetor()

    def _mudar_modo_inspetor(self, modo: str):
        self.modo_inspetor = modo
        self._atualizar_inspetor()

    def _atualizar_inspetor(self):
        if self.ultimo_res is None:
            return
        res = self.ultimo_res
        cfg = self._cfg_pipeline_atual()

        # Imagem do Inspetor
        if self.modo_inspetor == "hist":
            hist_img = gerar_histograma_canal(
                res["preproc_roi"],
                nome_canal=f"Canal {cfg['canal']} (pós-Gama/Filtro)",
                cor=(37, 99, 235),
                max_val=256,
                mostrar_otsu=True,
            )
            hist_bgr = cv2.cvtColor(hist_img, cv2.COLOR_RGB2BGR)
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(hist_bgr, 600, 320))
        elif self.modo_inspetor == "geom":
            geom_bgr, g_info, _ = gerar_visualizacao_forma_invariante(res["mask_feat"])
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
            cv2.putText(glcm_bgr, "Heatmap GLCM (VIRIDIS)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            sep = np.full((240, 8, 3), 15, dtype=np.uint8)
            combo = np.hstack([mapa_bgr, sep, glcm_bgr])
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(combo, 640, 300))
            m = har_res["metricas"]
            self.lbl_math.setText(
                f"<b>🔥 Mapas de Calor de Textura (LBP Espacial + Matriz GLCM):</b><br>"
                f"• <b>Mapa LBP (esquerda)</b>: cada pixel codifica micro-bordas/vincos/reflexos na vizinhança 3×3 (garrafas plásticas têm reflexos especulares e vincos; bananas têm casca mais uniforme).<br>"
                f"• <b>Heatmap GLCM (direita)</b>: concentração na diagonal = superfície homogênea. "
                f"<b>Contraste</b>={m['Contraste']:.2f} | <b>Homogeneidade</b>={m['Homogeneidade']:.3f} | "
                f"<b>Energia</b>={m['Energia']:.3f} | <b>Correlação</b>={m['Correlacao']:.3f}."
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
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(combo, 640, 300))
        else:
            mat = res.get(self.etapa_selecionada)
            self.lbl_insp_img.setPixmap(cv2_to_qpixmap(mat, 600, 320))

        # Explicação Matemática contextualizada pela etapa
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

        # IoU/Dice vs GT se disponível
        if self.gt_mask_atual is not None and self.gt_mask_atual.shape == mask.shape:
            iou, dice = calcular_iou_dice(mask, self.gt_mask_atual)
            self.lbl_gt_badge.setText(f"✅ GT Encontrado — IoU: {iou:.4f}  |  Dice: {dice:.4f}")
        else:
            self.lbl_gt_badge.setText("ℹ️ Sem máscara GT (Gabarito) cadastrada para esta imagem.")

        if self.rf_modelo is None:
            self.lbl_pred_titulo.setText("⚠️ Treine o Random Forest")
            self.bar_garrafa.setValue(0)
            self.bar_banana.setValue(0)
            self.txt_rastreio.setPlainText("Clique em '🧠 Treinar Random Forest' na barra superior para ativar a classificação.")
            return

        ativos = self._extratores_ativos()
        x = extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=ativos).reshape(1, -1)
        n_esperado = getattr(self.rf_modelo, "n_features_in_", None)
        if n_esperado is not None and x.shape[1] != n_esperado:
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

        nomes = nomes_features(ativos)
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
            par = [f"{n}={v:.3f}" for n, v in zip(nomes[i : i + 3], x[0][i : i + 3])]
            linhas.append("  " + " | ".join(par))
        self.txt_rastreio.setPlainText("\n".join(linhas))

    # =========================================================================
    # TREINO & BENCHMARK
    # =========================================================================
    def _treinar_rf_ui(self):
        ativos = self._extratores_ativos()
        cfg = self._cfg_pipeline_atual()
        tipo_modelo = "svm" if self.cmb_modelo_topo.currentIndex() == 1 else "rf"
        nome_mod = "SVM (RBF)" if tipo_modelo == "svm" else "Random Forest"

        self.btn_treinar.setEnabled(False)
        self.btn_treinar.setText(f"⏳ Treinando {nome_mod}...")
        QApplication.processEvents()
        try:
            dados = extrair_dataset_pipeline(cfg_pipeline=cfg, extratores=ativos)
            if "erro" in dados:
                raise RuntimeError(dados["erro"])

            X_pipe, y_arr = dados["X_pipe"], dados["y"]
            res_cv = avaliar_modelo_cv(
                X_gt_arr=dados["X_gt"],
                X_pipe_arr=X_pipe,
                y_arr=y_arr,
                extratores=ativos,
                modo_experimento="pipeline_para_pipeline",
                tipo_modelo=tipo_modelo,
            )

            if tipo_modelo == "svm":
                clf_final = Pipeline([
                    ("scaler", StandardScaler()),
                    ("svm", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=3)),
                ])
            else:
                clf_final = _criar_classificador("rf")
            clf_final.fit(X_pipe, y_arr)

            pacote = {
                "modelo": clf_final,
                "tipo_modelo": tipo_modelo,
                "extratores": ativos,
                "cfg": cfg,
            }
            with open(DATASET_DIR / "modelo_pdi.pkl", "wb") as f:
                pickle.dump(pacote, f)

            self.rf_modelo = clf_final
            self.modelo_meta = pacote
            QMessageBox.information(
                self,
                "Treino Concluído",
                f"{nome_mod} treinado no pipeline atual ({', '.join(ativos)}) em {len(y_arr)} amostras!\n"
                f"Regime: Pipeline → Pipeline (5-Fold)\n"
                f"Acurácia: {res_cv['acc_mean']*100:.2f} ± {res_cv['acc_std']*100:.2f}%\n"
                f"F1-Macro: {res_cv['f1_mean']*100:.2f} ± {res_cv['f1_std']*100:.2f}%",
            )
            self._executar_e_renderizar()
        except Exception as exc:
            QMessageBox.critical(self, "Erro no Treino", str(exc))
        finally:
            self.btn_treinar.setEnabled(True)
            self.btn_treinar.setText("🧠 Treinar Modelo Atual")

    def _rodar_benchmark(self):
        mapa_exp = {
            0: "pipeline_para_pipeline",
            1: "gt_mais_pipeline_para_pipeline",
            2: "gt_para_pipeline",
            3: "gt_para_gt",
            4: "grabcut_para_pipeline",
        }
        modo = mapa_exp.get(self.cmb_exp.currentIndex(), "pipeline_para_pipeline")
        tipo_modelo = "svm" if self.cmb_modelo_bench.currentIndex() == 1 else "rf"
        cfg = self._cfg_pipeline_atual()
        ativos = self._extratores_ativos()

        self.btn_bench.setEnabled(False)
        self.btn_bench.setText("⏳ Avaliando dataset...")
        self._worker_bench = BenchmarkWorker(cfg, ativos, modo, tipo_modelo)
        self._worker_bench.concluido.connect(self._exibir_resultado_benchmark)
        self._worker_bench.start()

    def _exibir_resultado_benchmark(self, res: dict):
        self.btn_bench.setEnabled(True)
        self.btn_bench.setText("▶ Executar Benchmark Completo")

        if "erro" in res:
            QMessageBox.warning(self, "Aviso", res["erro"])
            return

        self.kpi_widgets["iou"].setText(f"{res['iou_medio']:.4f}")
        self.kpi_widgets["dice"].setText(f"{res['dice_medio']:.4f}")
        self.kpi_widgets["acc"].setText(f"{res['acc_mean']*100:.2f} ± {res['acc_std']*100:.2f}%")
        self.kpi_widgets["f1"].setText(f"{res['f1_mean']*100:.2f} ± {res['f1_std']*100:.2f}%")
        self.kpi_widgets["recall"].setText(f"{res['rec_mean']*100:.2f} ± {res['rec_std']*100:.2f}%")
        self.kpi_descs["recall"].setText(
            f"Garrafa: {res['rec_gar_mean']*100:.1f}% | Banana: {res['rec_ban_mean']*100:.1f}%"
        )
        self.kpi_widgets["prec"].setText(f"{res['prec_mean']*100:.2f} ± {res['prec_std']*100:.2f}%")

        cm = res["matriz_confusao"]
        for (ri, ci), (lbl, legenda) in self.cm_cells.items():
            lbl.setText(f"{int(cm[ri, ci])}\n{legenda}")

        acertos = int(cm[0, 0] + cm[1, 1])
        erros = int(cm[0, 1] + cm[1, 0])
        nome_mod = "SVM RBF" if res.get("tipo_modelo") == "svm" else "Random Forest"
        self.lbl_cm_resumo.setText(
            f"{nome_mod} | {res['n_amostras']} imgs ({res['n_garrafas']} Garrafas, {res['n_bananas']} Bananas) | "
            f"{acertos} acertos, {erros} erros | {res.get('tempo_medio_ms', 0.0):.1f} ms/img"
        )

        # Preenche lista clicável de erros (ordenados do pior IoU para o maior)
        self.lst_erros.clear()
        lista_erros = res.get("erros", [])
        if not lista_erros:
            self.lst_erros.addItem("🎉 Nenhum erro! 100% de acerto neste experimento.")
        else:
            for e in lista_erros:
                item = QListWidgetItem(
                    f"❌ {e['nome']:<16} | Real: {e['real']:<7} → Pred: {e['predito']:<7} | IoU: {e['iou']:.3f} | Dice: {e['dice']:.3f}"
                )
                item.setData(Qt.ItemDataRole.UserRole, e["caminho"])
                self.lst_erros.addItem(item)

        # Limpa barras antigas e renderiza Peso Forma vs Textura + Top 10 Features
        while self.feat_bars_lay.count():
            item = self.feat_bars_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        top10 = res.get("importancias", [])[:10]
        if not top10:
            self.lbl_forma_tex.setText("SVM RBF (kernel não-linear) não possui feature_importances_ nativo.")
            self.bar_forma_tex.setValue(0)
            self.bar_forma_tex.setFormat("N/A (use Random Forest para ver pesos)")
            lbl_info = QLabel("Selecione 'Random Forest' para visualizar o ranking de importância e Forma vs. Textura.")
            lbl_info.setWordWrap(True)
            lbl_info.setStyleSheet("color: #64748b;")
            self.feat_bars_lay.addWidget(lbl_info)
            self.feat_bars_lay.addStretch()
            return

        pf = res.get("peso_forma", 0.0) * 100.0
        pt = res.get("peso_textura", 0.0) * 100.0
        self.lbl_forma_tex.setText(f"📐 Forma: {pf:.1f}%   |   🧵 Textura: {pt:.1f}%")
        self.bar_forma_tex.setValue(int(round(pf)))
        self.bar_forma_tex.setFormat(f"Forma {pf:.1f}%  /  Textura {pt:.1f}%")

        max_imp = max((v for _, v in top10), default=1.0) or 1.0
        for nome, val in top10:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 2, 0, 2)
            lbl_n = QLabel(nome)
            lbl_n.setFixedWidth(135)
            lbl_n.setStyleSheet("font-weight: 700; color: #334155;")
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(int((val / max_imp) * 1000))
            bar.setFormat(f"{val*100:.2f}%")
            bar.setStyleSheet("QProgressBar::chunk { background-color: #6366f1; border-radius: 4px; }")
            rl.addWidget(lbl_n)
            rl.addWidget(bar, stretch=1)
            self.feat_bars_lay.addWidget(row)
        self.feat_bars_lay.addStretch()

    def _abrir_erro_no_estudio(self, item: QListWidgetItem):
        caminho = item.data(Qt.ItemDataRole.UserRole)
        if not caminho:
            return
        if self.timer_webcam.isActive():
            self._alternar_webcam()
        p = Path(caminho)
        idx = self.lista_imagens.index(p) if p in self.lista_imagens else -1
        self._carregar_arquivo(str(p), indice=idx)
        self.tabs.setCurrentIndex(0)

    # =========================================================================
    # WEBCAM LIVE (TEMPO REAL)
    # =========================================================================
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
        self.timer_webcam.start(66)  # ~15 FPS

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

    def closeEvent(self, event):
        if self.timer_webcam.isActive():
            self.timer_webcam.stop()
        if self.cap is not None:
            self.cap.release()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = EstudioPDIWindow()
    win.show()
    sys.exit(app.exec())
