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

from caracteristicas import extrair_codigo_cadeia, extrair_lbp, extrair_vetor_caracteristicas
from gerar_dataset_features import gerar_xy
from processamento import gerar_histograma_canal
from segmentacao import executar_pipeline_unificado
from treinar_rf import DATASET_DIR, treinar
from validacao_metricas import executar_validacao_pipeline, nomes_features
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

    def __init__(self, cfg_pipeline: dict, extratores: tuple[str, ...], modo_experimento: str):
        super().__init__()
        self.cfg_pipeline = cfg_pipeline
        self.extratores = extratores
        self.modo_experimento = modo_experimento

    def run(self):
        res = executar_validacao_pipeline(
            cfg_pipeline=self.cfg_pipeline,
            extratores=self.extratores,
            modo_experimento=self.modo_experimento,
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

        # Modelo Random Forest
        self.rf_modelo = None
        self._carregar_modelo_salvo()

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
        caminho = DATASET_DIR / "modelo_rf.pkl"
        if caminho.exists():
            try:
                with open(caminho, "rb") as f:
                    self.rf_modelo = pickle.load(f)
            except Exception:
                self.rf_modelo = None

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

        self.btn_treinar = QPushButton("🧠 Treinar Random Forest")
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

        # Bloco 1: ROI
        grp_roi = QGroupBox("1. Detecção de ROI")
        lay_roi = QVBoxLayout(grp_roi)
        self.cmb_roi = QComboBox()
        self.cmb_roi.addItems(["Sem ROI", "YOLO + Fallback PDI", "PDI Clássico"])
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
        ctrl_lay.addWidget(grp_roi)

        # Bloco 2: Pré-processamento
        grp_pre = QGroupBox("2. Cor && Pré-processamento")
        lay_pre = QVBoxLayout(grp_pre)
        self.cmb_canal = QComboBox()
        self.cmb_canal.addItems(["GRAY", "S", "V", "H", "R", "G", "B"])
        self.cmb_canal.currentTextChanged.connect(self._agendar_recalculo)
        lay_pre.addWidget(QLabel("Canal de Intensidade:"))
        lay_pre.addWidget(self.cmb_canal)

        self.lbl_gamma = QLabel("Correção Gama (γ): 1.0")
        self.sld_gamma = QSlider(Qt.Orientation.Horizontal)
        self.sld_gamma.setRange(2, 30)  # 0.2 a 3.0
        self.sld_gamma.setValue(10)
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

        self.lbl_mk = QLabel("Kernel Morfológico: 7x7")
        self.sld_mk = QSlider(Qt.Orientation.Horizontal)
        self.sld_mk.setRange(3, 21)
        self.sld_mk.setSingleStep(2)
        self.sld_mk.setValue(7)
        self.sld_mk.valueChanged.connect(self._ao_mudar_mk)
        lay_morf.addWidget(self.lbl_mk)
        lay_morf.addWidget(self.sld_mk)

        self.chk_region_filling = QCheckBox("Preencher Buracos (Region Filling)")
        self.chk_region_filling.setChecked(False)
        self.chk_region_filling.stateChanged.connect(self._agendar_recalculo)
        lay_morf.addWidget(self.chk_region_filling)
        ctrl_lay.addWidget(grp_morf)

        # Bloco 5: Features
        grp_feat = QGroupBox("5. Extratores (Classificador)")
        lay_feat = QVBoxLayout(grp_feat)
        lay_feat.setSpacing(4)
        self.chk_chain = QCheckBox("Chain Code — Forma (19)")
        self.chk_chain.setChecked(True)
        self.chk_lbp = QCheckBox("LBP — Textura (10)")
        self.chk_lbp.setChecked(True)
        self.chk_hu = QCheckBox("Momentos de Hu — Forma (7)")
        self.chk_har = QCheckBox("Haralick GLCM — Textura (4)")
        for chk in (self.chk_chain, self.chk_lbp, self.chk_hu, self.chk_har):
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
        self.btn_m_vis = QPushButton("🔍 Visual (Zoom)")
        self.btn_m_hist = QPushButton("📊 Histograma + Otsu")
        self.btn_m_feat = QPushButton("🧬 Gráficos Chain / LBP")
        for b, m in [(self.btn_m_vis, "visual"), (self.btn_m_hist, "hist"), (self.btn_m_feat, "features")]:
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

        topo_lay.addWidget(QLabel("Experimento:"))
        self.cmb_exp = QComboBox()
        self.cmb_exp.addItems([
            "GT → Pipeline Atual (Cenário Real)",
            "GT → GT (Teto Teórico do Classificador)",
            "GrabCut → Pipeline Atual (Treino Automático)",
        ])
        topo_lay.addWidget(self.cmb_exp)

        self.btn_bench = QPushButton("▶ Executar Benchmark Completo")
        self.btn_bench.setProperty("variant", "success")
        self.btn_bench.clicked.connect(self._rodar_benchmark)
        topo_lay.addWidget(self.btn_bench)
        lay.addWidget(topo_box)

        # 4 Cards KPI
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.kpi_widgets = {}
        kpi_specs = [
            ("iou", "IoU Médio (Sobreposição)", "Sobreposição da máscara vs GT (ideal > 0.80)", "#0284c7"),
            ("dice", "Dice Médio (F1 de Pixels)", "Peso dobrado para acertos em comum vs GT", "#0d9488"),
            ("acc", "Acurácia (K-Fold 5)", "Acertos totais ÷ Total de imagens", "#16a34a"),
            ("f1", "F1-Macro (Equilíbrio)", "Média entre Garrafa e Banana (evita viés)", "#7c3aed"),
        ]
        for chave, titulo, desc, cor in kpi_specs:
            card = QFrame()
            card.setStyleSheet(f"QFrame {{ background: white; border: 1px solid #cbd5e1; border-top: 4px solid {cor}; border-radius: 10px; }}")
            cl = QVBoxLayout(card)
            t = QLabel(titulo)
            t.setStyleSheet("font-weight: 700; color: #475569; border: none;")
            v = QLabel("—")
            v.setStyleSheet(f"font-size: 28px; font-weight: 800; color: {cor}; border: none;")
            d = QLabel(desc)
            d.setWordWrap(True)
            d.setStyleSheet("font-size: 11px; color: #64748b; border: none;")
            cl.addWidget(t)
            cl.addWidget(v)
            cl.addWidget(d)
            kpi_row.addWidget(card)
            self.kpi_widgets[chave] = v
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

        # Ranking de Features
        feat_box = QGroupBox("Top 10 Features Mais Importantes (O que mais pesou na decisão do RF)")
        self.feat_bars_lay = QVBoxLayout(feat_box)
        self.feat_bars_lay.setSpacing(6)
        self.lbl_feat_placeholder = QLabel("Execute o benchmark para ver o ranking das características.")
        self.lbl_feat_placeholder.setStyleSheet("color: #64748b;")
        self.feat_bars_lay.addWidget(self.lbl_feat_placeholder)
        self.feat_bars_lay.addStretch()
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

    def _extratores_ativos(self) -> tuple[str, ...]:
        ativos = []
        if self.chk_chain.isChecked():
            ativos.append("chain")
        if self.chk_lbp.isChecked():
            ativos.append("lbp")
        if self.chk_hu.isChecked():
            ativos.append("hu")
        if self.chk_har.isChecked():
            ativos.append("haralick")
        return tuple(ativos) if ativos else ("chain", "lbp")

    def _cfg_pipeline_atual(self) -> dict:
        fk = self.sld_fk.value()
        fk = fk if fk % 2 == 1 else fk + 1
        mk = self.sld_mk.value()
        mk = mk if mk % 2 == 1 else mk + 1
        return {
            "modo_roi": self.cmb_roi.currentText(),
            "padding_roi": self.sld_pad.value(),
            "canal": self.cmb_canal.currentText(),
            "gamma": self.sld_gamma.value() / 10.0,
            "filtro": self.cmb_filtro.currentText(),
            "filtro_ksize": fk,
            "metodo_seg": self.cmb_seg.currentText(),
            "orientacao": self.cmb_orient.currentText(),
            "morfologia": self.cmb_morf.currentText(),
            "morf_ksize": mk,
            "region_filling": self.chk_region_filling.isChecked(),
        }

    def _agendar_recalculo(self):
        cfg = self._cfg_pipeline_atual()
        fill_txt = "+Fill" if cfg["region_filling"] else ""
        self.lbl_cfg_herdado.setText(
            f"ROI={cfg['modo_roi']} | Canal={cfg['canal']} | γ={cfg['gamma']:.1f} | "
            f"Filtro={cfg['filtro']}({cfg['filtro_ksize']}) | Seg={cfg['metodo_seg']} ({cfg['orientacao']}) | "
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
        elif self.modo_inspetor == "features":
            mask = res["mask_final"]
            cadeia = extrair_codigo_cadeia(mask)
            gray_m = cv2.cvtColor(res["entrada_rf"], cv2.COLOR_BGR2GRAY)
            lbp = extrair_lbp(gray_m, mask)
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
        x = extrair_vetor_caracteristicas(self.img_bgr_atual, mask, extratores=ativos).reshape(1, -1)
        if x.shape[1] != self.rf_modelo.n_features_in_:
            self.lbl_pred_titulo.setText("⚠️ Re-treine para estes extratores")
            self.bar_garrafa.setValue(0)
            self.bar_banana.setValue(0)
            self.txt_rastreio.setPlainText(
                f"Os extratores marcados ({', '.join(ativos)}) geram {x.shape[1]} features,\n"
                f"mas o modelo salvo espera {self.rf_modelo.n_features_in_}.\n"
                "Clique em '🧠 Treinar Random Forest' na barra superior."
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
        npz = DATASET_DIR / "features_xy.npz"
        self.btn_treinar.setEnabled(False)
        self.btn_treinar.setText("⏳ Treinando...")
        QApplication.processEvents()
        try:
            gerar_xy(npz, extratores=ativos)
            self.rf_modelo, y_true, y_pred = treinar(npz)
            acc = float((y_true == y_pred).mean()) * 100.0
            QMessageBox.information(
                self,
                "Treino Concluído",
                f"Random Forest treinado com ({', '.join(ativos)}) em {len(y_true)} amostras!\nAcurácia K-Fold (GT): {acc:.2f}%",
            )
            self._executar_e_renderizar()
        except Exception as exc:
            QMessageBox.critical(self, "Erro no Treino", str(exc))
        finally:
            self.btn_treinar.setEnabled(True)
            self.btn_treinar.setText("🧠 Treinar Random Forest")

    def _rodar_benchmark(self):
        mapa_exp = {
            0: "gt_para_pipeline",
            1: "gt_para_gt",
            2: "grabcut_para_pipeline",
        }
        modo = mapa_exp.get(self.cmb_exp.currentIndex(), "gt_para_pipeline")
        cfg = self._cfg_pipeline_atual()
        ativos = self._extratores_ativos()

        self.btn_bench.setEnabled(False)
        self.btn_bench.setText("⏳ Avaliando dataset...")
        self._worker_bench = BenchmarkWorker(cfg, ativos, modo)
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
        self.kpi_widgets["acc"].setText(f"{res['acuracia']*100:.2f}%")
        self.kpi_widgets["f1"].setText(f"{res['f1_macro']*100:.2f}%")

        cm = res["matriz_confusao"]
        for (ri, ci), (lbl, legenda) in self.cm_cells.items():
            lbl.setText(f"{int(cm[ri, ci])}\n{legenda}")

        acertos = int(cm[0, 0] + cm[1, 1])
        erros = int(cm[0, 1] + cm[1, 0])
        self.lbl_cm_resumo.setText(
            f"Total: {res['n_amostras']} imagens ({res['n_garrafas']} Garrafas, {res['n_bananas']} Bananas) — "
            f"{acertos} acertos na diagonal principal e {erros} erros fora dela."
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

        # Limpa barras antigas e renderiza Top 10 Features
        while self.feat_bars_lay.count():
            item = self.feat_bars_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        top10 = res["importancias"][:10]
        max_imp = max((v for _, v in top10), default=1.0) or 1.0
        for nome, val in top10:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 2, 0, 2)
            lbl_n = QLabel(nome)
            lbl_n.setFixedWidth(120)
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
