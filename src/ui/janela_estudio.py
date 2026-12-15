"""Janela principal do Estúdio Visual PDI (composta pelos mixins de abas)."""

import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.validacao_metricas import DATASET_DIR
from src.esteira import ControladorEstabilidadeEsteira, PonteSerialESP
from src.ui.aba_benchmark import AbaBenchmarkMixin
from src.ui.aba_esteira import AbaEsteiraMixin
from src.ui.aba_estudio import AbaEstudioMixin
from src.ui.tema import STYLESHEET
from src.ui.workers import BenchmarkWorker, TreinoPresetsWorker


class EstudioPDIWindow(AbaEstudioMixin, AbaBenchmarkMixin, AbaEsteiraMixin, QMainWindow):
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
        self.modo_inspetor: str = "visual"
        self._ultima_img_inspetor: np.ndarray | None = None
        self._ultimo_titulo_export: str = ""

        # Modelo Classificador (RF ou SVM) e Nuvem PCA 2D
        self.rf_modelo = None
        self.modelo_meta: dict = {}
        self._carregar_modelo_salvo()
        self.extratores_preset_ativos: tuple[str, ...] | None = (
            tuple(self.modelo_meta["extratores"]) if self.modelo_meta.get("extratores") else None
        )
        self.features_selecionadas_ativas: tuple[str, ...] | None = (
            tuple(self.modelo_meta["features_selecionadas"]) if self.modelo_meta.get("features_selecionadas") else None
        )
        self.pca_viz_atual: dict | None = self.modelo_meta.get("pca_viz")
        self._ultimo_x_vetor: np.ndarray | None = None
        self._ultima_pred: int | None = None
        self._ultima_conf: float | None = None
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

        # Esteira Ao Vivo + ESP32 (Aba 3)
        self.cap_esteira: cv2.VideoCapture | None = None
        self.timer_esteira = QTimer(self)
        self.timer_esteira.timeout.connect(self._tick_esteira)
        self._ultimo_t_esteira = time.perf_counter()
        self._ctrl_esteira = ControladorEstabilidadeEsteira(janela=5, votos_min=4, conf_min=0.70, margem_min=0.25)
        self.esp_ponte: PonteSerialESP | None = None
        self.esteira_modelo = None
        self.esteira_extratores: tuple[str, ...] = ("forma_inv", "haralick")
        self.esteira_cfg: dict = {}
        self._worker_presets: TreinoPresetsWorker | None = None
        self._janela_apresentacao = None

        self._construir_ui()
        # Abre diretamente no campeão oficial Enxuto 13d (512px, 5×5, SVM RBF)
        idx_13d = next((i for i, (_, k) in enumerate(self._preset_keys) if k == "demo:enxuto_13d_svm"), -1)
        if idx_13d >= 0:
            self.cmb_preset.blockSignals(True)
            self.cmb_preset.setCurrentIndex(idx_13d)
            self.cmb_preset.blockSignals(False)
            self._ao_selecionar_preset(idx_13d)
        if hasattr(self, "cmb_modelo_bench"):
            self.cmb_modelo_bench.setCurrentIndex(1)
        if hasattr(self, "_esteira_preset_keys") and "enxuto_13d_svm" in self._esteira_preset_keys:
            self.cmb_esteira_preset.setCurrentIndex(self._esteira_preset_keys.index("enxuto_13d_svm"))
        self._carregar_dataset_inicial()
        self._carregar_preset_esteira(self.cmb_esteira_preset.currentIndex())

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

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, stretch=1)

        self.tab_estudio = QWidget()
        self.tab_benchmark = QWidget()
        self.tab_esteira = QWidget()
        self.tabs.addTab(self.tab_estudio, "1. Estúdio Visual (Pipeline + Etapas)")
        self.tabs.addTab(self.tab_benchmark, "2. Benchmark && Métricas do Dataset")
        self.tabs.addTab(self.tab_esteira, "3. Esteira Ao Vivo + ESP32")

        self._construir_aba_estudio()
        self._construir_aba_benchmark()
        self._construir_aba_esteira()

    def closeEvent(self, event):
        if self.timer_webcam.isActive():
            self.timer_webcam.stop()
        if self.cap is not None:
            self.cap.release()
        if self.timer_esteira.isActive():
            self.timer_esteira.stop()
        if self.cap_esteira is not None:
            self.cap_esteira.release()
        if self.esp_ponte is not None:
            self.esp_ponte.fechar()
        if self._janela_apresentacao is not None:
            self._janela_apresentacao.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = EstudioPDIWindow()
    win.show()
    sys.exit(app.exec())
