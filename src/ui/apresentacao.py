"""Modo Apresentação — Interface limpa em tema claro acadêmico para projeção da Esteira PDI."""

import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.esteira import (
    MODELO_PADRAO,
    MODELOS_DEMO_DIR,
    PRESETS_DEMO,
    RAIZ,
    ControladorEstabilidadeEsteira,
    PonteSerialESP,
    carregar_modelo,
    detectar_cameras_ativas,
    listar_portas_seriais,
    processar_frame,
)
from src.ui.tema import STYLESHEET, cv2_to_qpixmap


class MiniEtapaCard(QFrame):
    """Card compacto para exibir uma etapa do pipeline ao vivo na faixa inferior."""

    def __init__(self, numero: str, titulo: str, cor_acento: str):
        super().__init__()
        self.setStyleSheet(
            f"MiniEtapaCard {{ background: #ffffff; border: 1px solid #cbd5e1; "
            f"border-top: 3px solid {cor_acento}; border-radius: 10px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)

        hdr = QLabel(f"{numero}  {titulo}")
        hdr.setStyleSheet(f"color: {cor_acento}; font-weight: 800; font-size: 12px; border: none;")
        lay.addWidget(hdr)

        self.lbl_img = QLabel("Aguardando...")
        self.lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_img.setMinimumSize(150, 96)
        self.lbl_img.setMaximumHeight(118)
        self.lbl_img.setStyleSheet(
            "background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; color: #94a3b8; font-size: 11px;"
        )
        lay.addWidget(self.lbl_img, stretch=1)

        self.lbl_info = QLabel("—")
        self.lbl_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_info.setStyleSheet("color: #475569; font-size: 11px; font-weight: 600; border: none;")
        lay.addWidget(self.lbl_info)

    def atualizar(self, img, info: str):
        if img is not None and img.size > 0:
            w = max(120, self.lbl_img.width() - 6)
            h = max(80, self.lbl_img.height() - 6)
            self.lbl_img.setPixmap(cv2_to_qpixmap(img, w, h))
            self.lbl_img.setText("")
        else:
            self.lbl_img.clear()
            self.lbl_img.setText("—")
        self.lbl_info.setText(info)


class ApresentacaoEsteiraWindow(QMainWindow):
    """Janela dedicada de apresentação em tempo real da Esteira PDI (tema claro acadêmico)."""

    MODOS_ROI = [
        ("PDI Clássico (GRAY)", "pdi"),
        ("YOLO + Fallback PDI", "yolo"),
        ("Caixa Fixa (Esteira)", "caixa_fixa"),
        ("Sem ROI", "sem_roi"),
    ]

    def __init__(
        self,
        preset_inicial: str | None = None,
        camera_inicial: int = 0,
        modo_roi_inicial: str = "pdi",
        iniciar_auto: bool = False,
        tela_cheia: bool = False,
    ):
        super().__init__()
        self.setWindowTitle("Modo Apresentação — Esteira Inteligente PDI (Bananas vs. Garrafas)")
        self.resize(1360, 820)
        self.setStyleSheet(STYLESHEET)

        self.modelo = None
        self.extratores: tuple[str, ...] = ("forma_inv", "haralick")
        self.cfg_modelo: dict = {}
        self.cap: cv2.VideoCapture | None = None
        self.esp: PonteSerialESP | None = None
        self.controlador = ControladorEstabilidadeEsteira(janela=5, votos_min=4, conf_min=0.70, margem_min=0.25)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._t_prev = time.perf_counter()

        # Contadores de sessão (conta apenas transições WAIT -> classe estável)
        self._cont_bananas = 0
        self._cont_garrafas = 0
        self._ultimo_estado_contagem = "WAIT"

        self._construir_ui(preset_inicial, camera_inicial, modo_roi_inicial)
        self._registrar_atalhos()

        if tela_cheia:
            self.showFullScreen()
        if iniciar_auto and self.modelo is not None:
            QTimer.singleShot(200, self._alternar_execucao)

    def _construir_ui(self, preset_inicial: str | None, camera_inicial: int, modo_roi_inicial: str):
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(12)

        # --- Cabeçalho institucional ---
        header = QHBoxLayout()
        header.setSpacing(12)

        lbl_titulo = QLabel("🎓 Esteira Inteligente PDI — Classificação de Resíduos em Tempo Real")
        lbl_titulo.setStyleSheet("font-size: 20px; font-weight: 800; color: #1e3a8a;")
        header.addWidget(lbl_titulo, stretch=1)

        self.lbl_badge_fps = QLabel("⏸ PARADO  |  0.0 FPS")
        self.lbl_badge_fps.setStyleSheet(
            "background: #e2e8f0; color: #334155; border-radius: 14px; padding: 6px 14px; font-weight: 800; font-size: 12px;"
        )
        header.addWidget(self.lbl_badge_fps)

        self.btn_toggle_barra = QPushButton("👁 Controles (H)")
        self.btn_toggle_barra.setProperty("variant", "secondary")
        self.btn_toggle_barra.clicked.connect(self._alternar_barra_controles)
        header.addWidget(self.btn_toggle_barra)

        self.btn_fullscreen = QPushButton("⛶ Tela Cheia (F11)")
        self.btn_fullscreen.setProperty("variant", "secondary")
        self.btn_fullscreen.clicked.connect(self._alternar_tela_cheia)
        header.addWidget(self.btn_fullscreen)

        lay.addLayout(header)

        # --- Barra de Controles (ocultável com tecla H) ---
        self.frame_controles = QFrame()
        self.frame_controles.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; }"
        )
        ctrl_lay = QHBoxLayout(self.frame_controles)
        ctrl_lay.setContentsMargins(12, 8, 12, 8)
        ctrl_lay.setSpacing(10)

        ctrl_lay.addWidget(QLabel("Modelo:"))
        self.cmb_modelo = QComboBox()
        self._opcoes_modelo: list[tuple[str, Path]] = []
        for chave, spec in PRESETS_DEMO.items():
            pkl = MODELOS_DEMO_DIR / f"{chave}.pkl"
            if pkl.exists():
                self._opcoes_modelo.append((chave, pkl))
                self.cmb_modelo.addItem(spec["titulo"], chave)
        if MODELO_PADRAO.exists():
            self._opcoes_modelo.append(("modelo_pdi", MODELO_PADRAO))
            self.cmb_modelo.addItem("📦 Modelo Principal (dataset/modelo_pdi.pkl)", "modelo_pdi")
        if not self._opcoes_modelo:
            self.cmb_modelo.addItem("⚠️ Nenhum modelo treinado encontrado", None)
        self.cmb_modelo.currentIndexChanged.connect(self._ao_trocar_modelo)
        ctrl_lay.addWidget(self.cmb_modelo, stretch=2)

        ctrl_lay.addWidget(QLabel("Câmera:"))
        self.cmb_cam = QComboBox()
        self._atualizar_cameras(camera_inicial)
        self.cmb_cam.currentIndexChanged.connect(self._ao_trocar_camera)
        ctrl_lay.addWidget(self.cmb_cam, stretch=1)

        btn_ref_cam = QPushButton("🔄")
        btn_ref_cam.setFixedWidth(36)
        btn_ref_cam.setProperty("variant", "secondary")
        btn_ref_cam.setToolTip("Atualizar lista de câmeras")
        btn_ref_cam.clicked.connect(lambda: self._atualizar_cameras())
        ctrl_lay.addWidget(btn_ref_cam)

        ctrl_lay.addWidget(QLabel("ROI:"))
        self.cmb_roi = QComboBox()
        for rotulo, chave in self.MODOS_ROI:
            self.cmb_roi.addItem(rotulo, chave)
        for i, (_, chave) in enumerate(self.MODOS_ROI):
            if chave == modo_roi_inicial:
                self.cmb_roi.setCurrentIndex(i)
                break
        self.cmb_roi.currentIndexChanged.connect(lambda _: self.controlador.reset())
        ctrl_lay.addWidget(self.cmb_roi)

        self.btn_esp = QPushButton("🔌 ESP32")
        self.btn_esp.setProperty("variant", "secondary")
        self.btn_esp.clicked.connect(self._alternar_esp)
        ctrl_lay.addWidget(self.btn_esp)

        self.btn_testar_img = QPushButton("🖼️ Testar Imagem")
        self.btn_testar_img.setProperty("variant", "secondary")
        self.btn_testar_img.setToolTip("Classifica uma foto do computador e envia o comando ao ESP32 conectado")
        self.btn_testar_img.clicked.connect(self._testar_imagem)
        ctrl_lay.addWidget(self.btn_testar_img)

        self.btn_iniciar = QPushButton("▶ Iniciar Esteira")
        self.btn_iniciar.setProperty("variant", "success")
        self.btn_iniciar.clicked.connect(self._alternar_execucao)
        ctrl_lay.addWidget(self.btn_iniciar)

        lay.addWidget(self.frame_controles)

        # --- Área Principal: Vídeo (Esquerda) + Painel de Decisão (Direita) ---
        corpo = QHBoxLayout()
        corpo.setSpacing(14)

        # Card do Vídeo Ao Vivo
        video_card = QFrame()
        video_card.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 14px; }"
        )
        v_lay = QVBoxLayout(video_card)
        v_lay.setContentsMargins(12, 10, 12, 12)
        v_lay.setSpacing(8)

        v_hdr = QHBoxLayout()
        lbl_vtit = QLabel("📷 Câmera Ao Vivo + Detecção de ROI")
        lbl_vtit.setStyleSheet("font-weight: 800; color: #1e293b; font-size: 14px; border: none;")
        v_hdr.addWidget(lbl_vtit)
        v_hdr.addStretch()
        self.lbl_roi_badge = QLabel("ROI: —")
        self.lbl_roi_badge.setStyleSheet(
            "background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; border-radius: 10px; "
            "padding: 3px 10px; font-weight: 700; font-size: 12px;"
        )
        v_hdr.addWidget(self.lbl_roi_badge)
        v_lay.addLayout(v_hdr)

        self.lbl_video = QLabel("Clique em '▶ Iniciar Esteira' (ou pressione Espaço) para iniciar a demonstração.")
        self.lbl_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_video.setMinimumSize(640, 400)
        self.lbl_video.setStyleSheet(
            "background: #0f172a; color: #cbd5e1; border-radius: 10px; font-size: 15px; font-weight: 600; border: none;"
        )
        v_lay.addWidget(self.lbl_video, stretch=1)
        corpo.addWidget(video_card, stretch=3)

        # Coluna Direita: Decisão + Contadores + Hardware ESP32
        dir_col = QVBoxLayout()
        dir_col.setSpacing(12)

        # 1) Card Gigante de Resultado
        self.card_resultado = QFrame()
        self.card_resultado.setStyleSheet(
            "QFrame { background: #ffffff; border: 2px solid #cbd5e1; border-radius: 14px; }"
        )
        res_lay = QVBoxLayout(self.card_resultado)
        res_lay.setContentsMargins(18, 16, 18, 16)
        res_lay.setSpacing(10)

        lbl_r_sub = QLabel("CLASSIFICAÇÃO EM TEMPO REAL")
        lbl_r_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_r_sub.setStyleSheet("color: #64748b; font-size: 11px; font-weight: 800; letter-spacing: 1px; border: none;")
        res_lay.addWidget(lbl_r_sub)

        self.lbl_classe = QLabel("⏳ AGUARDANDO")
        self.lbl_classe.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_classe.setStyleSheet("color: #334155; font-size: 30px; font-weight: 900; border: none;")
        res_lay.addWidget(self.lbl_classe)

        self.lbl_conf = QLabel("—")
        self.lbl_conf.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_conf.setStyleSheet("color: #475569; font-size: 46px; font-weight: 900; border: none;")
        res_lay.addWidget(self.lbl_conf)

        self.bar_conf = QProgressBar()
        self.bar_conf.setRange(0, 100)
        self.bar_conf.setValue(0)
        self.bar_conf.setFormat("Confiança: 0%")
        self.bar_conf.setFixedHeight(26)
        res_lay.addWidget(self.bar_conf)

        self.lbl_status_detalhe = QLabel("Esteira pronta para receber o próximo item.")
        self.lbl_status_detalhe.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_status_detalhe.setWordWrap(True)
        self.lbl_status_detalhe.setStyleSheet("color: #475569; font-size: 13px; font-weight: 600; border: none;")
        res_lay.addWidget(self.lbl_status_detalhe)
        dir_col.addWidget(self.card_resultado, stretch=2)

        # 2) Card Contadores da Sessão
        cont_card = QFrame()
        cont_card.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 14px; }"
        )
        c_lay = QVBoxLayout(cont_card)
        c_lay.setContentsMargins(14, 10, 14, 10)
        c_lay.setSpacing(8)

        c_hdr = QHBoxLayout()
        lbl_ctit = QLabel("📊 Contagem da Sessão")
        lbl_ctit.setStyleSheet("font-weight: 800; color: #1e293b; font-size: 13px; border: none;")
        c_hdr.addWidget(lbl_ctit)
        c_hdr.addStretch()
        btn_zerar = QPushButton("↺ Zerar")
        btn_zerar.setProperty("variant", "secondary")
        btn_zerar.setFixedHeight(26)
        btn_zerar.clicked.connect(self._zerar_contadores)
        c_hdr.addWidget(btn_zerar)
        c_lay.addLayout(c_hdr)

        cnt_row = QHBoxLayout()
        cnt_row.setSpacing(10)

        self.lbl_cnt_banana = QLabel("🍌 Bananas\n0")
        self.lbl_cnt_banana.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cnt_banana.setStyleSheet(
            "background: #fef3c7; border: 1px solid #fcd34d; border-radius: 10px; "
            "color: #92400e; font-size: 17px; font-weight: 800; padding: 10px;"
        )
        cnt_row.addWidget(self.lbl_cnt_banana)

        self.lbl_cnt_garrafa = QLabel("🍾 Garrafas\n0")
        self.lbl_cnt_garrafa.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cnt_garrafa.setStyleSheet(
            "background: #dbeafe; border: 1px solid #93c5fd; border-radius: 10px; "
            "color: #1e3a8a; font-size: 17px; font-weight: 800; padding: 10px;"
        )
        cnt_row.addWidget(self.lbl_cnt_garrafa)
        c_lay.addLayout(cnt_row)
        dir_col.addWidget(cont_card)

        # 3) Card Hardware ESP32 + Info do Modelo
        esp_card = QFrame()
        esp_card.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 14px; }"
        )
        e_lay = QVBoxLayout(esp_card)
        e_lay.setContentsMargins(14, 10, 14, 10)
        e_lay.setSpacing(6)

        self.lbl_esp_info = QLabel("⚪ ESP32: Modo Simulador (clique em 🔌 ESP32 para conectar)")
        self.lbl_esp_info.setWordWrap(True)
        self.lbl_esp_info.setStyleSheet("color: #475569; font-weight: 700; font-size: 12px; border: none;")
        e_lay.addWidget(self.lbl_esp_info)

        self.lbl_modelo_info = QLabel("Modelo: —")
        self.lbl_modelo_info.setWordWrap(True)
        self.lbl_modelo_info.setStyleSheet("color: #64748b; font-size: 11px; font-weight: 600; border: none;")
        e_lay.addWidget(self.lbl_modelo_info)

        atalhos = QLabel("Atalhos: [Espaço] Iniciar/Parar  •  [F11] Tela Cheia  •  [H] Ocultar Barra  •  [R] ROI  •  [W] WAIT")
        atalhos.setWordWrap(True)
        atalhos.setStyleSheet("color: #94a3b8; font-size: 11px; border: none;")
        e_lay.addWidget(atalhos)
        dir_col.addWidget(esp_card)

        corpo.addLayout(dir_col, stretch=2)
        lay.addLayout(corpo, stretch=1)

        # --- Faixa Inferior: Mini-Etapas do Pipeline Ao Vivo ---
        pipe_row = QHBoxLayout()
        pipe_row.setSpacing(8)
        self.mini_roi = MiniEtapaCard("1.", "Recorte ROI", "#0284c7")
        self.mini_pre = MiniEtapaCard("2.", "Pré-processamento", "#7c3aed")
        self.mini_mask = MiniEtapaCard("3.", "Máscara + Morfologia", "#0d9488")
        self.mini_ent = MiniEtapaCard("4.", "Objeto Segmentado", "#16a34a")

        for idx, card in enumerate((self.mini_roi, self.mini_pre, self.mini_mask, self.mini_ent)):
            pipe_row.addWidget(card, stretch=1)
            if idx < 3:
                seta = QLabel("➜")
                seta.setAlignment(Qt.AlignmentFlag.AlignCenter)
                seta.setStyleSheet("font-size: 18px; color: #94a3b8; font-weight: 900;")
                pipe_row.addWidget(seta)

        lay.addLayout(pipe_row)

        # Seleciona preset inicial e carrega modelo após todos os widgets existirem
        self.cmb_modelo.blockSignals(True)
        if preset_inicial:
            for i, (chave, _) in enumerate(self._opcoes_modelo):
                if chave == preset_inicial:
                    self.cmb_modelo.setCurrentIndex(i)
                    break
        self.cmb_modelo.blockSignals(False)
        self._ao_trocar_modelo(self.cmb_modelo.currentIndex())

    def _registrar_atalhos(self):
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, self._alternar_tela_cheia)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._ao_esc)
        QShortcut(QKeySequence("H"), self, self._alternar_barra_controles)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._alternar_execucao)
        QShortcut(QKeySequence("R"), self, self._ciclar_roi)
        QShortcut(QKeySequence("W"), self, self._forcar_wait)

    def _ao_esc(self):
        if self.isFullScreen():
            self.showNormal()
            self.btn_fullscreen.setText("⛶ Tela Cheia (F11)")

    def _alternar_tela_cheia(self):
        if self.isFullScreen():
            self.showNormal()
            self.btn_fullscreen.setText("⛶ Tela Cheia (F11)")
        else:
            self.showFullScreen()
            self.btn_fullscreen.setText("🗗 Janela (F11)")

    def _alternar_barra_controles(self):
        vis = not self.frame_controles.isVisible()
        self.frame_controles.setVisible(vis)
        self.btn_toggle_barra.setText("👁 Ocultar Controles (H)" if vis else "👁 Mostrar Controles (H)")

    def _ciclar_roi(self):
        prox = (self.cmb_roi.currentIndex() + 1) % self.cmb_roi.count()
        self.cmb_roi.setCurrentIndex(prox)
        self.controlador.reset()

    def _forcar_wait(self):
        self.controlador.reset()
        self._ultimo_estado_contagem = "WAIT"
        if self.esp is not None:
            self.esp.enviar("WAIT", forcar=True)
        self._atualizar_card_decisao("WAIT", "Esteira reiniciada manualmente (WAIT).")

    def _zerar_contadores(self):
        self._cont_bananas = 0
        self._cont_garrafas = 0
        self.lbl_cnt_banana.setText("🍌 Bananas\n0")
        self.lbl_cnt_garrafa.setText("🍾 Garrafas\n0")

    def _atualizar_cameras(self, preferida: int | None = None):
        rodando = self.timer.isActive()
        if rodando:
            self._alternar_execucao()
        self.cmb_cam.blockSignals(True)
        self.cmb_cam.clear()
        ativas = detectar_cameras_ativas()
        if ativas:
            for idx, nome in ativas:
                self.cmb_cam.addItem(nome, idx)
            if preferida is not None:
                for i in range(self.cmb_cam.count()):
                    if self.cmb_cam.itemData(i) == preferida:
                        self.cmb_cam.setCurrentIndex(i)
                        break
        else:
            self.cmb_cam.addItem("Câmera padrão (0)", 0)
        self.cmb_cam.blockSignals(False)

    def _ao_trocar_camera(self, _idx: int):
        if not self.timer.isActive():
            return
        cam_idx = self.cmb_cam.currentData()
        if cam_idx is None:
            return
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(int(cam_idx))
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.controlador.reset()
        else:
            self._alternar_execucao()
            QMessageBox.warning(self, "Câmera", f"Não foi possível abrir a câmera {cam_idx}.")

    def _ao_trocar_modelo(self, idx: int):
        if idx < 0 or idx >= len(self._opcoes_modelo):
            self.modelo = None
            return
        chave, pkl = self._opcoes_modelo[idx]
        try:
            self.modelo, self.extratores, self.cfg_modelo = carregar_modelo(pkl)
            meta_txt = ""
            with open(pkl, "rb") as f:
                raw = pickle.load(f)
            if isinstance(raw, dict):
                f1 = raw.get("f1_mean") or raw.get("metricas", {}).get("f1_mean")
                n_am = raw.get("n_amostras") or raw.get("metricas", {}).get("n_amostras")
                if f1 and n_am:
                    meta_txt = f" | F1={f1:.2f}% ({n_am} imgs)"
            self.lbl_modelo_info.setText(
                f"🧠 {pkl.name} • Extratores: {', '.join(self.extratores)}{meta_txt}"
            )
            self.controlador.reset()
        except Exception as exc:
            self.modelo = None
            self.lbl_modelo_info.setText(f"⚠️ Erro ao carregar {chave}: {exc}")

    def _alternar_esp(self):
        if self.esp is not None:
            ja_conectada = self.esp.conectado
            self.esp.fechar()
            self.esp = None
            if ja_conectada:
                self.btn_esp.setText("🔌 ESP32")
                self.lbl_esp_info.setText("⚪ ESP32: Desconectada (Modo Simulador)")
                return
        portas = listar_portas_seriais()
        porta_fb = portas[0] if portas else None
        self.esp = PonteSerialESP(porta_fb, baud=115200, modo="auto")
        if self.esp.conectado:
            self.btn_esp.setText("🟢 ESP32 OK")
            self.lbl_esp_info.setText(f"🟢 ESP32 Conectada via {self.esp.canal_ativo}")
        else:
            detalhe = f" ({self.esp.ultimo_erro})" if self.esp.ultimo_erro else ""
            self.lbl_esp_info.setText(f"⚪ ESP32 não detectada em Wi-Fi (192.168.4.1) nem USB{detalhe}")
            QMessageBox.information(
                self,
                "ESP32",
                f"ESP32 não encontrada via Wi-Fi (SSID 'EsteiraPDI' / 192.168.4.1) nem via USB Serial{detalhe}.\n"
                "Rodando em Modo Simulador (tentando reconectar em segundo plano).",
            )

    def _testar_imagem(self):
        if self.modelo is None:
            QMessageBox.warning(self, "Modelo", "Nenhum modelo treinado disponível.")
            return

        if self.timer.isActive():
            self._alternar_execucao()

        pasta_inicial = str(RAIZ / "dataset") if (RAIZ / "dataset").exists() else str(RAIZ)
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Escolher imagem para testar (e enviar ao ESP32)",
            pasta_inicial,
            "Imagens (*.jpg *.jpeg *.png *.bmp *.webp);;Todos os arquivos (*)",
        )
        if not caminho:
            return

        img = cv2.imread(caminho)
        if img is None:
            QMessageBox.warning(self, "Imagem", f"Não foi possível ler a imagem:\n{caminho}")
            return

        modo_roi = self.cmb_roi.currentData() or "pdi"
        t0 = time.perf_counter()
        res, probs, motivo = processar_frame(img, self.modelo, self.extratores, self.cfg_modelo, modo_roi)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if probs is None:
            cmd = "WAIT"
            status = f"Imagem sem objeto válido ({motivo}) • {dt_ms:.0f} ms"
        else:
            pred = int(np.argmax(probs))
            conf = int(round(float(probs[pred]) * 100.0))
            cmd = f"B:{conf}" if pred == 1 else f"G:{conf}"
            status = f"Foto testada: {Path(caminho).name} ({dt_ms:.0f} ms)"

        self.lbl_badge_fps.setText(f"🖼️ FOTO  |  {dt_ms:.0f} ms")
        self.lbl_badge_fps.setStyleSheet(
            "background: #e0e7ff; color: #3730a3; border-radius: 14px; padding: 6px 14px; font-weight: 800; font-size: 12px;"
        )
        self.lbl_roi_badge.setText(f"ROI: {res.get('label_roi', modo_roi)}")

        vw = max(480, self.lbl_video.width() - 8)
        vh = max(320, self.lbl_video.height() - 8)
        self.lbl_video.setPixmap(cv2_to_qpixmap(res["roi_vis"], vw, vh))

        self._ultimo_estado_contagem = "WAIT"
        self._atualizar_card_decisao(cmd, status)

        self.mini_roi.atualizar(res.get("roi_bgr_feat"), res.get("label_roi", "ROI"))
        self.mini_pre.atualizar(res.get("preproc_roi"), self._rotulo_preproc())
        lim = res.get("limiar_otsu")
        lim_s = f"Otsu T={lim:.0f}" if lim is not None else "Segmentado"
        self.mini_mask.atualizar(res.get("mask_feat"), f"{lim_s} • {res.get('pct_cobertura', 0.0):.1f}%")
        self.mini_ent.atualizar(res.get("entrada_rf"), f"{len(self.extratores)} extratores ativos")

        if self.esp is not None and self.esp.conectado:
            if cmd != "WAIT":
                self.esp.enviar("WAIT", forcar=True)
                QTimer.singleShot(90, lambda c=cmd: self.esp is not None and self.esp.conectado and self.esp.enviar(c, forcar=True))
            else:
                self.esp.enviar("WAIT", forcar=True)
            self.lbl_esp_info.setText(f"🟢 ESP32 ({self.esp.canal_ativo}) ← {cmd}")
        else:
            self.lbl_esp_info.setText(f"⚪ ESP32 offline — clique em '🔌 ESP32' para enviar '{cmd}'")

    def _alternar_execucao(self):
        if self.timer.isActive():
            self.timer.stop()
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self.esp is not None:
                self.esp.enviar("WAIT", forcar=True)
            self.btn_iniciar.setText("▶ Iniciar Esteira")
            self.btn_iniciar.setProperty("variant", "success")
            self.btn_iniciar.style().unpolish(self.btn_iniciar)
            self.btn_iniciar.style().polish(self.btn_iniciar)
            self.lbl_badge_fps.setText("⏸ PARADO  |  0.0 FPS")
            self.lbl_badge_fps.setStyleSheet(
                "background: #e2e8f0; color: #334155; border-radius: 14px; padding: 6px 14px; font-weight: 800; font-size: 12px;"
            )
            return

        if self.modelo is None:
            QMessageBox.warning(self, "Modelo", "Nenhum modelo treinado disponível. Treine os presets no Estúdio PDI primeiro.")
            return

        cam_idx = self.cmb_cam.currentData()
        cam_idx = 0 if cam_idx is None else int(cam_idx)
        self.cap = cv2.VideoCapture(cam_idx)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            QMessageBox.warning(self, "Câmera", f"Não foi possível abrir a Câmera {cam_idx}.")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.controlador.reset()
        self._ultimo_estado_contagem = "WAIT"
        self._t_prev = time.perf_counter()
        self.btn_iniciar.setText("⏹ Parar Esteira")
        self.btn_iniciar.setProperty("variant", "danger")
        self.btn_iniciar.style().unpolish(self.btn_iniciar)
        self.btn_iniciar.style().polish(self.btn_iniciar)
        self.timer.start(45)

    def _atualizar_card_decisao(self, cmd: str, status: str):
        if cmd.startswith("B:"):
            conf = int(cmd.split(":")[1])
            self.card_resultado.setStyleSheet(
                "QFrame { background: #fffbeb; border: 3px solid #d97706; border-radius: 14px; }"
            )
            self.lbl_classe.setText("🍌 BANANA — ORGÂNICO")
            self.lbl_classe.setStyleSheet("color: #92400e; font-size: 28px; font-weight: 900; border: none;")
            self.lbl_conf.setText(f"{conf}%")
            self.lbl_conf.setStyleSheet("color: #d97706; font-size: 48px; font-weight: 900; border: none;")
            self.bar_conf.setValue(conf)
            self.bar_conf.setFormat(f"Confiança: {conf}%")
            self.bar_conf.setStyleSheet("QProgressBar::chunk { background-color: #d97706; border-radius: 5px; }")
            self.lbl_status_detalhe.setText("Descarte direcionado para ORGÂNICO  •  Comando ESP: " + cmd)
            if self._ultimo_estado_contagem != "B":
                self._cont_bananas += 1
                self.lbl_cnt_banana.setText(f"🍌 Bananas\n{self._cont_bananas}")
                self._ultimo_estado_contagem = "B"
        elif cmd.startswith("G:"):
            conf = int(cmd.split(":")[1])
            self.card_resultado.setStyleSheet(
                "QFrame { background: #eff6ff; border: 3px solid #2563eb; border-radius: 14px; }"
            )
            self.lbl_classe.setText("🍾 GARRAFA — RECICLÁVEL")
            self.lbl_classe.setStyleSheet("color: #1e3a8a; font-size: 28px; font-weight: 900; border: none;")
            self.lbl_conf.setText(f"{conf}%")
            self.lbl_conf.setStyleSheet("color: #2563eb; font-size: 48px; font-weight: 900; border: none;")
            self.bar_conf.setValue(conf)
            self.bar_conf.setFormat(f"Confiança: {conf}%")
            self.bar_conf.setStyleSheet("QProgressBar::chunk { background-color: #2563eb; border-radius: 5px; }")
            self.lbl_status_detalhe.setText("Descarte direcionado para RECICLÁVEL  •  Comando ESP: " + cmd)
            if self._ultimo_estado_contagem != "G":
                self._cont_garrafas += 1
                self.lbl_cnt_garrafa.setText(f"🍾 Garrafas\n{self._cont_garrafas}")
                self._ultimo_estado_contagem = "G"
        else:
            self.card_resultado.setStyleSheet(
                "QFrame { background: #ffffff; border: 2px solid #cbd5e1; border-radius: 14px; }"
            )
            self.lbl_classe.setText("⏳ AGUARDANDO")
            self.lbl_classe.setStyleSheet("color: #475569; font-size: 28px; font-weight: 900; border: none;")
            self.lbl_conf.setText("—")
            self.lbl_conf.setStyleSheet("color: #94a3b8; font-size: 44px; font-weight: 900; border: none;")
            self.bar_conf.setValue(0)
            self.bar_conf.setFormat("Aguardando objeto estável...")
            self.bar_conf.setStyleSheet("QProgressBar::chunk { background-color: #94a3b8; border-radius: 5px; }")
            self.lbl_status_detalhe.setText(status)
            self._ultimo_estado_contagem = "WAIT"

    def _tick(self):
        if self.cap is None or self.modelo is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return

        modo_roi = self.cmb_roi.currentData() or "pdi"
        res, cmd, status, _ = self.controlador.atualizar(
            frame, self.modelo, self.extratores, self.cfg_modelo, modo_roi
        )

        agora = time.perf_counter()
        fps = 1.0 / max(agora - self._t_prev, 1e-4)
        self._t_prev = agora

        if self.esp is not None and self.esp.conectado:
            self.esp.enviar(cmd)

        self.lbl_badge_fps.setText(f"● AO VIVO  |  {fps:4.1f} FPS")
        self.lbl_badge_fps.setStyleSheet(
            "background: #dcfce7; color: #166534; border-radius: 14px; padding: 6px 14px; font-weight: 800; font-size: 12px;"
        )
        self.lbl_roi_badge.setText(f"ROI: {res.get('label_roi', modo_roi)}")

        vw = max(480, self.lbl_video.width() - 8)
        vh = max(320, self.lbl_video.height() - 8)
        self.lbl_video.setPixmap(cv2_to_qpixmap(res["roi_vis"], vw, vh))

        self._atualizar_card_decisao(cmd, status)

        # Mini-etapas do pipeline ao vivo
        self.mini_roi.atualizar(res.get("roi_bgr_feat"), res.get("label_roi", "ROI"))
        self.mini_pre.atualizar(res.get("preproc_roi"), self._rotulo_preproc())
        lim = res.get("limiar_otsu")
        lim_s = f"Otsu T={lim:.0f}" if lim is not None else "Segmentado"
        self.mini_mask.atualizar(res.get("mask_feat"), f"{lim_s} • {res.get('pct_cobertura', 0.0):.1f}%")
        self.mini_ent.atualizar(res.get("entrada_rf"), f"{len(self.extratores)} extratores ativos")

    def _rotulo_preproc(self) -> str:
        """Formata o resumo de pré-processamento ativo do modelo para o mini-card."""
        canal = self.cfg_modelo.get("canal", "V")
        filtro = self.cfg_modelo.get("filtro", "Mediana")
        fk = int(self.cfg_modelo.get("filtro_ksize", 5))
        gamma = float(self.cfg_modelo.get("gamma", 2.0))
        rz = self.cfg_modelo.get("resize_max_lado", 512)
        mk = int(self.cfg_modelo.get("morf_ksize", 5))
        return f"Canal {canal} • {filtro} {fk}×{fk} • γ={gamma:.1f} • {rz}px • Morf {mk}×{mk}"

    def closeEvent(self, event):
        if self.timer.isActive():
            self.timer.stop()
        if self.cap is not None:
            self.cap.release()
        if self.esp is not None:
            self.esp.fechar()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="Modo Apresentação — Esteira PDI (Tema Claro Acadêmico).")
    parser.add_argument("--preset", choices=list(PRESETS_DEMO.keys()), default=None, help="Preset inicial.")
    parser.add_argument("--camera", type=int, default=0, help="Índice da câmera inicial.")
    parser.add_argument("--roi", choices=["pdi", "yolo", "caixa_fixa", "sem_roi"], default="pdi", help="Modo de ROI.")
    parser.add_argument("--auto", action="store_true", help="Inicia a câmera automaticamente ao abrir.")
    parser.add_argument("--fullscreen", action="store_true", help="Abre diretamente em tela cheia.")
    args, qt_args = parser.parse_known_args()

    app = QApplication([sys.argv[0], *qt_args])
    win = ApresentacaoEsteiraWindow(
        preset_inicial=args.preset,
        camera_inicial=args.camera,
        modo_roi_inicial=args.roi,
        iniciar_auto=args.auto,
        tela_cheia=args.fullscreen,
    )
    win.show()
    sys.exit(app.exec())
