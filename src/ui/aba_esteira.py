"""Aba 3 do Estúdio PDI: Esteira Ao Vivo + ESP32 + atalho para o Modo Apresentação."""

import pickle
import time
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.esteira import (
    MODELOS_DEMO_DIR,
    PRESETS_DEMO,
    RAIZ,
    PonteSerialESP,
    carregar_modelo as carregar_modelo_demo,
    desenhar_painel as desenhar_painel_esteira,
    detectar_cameras_ativas,
    listar_portas_seriais,
    processar_frame,
)
from src.ui.tema import cv2_to_qpixmap
from src.ui.workers import TreinoPresetsWorker


class AbaEsteiraMixin:
    """Constrói e controla a Aba 3 (Esteira Ao Vivo + ESP32) e abre o Modo Apresentação."""

    def _construir_aba_esteira(self):
        lay = QHBoxLayout(self.tab_esteira)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(12)

        ctrl_col = QVBoxLayout()
        ctrl_col.setSpacing(10)
        ctrl_wrap = QWidget()
        ctrl_wrap.setFixedWidth(340)
        ctrl_wrap.setLayout(ctrl_col)

        # 1) Presets Pré-treinados
        grp_p = QGroupBox("1. Modelo da Esteira (Presets)")
        lp = QVBoxLayout(grp_p)
        self._esteira_preset_keys = list(PRESETS_DEMO.keys())
        self.cmb_esteira_preset = QComboBox()
        self.cmb_esteira_preset.addItems([PRESETS_DEMO[k]["titulo"] for k in self._esteira_preset_keys])
        self.cmb_esteira_preset.currentIndexChanged.connect(self._carregar_preset_esteira)
        lp.addWidget(self.cmb_esteira_preset)

        self.lbl_esteira_mod_status = QLabel("Status do modelo: —")
        self.lbl_esteira_mod_status.setWordWrap(True)
        self.lbl_esteira_mod_status.setStyleSheet("color: #334155; font-size: 12px; font-weight: 600;")
        lp.addWidget(self.lbl_esteira_mod_status)

        self.btn_treinar_4 = QPushButton("🧠 Treinar Todos os Presets")
        self.btn_treinar_4.clicked.connect(self._treinar_4_presets)
        lp.addWidget(self.btn_treinar_4)
        ctrl_col.addWidget(grp_p)

        # 2) Câmera & ROI
        grp_cam = QGroupBox("2. Câmera && ROI em Tempo Real")
        lc = QVBoxLayout(grp_cam)
        lc.addWidget(QLabel("Câmera ativa (PC ou webcam virtual do celular):"))
        cam_row = QHBoxLayout()
        self.cmb_esteira_cam = QComboBox()
        self.cmb_esteira_cam.currentIndexChanged.connect(self._ao_trocar_camera_esteira)
        cam_row.addWidget(self.cmb_esteira_cam, stretch=1)
        btn_ref_cam = QPushButton("🔄")
        btn_ref_cam.setFixedWidth(36)
        btn_ref_cam.setProperty("variant", "secondary")
        btn_ref_cam.setToolTip("Procurar câmeras ativas")
        btn_ref_cam.clicked.connect(self._atualizar_cameras_esteira)
        cam_row.addWidget(btn_ref_cam)
        lc.addLayout(cam_row)

        lc.addWidget(QLabel("Método de ROI:"))
        self.cmb_esteira_roi = QComboBox()
        self.cmb_esteira_roi.addItems(["PDI Clássico (GRAY)", "YOLO + Fallback (GRAY)", "Caixa Fixa (Esteira)", "Sem ROI"])
        lc.addWidget(self.cmb_esteira_roi)

        self.btn_esteira_toggle = QPushButton("▶ Iniciar Esteira Ao Vivo")
        self.btn_esteira_toggle.setProperty("variant", "success")
        self.btn_esteira_toggle.clicked.connect(self._alternar_esteira)
        lc.addWidget(self.btn_esteira_toggle)

        self.btn_esteira_testar_img = QPushButton("🖼️ Testar Imagem (Foto → ESP32)")
        self.btn_esteira_testar_img.setProperty("variant", "secondary")
        self.btn_esteira_testar_img.setToolTip("Classifica uma foto do computador com o preset atual e envia ao ESP32 conectado")
        self.btn_esteira_testar_img.clicked.connect(self._testar_imagem_esteira)
        lc.addWidget(self.btn_esteira_testar_img)

        self.btn_modo_apresentacao = QPushButton("🎬 Abrir Modo Apresentação (Tela Cheia)")
        self.btn_modo_apresentacao.setToolTip("Abre a interface limpa de apresentação da esteira para projetor/defesa")
        self.btn_modo_apresentacao.clicked.connect(self._abrir_modo_apresentacao)
        lc.addWidget(self.btn_modo_apresentacao)
        ctrl_col.addWidget(grp_cam)

        # 3) Conexão ESP32 (Wi-Fi Auto + Serial USB)
        grp_esp = QGroupBox("3. Hardware ESP32 (Wi-Fi Auto / Serial USB)")
        le = QVBoxLayout(grp_esp)
        porta_row = QHBoxLayout()
        self.cmb_esp_porta = QComboBox()
        porta_row.addWidget(self.cmb_esp_porta, stretch=1)
        btn_ref = QPushButton("🔄")
        btn_ref.setFixedWidth(36)
        btn_ref.setProperty("variant", "secondary")
        btn_ref.setToolTip("Atualizar portas seriais USB")
        btn_ref.clicked.connect(self._atualizar_portas_esp)
        porta_row.addWidget(btn_ref)
        le.addLayout(porta_row)

        self.btn_esp_conectar = QPushButton("🔌 Conectar ESP32 (Wi-Fi / USB)")
        self.btn_esp_conectar.clicked.connect(self._alternar_esp)
        le.addWidget(self.btn_esp_conectar)

        self.lbl_esp_status = QLabel("⚪ Modo Simulador (nenhuma ESP conectada)")
        self.lbl_esp_status.setWordWrap(True)
        self.lbl_esp_status.setStyleSheet("color: #475569; font-weight: 700; font-size: 12px;")
        le.addWidget(self.lbl_esp_status)

        le.addWidget(QLabel("Teste direto de LEDs / LCD:"))
        tst_row = QHBoxLayout()
        btn_tb = QPushButton("🍌 B:95")
        btn_tb.setProperty("variant", "secondary")
        btn_tb.clicked.connect(lambda: self._enviar_cmd_esp("B:95", forcar=True))
        btn_tg = QPushButton("🍾 G:95")
        btn_tg.setProperty("variant", "secondary")
        btn_tg.clicked.connect(lambda: self._enviar_cmd_esp("G:95", forcar=True))
        btn_tw = QPushButton("⏸ WAIT")
        btn_tw.setProperty("variant", "secondary")
        btn_tw.clicked.connect(lambda: self._enviar_cmd_esp("WAIT", forcar=True))
        for b in (btn_tb, btn_tg, btn_tw):
            tst_row.addWidget(b)
        le.addLayout(tst_row)
        ctrl_col.addWidget(grp_esp)

        self.txt_esp_log = QTextEdit()
        self.txt_esp_log.setReadOnly(True)
        self.txt_esp_log.setMaximumHeight(130)
        ctrl_col.addWidget(self.txt_esp_log)
        ctrl_col.addStretch()
        lay.addWidget(ctrl_wrap)

        vis_col = QVBoxLayout()
        vis_col.setSpacing(10)

        self.lbl_esteira_decisao = QLabel("ESTEIRA PRONTA — Clique em '▶ Iniciar Esteira Ao Vivo'")
        self.lbl_esteira_decisao.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_esteira_decisao.setStyleSheet(
            "background: #f8fafc; border: 2px solid #cbd5e1; border-radius: 12px; padding: 14px; font-size: 22px; font-weight: 800; color: #334155;"
        )
        vis_col.addWidget(self.lbl_esteira_decisao)

        self.lbl_esteira_video = QLabel("Pré-visualização da câmera + ROI + Máscara aparecerá aqui.")
        self.lbl_esteira_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_esteira_video.setMinimumSize(640, 440)
        self.lbl_esteira_video.setStyleSheet("background: #0f172a; color: #94a3b8; border-radius: 10px; font-size: 14px;")
        vis_col.addWidget(self.lbl_esteira_video, stretch=1)

        lay.addLayout(vis_col, stretch=1)
        self._atualizar_cameras_esteira()
        self._atualizar_portas_esp()

    def _abrir_modo_apresentacao(self):
        """Fecha câmeras locais para evitar conflito e abre a janela dedicada de Modo Apresentação."""
        if self.timer_webcam.isActive():
            self._alternar_webcam()
        if self.timer_esteira.isActive():
            self._alternar_esteira()
        if self.esp_ponte is not None and self.esp_ponte.conectado:
            self._alternar_esp()

        from src.ui.apresentacao import ApresentacaoEsteiraWindow

        preset_key = self._esteira_preset_keys[self.cmb_esteira_preset.currentIndex()]
        cam_idx = self.cmb_esteira_cam.currentData()
        mapa_roi = {0: "pdi", 1: "yolo", 2: "caixa_fixa", 3: "sem_roi"}
        modo_roi = mapa_roi.get(self.cmb_esteira_roi.currentIndex(), "pdi")

        self._janela_apresentacao = ApresentacaoEsteiraWindow(
            preset_inicial=preset_key,
            camera_inicial=0 if cam_idx is None else int(cam_idx),
            modo_roi_inicial=modo_roi,
        )
        self._janela_apresentacao.show()

    def _atualizar_cameras_esteira(self):
        rodando = self.timer_esteira.isActive()
        if rodando:
            self._alternar_esteira()
        self.cmb_esteira_cam.blockSignals(True)
        self.cmb_esteira_cam.clear()
        ativas = detectar_cameras_ativas()
        if ativas:
            for idx, nome in ativas:
                self.cmb_esteira_cam.addItem(nome, idx)
        else:
            self.cmb_esteira_cam.addItem("Nenhuma câmera detectada (0)", 0)
        self.cmb_esteira_cam.blockSignals(False)

    def _ao_trocar_camera_esteira(self, _idx: int):
        if not self.timer_esteira.isActive():
            return
        cam_idx = self.cmb_esteira_cam.currentData()
        if cam_idx is None:
            return
        if self.cap_esteira is not None:
            self.cap_esteira.release()
        self.cap_esteira = cv2.VideoCapture(int(cam_idx))
        if self.cap_esteira.isOpened():
            self.cap_esteira.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap_esteira.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._ctrl_esteira.reset()
            self._log_esp(f"Câmera trocada ao vivo para índice {cam_idx}.")
        else:
            self._alternar_esteira()
            QMessageBox.warning(self, "Câmera", f"Não foi possível abrir a câmera de índice {cam_idx}.")

    def _log_esp(self, msg: str):
        self.txt_esp_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _atualizar_portas_esp(self):
        portas = listar_portas_seriais()
        self.cmb_esp_porta.clear()
        if portas:
            self.cmb_esp_porta.addItems(portas)
        else:
            self.cmb_esp_porta.addItem("Nenhuma porta USB encontrada")

    def _alternar_esp(self):
        if self.esp_ponte is not None:
            ja_conectada = self.esp_ponte.conectado
            self.esp_ponte.fechar()
            self.esp_ponte = None
            if ja_conectada:
                self.btn_esp_conectar.setText("🔌 Conectar ESP32 (Wi-Fi / USB)")
                self.lbl_esp_status.setText("⚪ Desconectada (Modo Simulador)")
                self._log_esp("ESP32 desconectada.")
                return

        porta = self.cmb_esp_porta.currentText()
        porta_fb = porta if (porta and not porta.startswith("Nenhuma")) else "AUTO"
        self.esp_ponte = PonteSerialESP(porta_fb, baud=115200, modo="auto")
        if self.esp_ponte.conectado:
            self.btn_esp_conectar.setText("⏹ Desconectar ESP32")
            self.lbl_esp_status.setText(f"🟢 Conectada via {self.esp_ponte.canal_ativo}")
            self._log_esp(f"Conectada via {self.esp_ponte.canal_ativo}.")
        else:
            detalhe = self.esp_ponte.ultimo_erro or "verifique Wi-Fi 'EsteiraPDI' ou cabo USB"
            self.esp_ponte.fechar()
            self.esp_ponte = None
            self.lbl_esp_status.setText(f"⚪ ESP32 não detectada em Wi-Fi (192.168.4.1) nem USB ({detalhe})")
            self._log_esp(f"ESP32 offline: {detalhe}.")

    def _testar_imagem_esteira(self):
        if self.esteira_modelo is None:
            QMessageBox.warning(self, "Modelo", "Carregue ou treine um preset primeiro.")
            return
        if self.timer_esteira.isActive():
            self._alternar_esteira()

        pasta_ini = str(RAIZ / "dataset") if (RAIZ / "dataset").exists() else str(RAIZ)
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Escolher foto para testar na Esteira (e enviar ao ESP32)",
            pasta_ini,
            "Imagens (*.jpg *.jpeg *.png *.bmp *.webp);;Todos os arquivos (*)",
        )
        if not caminho:
            return
        img = cv2.imread(caminho)
        if img is None:
            QMessageBox.warning(self, "Imagem", f"Não foi possível ler a imagem:\n{caminho}")
            return

        mapa_roi = {0: "pdi", 1: "yolo", 2: "caixa_fixa", 3: "sem_roi"}
        modo_roi = mapa_roi.get(self.cmb_esteira_roi.currentIndex(), "pdi")
        t0 = time.perf_counter()
        res, probs, motivo = processar_frame(img, self.esteira_modelo, self.esteira_extratores, self.esteira_cfg, modo_roi)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if probs is None:
            cmd = "WAIT"
            status = f"Sem objeto válido ({motivo}) • {dt_ms:.0f} ms"
            cor = (100, 116, 139)
            self.lbl_esteira_decisao.setStyleSheet(
                "background: #f8fafc; border: 2px solid #cbd5e1; border-radius: 12px; padding: 14px; font-size: 20px; font-weight: 800; color: #334155;"
            )
            self.lbl_esteira_decisao.setText(status)
        else:
            pred = int(np.argmax(probs))
            conf = int(round(float(probs[pred]) * 100.0))
            if pred == 1:
                cmd = f"B:{conf}"
                status = f"BANANA ({conf}%) — {caminho.split('/')[-1]} ({dt_ms:.0f} ms)"
                cor = (24, 150, 230)
                self.lbl_esteira_decisao.setStyleSheet(
                    "background: #fef3c7; border: 3px solid #d97706; border-radius: 12px; padding: 14px; font-size: 22px; font-weight: 800; color: #92400e;"
                )
                self.lbl_esteira_decisao.setText(f"🍌 {status}")
            else:
                cmd = f"G:{conf}"
                status = f"GARRAFA ({conf}%) — {caminho.split('/')[-1]} ({dt_ms:.0f} ms)"
                cor = (235, 99, 37)
                self.lbl_esteira_decisao.setStyleSheet(
                    "background: #dbeafe; border: 3px solid #2563eb; border-radius: 12px; padding: 14px; font-size: 22px; font-weight: 800; color: #1e3a8a;"
                )
                self.lbl_esteira_decisao.setText(f"🍾 {status}")

        if self.esp_ponte is not None and self.esp_ponte.conectado:
            if cmd != "WAIT":
                self._enviar_cmd_esp("WAIT", forcar=True)
                QTimer.singleShot(90, lambda c=cmd: self._enviar_cmd_esp(c, forcar=True))
            else:
                self._enviar_cmd_esp("WAIT", forcar=True)
        else:
            self._enviar_cmd_esp(cmd, forcar=True)

        esp_ok = self.esp_ponte is not None and self.esp_ponte.conectado
        painel, _ = desenhar_painel_esteira(img, res, cmd, status, cor, 1000.0 / max(dt_ms, 1.0), esp_ok)
        self.lbl_esteira_video.setPixmap(cv2_to_qpixmap(painel, 860, 560))

    def _enviar_cmd_esp(self, cmd: str, forcar: bool = False):
        if self.esp_ponte is not None and self.esp_ponte.conectado:
            self.esp_ponte.enviar(cmd, forcar=forcar)
            if forcar:
                self._log_esp(f"ESP32 <- {cmd}")
        elif forcar:
            self._log_esp(f"[SIMULADOR] <- {cmd}")

    def _carregar_preset_esteira(self, idx: int):
        if idx < 0 or idx >= len(self._esteira_preset_keys):
            return
        chave = self._esteira_preset_keys[idx]
        pkl = MODELOS_DEMO_DIR / f"{chave}.pkl"
        if pkl.exists():
            try:
                mod, exts, cfg = carregar_modelo_demo(pkl)
                self.esteira_modelo = mod
                self.esteira_extratores = exts
                self.esteira_cfg = cfg
                with open(pkl, "rb") as f:
                    meta = pickle.load(f)
                acc = meta.get("acc_mean", 0.0)
                f1 = meta.get("f1_mean", 0.0)
                n_am = meta.get("n_amostras", 0)
                self.lbl_esteira_mod_status.setText(f"✅ Pronto ({n_am} imgs) | Acc={acc:.2f}% | F1={f1:.2f}%")
                return
            except Exception as exc:
                self.lbl_esteira_mod_status.setText(f"⚠️ Erro ao ler {pkl.name}: {exc}")
                return
        self.esteira_modelo = None
        self.lbl_esteira_mod_status.setText("⚠️ Ainda não treinado. Clique em '🧠 Treinar Todos os Presets'.")

    def _treinar_4_presets(self):
        self.btn_treinar_4.setEnabled(False)
        self.btn_treinar_4.setText("⏳ Treinando presets...")
        self._worker_presets = TreinoPresetsWorker()
        self._worker_presets.progresso.connect(lambda m: self.lbl_esteira_mod_status.setText(m))
        self._worker_presets.concluido.connect(self._ao_concluir_4_presets)
        self._worker_presets.erro.connect(self._ao_erro_4_presets)
        self._worker_presets.start()

    def _ao_concluir_4_presets(self, resumo: dict):
        self.btn_treinar_4.setEnabled(True)
        self.btn_treinar_4.setText("🧠 Treinar Todos os Presets")
        self._carregar_preset_esteira(self.cmb_esteira_preset.currentIndex())
        linhas = [f"• {v['titulo']}: Acc={v['acc_mean']:.2f}% | F1={v['f1_mean']:.2f}%" for v in resumo.values()]
        QMessageBox.information(self, "Presets Treinados", "Modelos salvos em dataset/modelos_demo/:\n\n" + "\n".join(linhas))

    def _ao_erro_4_presets(self, msg: str):
        self.btn_treinar_4.setEnabled(True)
        self.btn_treinar_4.setText("🧠 Treinar Todos os Presets")
        QMessageBox.critical(self, "Erro no Treino", msg)

    def _alternar_esteira(self):
        if self.timer_esteira.isActive():
            self.timer_esteira.stop()
            if self.cap_esteira is not None:
                self.cap_esteira.release()
                self.cap_esteira = None
            self._enviar_cmd_esp("WAIT", forcar=True)
            self.btn_esteira_toggle.setText("▶ Iniciar Esteira Ao Vivo")
            self.btn_esteira_toggle.setProperty("variant", "success")
            self.btn_esteira_toggle.style().unpolish(self.btn_esteira_toggle)
            self.btn_esteira_toggle.style().polish(self.btn_esteira_toggle)
            return

        if self.esteira_modelo is None:
            QMessageBox.warning(self, "Modelo", "Treine os presets primeiro clicando em '🧠 Treinar Todos os Presets'.")
            return

        if self.timer_webcam.isActive():
            self._alternar_webcam()

        cam_idx = self.cmb_esteira_cam.currentData()
        cam_idx = 0 if cam_idx is None else int(cam_idx)
        self.cap_esteira = cv2.VideoCapture(cam_idx)
        if not self.cap_esteira.isOpened():
            self.cap_esteira.release()
            self.cap_esteira = None
            QMessageBox.warning(self, "Câmera", f"Não foi possível abrir a Câmera {cam_idx}.")
            return
        self.cap_esteira.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap_esteira.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._ctrl_esteira.reset()
        self._ultimo_t_esteira = time.perf_counter()
        self.btn_esteira_toggle.setText("⏹ Parar Esteira")
        self.btn_esteira_toggle.setProperty("variant", "danger")
        self.btn_esteira_toggle.style().unpolish(self.btn_esteira_toggle)
        self.btn_esteira_toggle.style().polish(self.btn_esteira_toggle)
        self.timer_esteira.start(50)

    def _tick_esteira(self):
        if self.cap_esteira is None or self.esteira_modelo is None:
            return
        ok, frame = self.cap_esteira.read()
        if not ok or frame is None:
            return

        mapa_roi = {0: "pdi", 1: "yolo", 2: "caixa_fixa", 3: "sem_roi"}
        modo_roi = mapa_roi.get(self.cmb_esteira_roi.currentIndex(), "pdi")
        res, cmd, status, cor = self._ctrl_esteira.atualizar(
            frame, self.esteira_modelo, self.esteira_extratores, self.esteira_cfg, modo_roi
        )

        agora = time.perf_counter()
        fps = 1.0 / max(agora - self._ultimo_t_esteira, 1e-4)
        self._ultimo_t_esteira = agora

        if cmd.startswith("B:"):
            self.lbl_esteira_decisao.setStyleSheet(
                "background: #fef3c7; border: 3px solid #d97706; border-radius: 12px; padding: 14px; font-size: 22px; font-weight: 800; color: #92400e;"
            )
            self.lbl_esteira_decisao.setText(f"🍌 {status}")
        elif cmd.startswith("G:"):
            self.lbl_esteira_decisao.setStyleSheet(
                "background: #dbeafe; border: 3px solid #2563eb; border-radius: 12px; padding: 14px; font-size: 22px; font-weight: 800; color: #1e3a8a;"
            )
            self.lbl_esteira_decisao.setText(f"🍾 {status}")
        else:
            self.lbl_esteira_decisao.setStyleSheet(
                "background: #f8fafc; border: 2px solid #cbd5e1; border-radius: 12px; padding: 14px; font-size: 20px; font-weight: 800; color: #334155;"
            )
            self.lbl_esteira_decisao.setText(status)

        self._enviar_cmd_esp(cmd, forcar=False)
        esp_ok = self.esp_ponte is not None and self.esp_ponte.conectado
        painel, _ = desenhar_painel_esteira(frame, res, cmd, status, cor, fps, esp_ok)
        self.lbl_esteira_video.setPixmap(cv2_to_qpixmap(painel, 860, 560))
