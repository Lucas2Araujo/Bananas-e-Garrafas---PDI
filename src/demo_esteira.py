"""
Demonstração em tempo real (Esteira de Produção + ESP32/ESP8266 via Serial USB) e Plano B Ultra-Leve.

Roda com ~120 MB de RAM (OpenCV + NumPy + scikit-learn + pyserial), sem PySide6 e sem PyTorch
(quando usado com --roi pdi ou --roi caixa_fixa), ideal também para Intel Atom 2 GB RAM.

Protocolo Serial (115200 baud, terminado em '\n'):
  - 'B:96\n'  -> Banana (Orgânico) com 96% de confiança
  - 'G:94\n'  -> Garrafa (Reciclável) com 94% de confiança
  - 'WAIT\n'  -> Esteira vazia / aguardando próximo item

Atalhos na janela:
  - [Q] ou [ESC]: sair
  - [R]: alternar ROI (pdi -> caixa_fixa -> sem_roi)
  - [W]: forçar envio 'WAIT' (limpar display/LEDs)
"""

import argparse
import os
import pickle
import time
import unicodedata
from collections import deque
from pathlib import Path

# Corrige erro "Could not find the Qt platform plugin 'wayland'" do OpenCV no Linux Wayland
if os.name == "posix" and os.environ.get("XDG_SESSION_TYPE") == "wayland" and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

from caracteristicas import extrair_vetor_caracteristicas
from segmentacao import executar_pipeline_unificado

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

RAIZ = Path(__file__).resolve().parents[1]
MODELO_PADRAO = RAIZ / "dataset" / "modelo_pdi.pkl"
MODELOS_DEMO_DIR = RAIZ / "dataset" / "modelos_demo"

PRESETS_DEMO: dict[str, dict] = {
    "v_forma_glcm_gabor_svm": {
        "titulo": "🏆 Novo Campeão — Canal V + Forma_Inv + GLCM + Gabor (SVM)",
        "tipo_modelo": "svm",
        "extratores": ("forma_inv", "haralick", "gabor"),
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "V",
            "gamma": 1.5,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "antes_seg",
        },
    },
    "forma_glcm_svm": {
        "titulo": "🥈 Campeão Clássico — Canal V + Forma_Inv + GLCM (SVM)",
        "tipo_modelo": "svm",
        "extratores": ("forma_inv", "haralick"),
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "V",
            "gamma": 1.5,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "antes_seg",
        },
    },
    "forma_glcm_rf": {
        "titulo": "🥈 Campeão 2 — Forma_Inv + GLCM (Random Forest)",
        "tipo_modelo": "rf",
        "extratores": ("forma_inv", "haralick"),
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "antes_seg",
        },
    },
    "forma_lbp_svm": {
        "titulo": "🔬 Escolha Inicial — Forma_Inv + LBP (SVM)",
        "tipo_modelo": "svm",
        "extratores": ("forma_inv", "lbp_roi"),
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "antes_seg",
        },
    },
    "forma_lbp_rf": {
        "titulo": "🔬 Escolha Inicial — Forma_Inv + LBP (Random Forest)",
        "tipo_modelo": "rf",
        "extratores": ("forma_inv", "lbp_roi"),
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "antes_seg",
        },
    },
}


def _texto_ascii_cv2(texto: str) -> str:
    """Converte texto UTF-8 para ASCII limpo para evitar '???' no cv2.putText."""
    t = texto.replace("—", "-").replace("–", "-").replace("➜", "->").replace("→", "->")
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii").strip()


def detectar_cameras_ativas(max_idx: int = 8) -> list[tuple[int, str]]:
    """
    Detecta automaticamente índices de câmeras ativas que realmente entregam frames.
    No Linux, varre todos os dispositivos reais em /sys/class/video4linux/video* (incluindo
    câmeras virtuais em índices altos como /dev/video10 OBS e /dev/video11 Telescope).
    """
    ativas: list[tuple[int, str]] = []
    sys_v4l = Path("/sys/class/video4linux")

    if sys_v4l.exists():
        candidatos = []
        for p in sys_v4l.iterdir():
            if p.name.startswith("video") and p.name[5:].isdigit():
                candidatos.append(int(p.name[5:]))
        indices = sorted(candidatos)
    else:
        indices = list(range(max_idx))

    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None or frame.size == 0:
            continue
        nome = f"Camera {idx}"
        nome_sys = sys_v4l / f"video{idx}" / "name"
        if nome_sys.exists():
            try:
                raw = nome_sys.read_text(encoding="utf-8", errors="ignore").strip()
                if raw:
                    nome = f"Camera {idx} - {raw[:28]}"
            except Exception:
                pass
        ativas.append((idx, nome))
    return ativas


def listar_portas_seriais() -> list[str]:
    """Lista portas seriais priorizando ESP32/ESP8266 USB (ttyUSB*, ttyACM*, COM*)."""
    if list_ports is None:
        return []
    usb, outras = [], []
    for p in list_ports.comports():
        dev = p.device
        desc = (p.description or "").lower()
        if any(k in dev.lower() for k in ("ttyusb", "ttyacm", "com", "cu.usb", "cu.slab", "wch")) or any(
            k in desc for k in ("cp210", "ch340", "ftdi", "usb", "uart", "esp")
        ):
            usb.append(dev)
        elif not dev.startswith("/dev/ttyS"):
            outras.append(dev)
    return sorted(usb) + sorted(outras)


def treinar_presets_demo(progresso_cb=None) -> dict[str, dict]:
    """Treina e salva os 4 modelos de demonstração em dataset/modelos_demo/*.pkl."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from validacao_metricas import _criar_classificador, avaliar_modelo_cv, extrair_dataset_pipeline

    MODELOS_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    roi_cache: dict = {}
    resumo: dict[str, dict] = {}
    total = len(PRESETS_DEMO)

    for idx, (chave, spec) in enumerate(PRESETS_DEMO.items(), 1):
        if progresso_cb:
            progresso_cb(f"[{idx}/{total}] Treinando {spec['titulo']}...")
        dados = extrair_dataset_pipeline(spec["cfg"], extratores=spec["extratores"], roi_cache=roi_cache)
        if "erro" in dados:
            raise RuntimeError(dados["erro"])
        X_pipe, y_arr = dados["X_pipe"], dados["y"]
        cv_res = avaliar_modelo_cv(
            dados["X_gt"], X_pipe, y_arr, spec["extratores"],
            modo_experimento="pipeline_para_pipeline", tipo_modelo=spec["tipo_modelo"],
        )
        if spec["tipo_modelo"] == "svm":
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=3)),
            ])
        else:
            clf = _criar_classificador("rf")
        clf.fit(X_pipe, y_arr)

        pacote = {
            "chave": chave,
            "titulo": spec["titulo"],
            "modelo": clf,
            "tipo_modelo": spec["tipo_modelo"],
            "extratores": spec["extratores"],
            "cfg": spec["cfg"],
            "acc_mean": round(cv_res["acc_mean"] * 100.0, 2),
            "f1_mean": round(cv_res["f1_mean"] * 100.0, 2),
            "n_amostras": int(len(y_arr)),
        }
        caminho = MODELOS_DEMO_DIR / f"{chave}.pkl"
        with open(caminho, "wb") as f:
            pickle.dump(pacote, f)
        if chave == "forma_glcm_svm":
            with open(MODELO_PADRAO, "wb") as f:
                pickle.dump(pacote, f)
        resumo[chave] = {k: v for k, v in pacote.items() if k != "modelo"}
    return resumo


class PonteSerialESP:
    """Gerencia envio de comandos para ESP32/ESP8266 via USB Serial com rate-limit e fallback simulador."""

    def __init__(self, porta: str | None, baud: int = 115200, intervalo_min_s: float = 0.25):
        self.porta = porta
        self.baud = baud
        self.intervalo_min_s = intervalo_min_s
        self._ser = None
        self._ultimo_cmd = ""
        self._ultimo_envio = 0.0

        if porta and serial is not None:
            try:
                self._ser = serial.Serial(porta, baud, timeout=0.05)
                time.sleep(1.5)  # Aguarda reset automático da ESP ao abrir Serial
                print(f"✅ ESP conectada em {porta} ({baud} baud).")
            except Exception as exc:
                print(f"⚠️ Não foi possível abrir {porta} ({exc}). Rodando em modo SIMULADOR.")
                self._ser = None
        elif porta and serial is None:
            print("⚠️ pyserial não instalado (pip install pyserial). Rodando em modo SIMULADOR.")
        else:
            print("ℹ️ Sem porta Serial informada (--porta). Rodando em modo SIMULADOR no console.")

    @property
    def conectado(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def enviar(self, cmd: str, forcar: bool = False):
        agora = time.perf_counter()
        if not forcar and cmd == self._ultimo_cmd and (agora - self._ultimo_envio) < 1.5:
            return
        if not forcar and (agora - self._ultimo_envio) < self.intervalo_min_s:
            return

        self._ultimo_cmd = cmd
        self._ultimo_envio = agora
        linha = f"{cmd.strip()}\n"
        if self.conectado:
            try:
                self._ser.write(linha.encode("ascii"))
            except Exception as exc:
                print(f"⚠️ Erro ao enviar '{cmd}' pela Serial: {exc}")
        else:
            print(f"[ESP SIMULADOR] -> {cmd}")

    def fechar(self):
        if self.conectado:
            try:
                self._ser.write(b"WAIT\n")
                self._ser.close()
            except Exception:
                pass


def carregar_modelo(caminho: Path) -> tuple[object, tuple[str, ...], dict]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {caminho}. Rode 'python3 src/ablativo_extratores.py' ou treine pelo Estúdio PDI."
        )
    with open(caminho, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "modelo" in obj:
        return obj["modelo"], tuple(obj.get("extratores", ("forma_inv", "haralick"))), obj.get("cfg", {})
    return obj, ("forma_inv", "lbp_roi"), {}


def _roi_caixa_fixa(frame_bgr: np.ndarray, margem_frac: float = 0.15) -> tuple[int, int, int, int]:
    h, w = frame_bgr.shape[:2]
    x = int(w * margem_frac)
    y = int(h * margem_frac)
    rw = max(4, w - 2 * x)
    rh = max(4, h - 2 * y)
    return (x, y, rw, rh)


def validar_objeto_esteira(
    res: dict,
    modo_roi: str,
    std_min: float = 18.0,
    area_min_rel: float = 0.03,
    area_max_rel: float = 0.80,
    borda_frac_min: float = 0.15,
    max_bordas_tocadas: int = 2,
) -> tuple[bool, str]:
    """
    Gate pré-classificação para diferenciar objeto real de esteira vazia / ruído de fundo.
    Retorna (eh_valido, motivo_rejeicao).
    """
    # 1) No modo YOLO, se caiu no fallback (sem detecção real bottle/banana), mantém WAIT
    if modo_roi == "yolo" and not str(res.get("label_roi", "")).startswith("YOLO:"):
        return False, "SEM DETECCAO YOLO"

    mask_f = res["mask_feat"]
    roi_f = res["roi_bgr_feat"]
    if mask_f is None or mask_f.size == 0 or roi_f is None or roi_f.size == 0:
        return False, "ESTEIRA VAZIA"

    # 2) Contraste mínimo da ROI em tons de cinza (rejeita bancada lisa/uniforme)
    gray_roi = cv2.cvtColor(roi_f, cv2.COLOR_BGR2GRAY) if roi_f.ndim == 3 else roi_f
    if float(gray_roi.std()) < std_min:
        return False, "SEM CONTRASTE"

    # 3) Área relativa do maior contorno conectado
    mask_u8 = np.where(mask_f > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return False, "ESTEIRA VAZIA"
    maior = max(contornos, key=cv2.contourArea)
    area_rel = float(cv2.contourArea(maior)) / float(max(mask_u8.size, 1))
    if area_rel < area_min_rel:
        return False, "OBJETO PEQUENO"
    if area_rel > area_max_rel:
        return False, "FUNDO/AREA EXCESSIVA"

    # 4) Rejeição de máscaras coladas nas bordas da câmera (típico de fundo/mesa segmentada)
    if modo_roi != "yolo":
        mask_cam = res.get("mask_final", mask_u8)
        bordas = [
            float((mask_cam[0, :] > 0).mean()),
            float((mask_cam[-1, :] > 0).mean()),
            float((mask_cam[:, 0] > 0).mean()),
            float((mask_cam[:, -1] > 0).mean()),
        ]
        tocadas = sum(1 for frac in bordas if frac >= borda_frac_min)
        if tocadas > max_bordas_tocadas:
            return False, "FUNDO/BORDAS"

    return True, "OK"


class ControladorEstabilidadeEsteira:
    """
    Controlador temporal compartilhado entre demo_esteira.py (Plano B) e estudio_pdi.py (Aba 3):
      - Gate de movimento entre frames consecutivos (evita falsos positivos ao mexer câmera/mão)
      - Gate espacial (validar_objeto_esteira)
      - Votação temporal (mínimo 4 de 5 frames na mesma classe) + confiança >= 70% + margem >= 25%
    """

    def __init__(
        self,
        janela: int = 5,
        votos_min: int = 4,
        conf_min: float = 0.70,
        margem_min: float = 0.25,
        limiar_movimento: float = 10.0,
    ):
        self.janela = max(1, int(janela))
        self.votos_min = min(self.janela, max(1, int(votos_min)))
        self.conf_min = float(conf_min)
        self.margem_min = float(margem_min)
        self.limiar_movimento = float(limiar_movimento)
        self.historico: deque[np.ndarray] = deque(maxlen=self.janela)
        self._frame_gray_ant: np.ndarray | None = None

    def reset(self):
        self.historico.clear()
        self._frame_gray_ant = None

    def _detectar_movimento(self, frame_bgr: np.ndarray) -> bool:
        peq = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._frame_gray_ant is None:
            self._frame_gray_ant = gray
            return False
        diff = float(np.mean(np.abs(gray - self._frame_gray_ant)))
        self._frame_gray_ant = gray
        return diff > self.limiar_movimento

    def atualizar(
        self,
        frame_bgr: np.ndarray,
        modelo,
        extratores: tuple[str, ...],
        cfg_base: dict,
        modo_roi: str,
    ) -> tuple[dict, str, str, tuple[int, int, int]]:
        em_movimento = self._detectar_movimento(frame_bgr)
        res, probs, motivo = processar_frame(frame_bgr, modelo, extratores, cfg_base, modo_roi)

        if em_movimento:
            self.historico.clear()
            return res, "WAIT", "AGUARDANDO - MOVIMENTO DETECTADO", (60, 70, 85)

        if probs is None:
            self.historico.clear()
            return res, "WAIT", f"ESTEIRA PRONTA - {motivo}", (60, 70, 85)

        self.historico.append(probs)
        if len(self.historico) < self.votos_min:
            return res, "WAIT", f"ESTABILIZANDO ({len(self.historico)}/{self.votos_min})...", (90, 90, 90)

        p_med = np.mean(self.historico, axis=0)
        pred = int(np.argmax(p_med))
        conf_val = float(p_med[pred])
        conf_pct = int(round(conf_val * 100.0))
        margem = float(abs(p_med[1] - p_med[0]))
        votos = sum(1 for p in self.historico if int(np.argmax(p)) == pred)

        if votos < self.votos_min or conf_val < self.conf_min or margem < self.margem_min:
            return res, "WAIT", f"BAIXA CONFIANCA ({conf_pct}% | margem {int(margem*100)}%)", (90, 90, 90)

        if pred == 1:
            return res, f"B:{conf_pct}", f"BANANA (ORGANICO) - {conf_pct}%  |  PROXIMA ->", (20, 130, 210)
        return res, f"G:{conf_pct}", f"GARRAFA (RECICLAVEL) - {conf_pct}%  |  PROXIMA ->", (185, 95, 25)


def processar_frame(
    frame_bgr: np.ndarray,
    modelo,
    extratores: tuple[str, ...],
    cfg_base: dict,
    modo_roi: str,
):
    cfg = {
        "modo_roi": "PDI Clássico",
        "padding_roi": 10,
        "canal": "V",
        "gamma": 1.5,
        "filtro": "Gaussiano",
        "filtro_ksize": 5,
        "ordem_preproc": "filtro_gamma",
        "metodo_seg": "Otsu",
        "orientacao": "Auto (Bordas)",
        "morfologia": "Fechamento",
        "morf_ksize": 5,
        "region_filling": True,
        "resize_max_lado": 256,
        "resize_pos": "antes_seg",
    }
    cfg.update({k: v for k, v in cfg_base.items() if k in cfg})

    if modo_roi == "yolo":
        cfg["modo_roi"] = "YOLO + Fallback PDI"
    elif modo_roi == "sem_roi":
        cfg["modo_roi"] = "Sem ROI"
    elif modo_roi == "caixa_fixa":
        cfg["modo_roi"] = "PDI Clássico"
        cfg["rect_roi_forcado"] = _roi_caixa_fixa(frame_bgr)
        cfg["label_roi_forcado"] = "Caixa Fixa (Esteira)"
    else:  # "pdi"
        cfg["modo_roi"] = "PDI Clássico"

    res = executar_pipeline_unificado(frame_bgr, **cfg)
    valido, motivo = validar_objeto_esteira(res, modo_roi)
    if not valido:
        return res, None, motivo

    x = extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=extratores).reshape(1, -1)
    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(x)[0]
    else:
        pred = int(modelo.predict(x)[0])
        probs = np.array([1.0, 0.0]) if pred == 0 else np.array([0.0, 1.0])
    return res, probs, "OK"


def desenhar_painel(
    frame_bgr: np.ndarray,
    res: dict,
    cmd_atual: str,
    texto_status: str,
    cor_banner: tuple[int, int, int],
    fps: float,
    esp_ok: bool,
    botoes_topo: list[tuple[str, str, tuple[int, int, int]]] | None = None,
) -> tuple[np.ndarray, list[tuple[str, int, int, int, int]]]:
    vis = res["roi_vis"].copy()
    h, w = vis.shape[:2]

    # Barra superior clicável (Trocar Câmera, ROI, Modelo, ESP32, Sair)
    topo_h = 44
    topo = np.full((topo_h, w, 3), (30, 41, 59), dtype=np.uint8)
    hitboxes: list[tuple[str, int, int, int, int]] = []
    if botoes_topo:
        n = len(botoes_topo)
        gap = 6
        bw = max(60, (w - gap * (n + 1)) // n)
        for i, (acao, rotulo, cor_b) in enumerate(botoes_topo):
            x1 = gap + i * (bw + gap)
            x2 = min(w - gap, x1 + bw)
            y1, y2 = 6, topo_h - 6
            cv2.rectangle(topo, (x1, y1), (x2, y2), cor_b, -1)
            cv2.rectangle(topo, (x1, y1), (x2, y2), (220, 225, 235), 1)
            cv2.putText(
                topo, _texto_ascii_cv2(rotulo)[:22], (x1 + 6, y1 + 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
            )
            hitboxes.append((acao, x1, y1, x2, y2))

    # Miniatura da máscara no canto superior direito do vídeo
    mask_bgr = cv2.cvtColor(res["mask_final"], cv2.COLOR_GRAY2BGR)
    mw = max(120, w // 4)
    mh = int(h * (mw / max(w, 1)))
    mini = cv2.resize(mask_bgr, (mw, mh), interpolation=cv2.INTER_NEAREST)
    vis[10 : 10 + mh, w - mw - 10 : w - 10] = mini
    cv2.rectangle(vis, (w - mw - 10, 10), (w - 10, 10 + mh), (255, 255, 255), 2)

    # Banner inferior de decisão (ASCII limpo para cv2.putText não gerar '???')
    barra_h = 74
    banner = np.full((barra_h, w, 3), cor_banner, dtype=np.uint8)
    cv2.putText(banner, _texto_ascii_cv2(texto_status), (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2, cv2.LINE_AA)
    esp_txt = "ESP: CONECTADA" if esp_ok else "ESP: SIMULADOR"
    sub = _texto_ascii_cv2(
        f"CMD: {cmd_atual:<6} | ROI: {res['label_roi']} | {fps:4.1f} FPS | {esp_txt}"
    )
    cv2.putText(banner, sub, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([topo, vis, banner]), hitboxes


def main():
    parser = argparse.ArgumentParser(description="Esteira PDI Tempo Real (Plano B Leve + ESP32/ESP8266 Serial).")
    parser.add_argument("--modelo", type=Path, default=MODELO_PADRAO, help="Caminho do .pkl treinado.")
    parser.add_argument("--preset", choices=list(PRESETS_DEMO.keys()), default=None, help="Usa um dos 4 presets pré-treinados em dataset/modelos_demo/.")
    parser.add_argument("--treinar-presets", action="store_true", help="Treina e salva os 4 presets em dataset/modelos_demo/ e sai.")
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam (padrão 0).")
    parser.add_argument("--porta", type=str, default="auto", help="Porta Serial da ESP ('auto', '/dev/ttyUSB0', 'COM3' ou 'none').")
    parser.add_argument("--baud", type=int, default=115200, help="Baudrate Serial (padrão 115200).")
    parser.add_argument(
        "--roi",
        choices=["pdi", "caixa_fixa", "sem_roi", "yolo"],
        default="pdi",
        help="Modo de ROI ('pdi' e 'caixa_fixa' não usam PyTorch — recomendados no Atom 2GB).",
    )
    parser.add_argument("--janela-media", type=int, default=5, help="Frames para média móvel da confiança (padrão 5).")
    parser.add_argument("--conf-min", type=float, default=0.70, help="Confiança mínima para acionar LED da classe (padrão 0.70).")
    parser.add_argument("--teste-imagem", type=Path, default=None, help="Testa 1 imagem offline sem abrir webcam.")
    args = parser.parse_args()

    if args.treinar_presets:
        res = treinar_presets_demo(progresso_cb=print)
        for k, v in res.items():
            print(f"  ✅ {k:<16} | Acc={v['acc_mean']:.2f}% | F1={v['f1_mean']:.2f}% ({v['n_amostras']} imgs)")
        return

    caminho_modelo = (MODELOS_DEMO_DIR / f"{args.preset}.pkl") if args.preset else args.modelo
    modelo, extratores, cfg_base = carregar_modelo(caminho_modelo)
    print(f"✅ Modelo carregado: {caminho_modelo.name} | Extratores={extratores} | ROI={args.roi}")

    porta_alvo = args.porta
    if porta_alvo == "auto":
        portas = listar_portas_seriais()
        porta_alvo = portas[0] if portas else None
    elif porta_alvo and porta_alvo.lower() == "none":
        porta_alvo = None

    esp = PonteSerialESP(porta_alvo, baud=args.baud)

    if args.teste_imagem is not None:
        img = cv2.imread(str(args.teste_imagem))
        if img is None:
            raise FileNotFoundError(f"Não foi possível ler {args.teste_imagem}")
        t0 = time.perf_counter()
        res, probs, motivo = processar_frame(img, modelo, extratores, cfg_base, args.roi)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if probs is None:
            cmd = "WAIT"
            print(f"Resultado: WAIT ({motivo}) | {dt_ms:.1f} ms | ROI={res['label_roi']}")
        else:
            pred = int(np.argmax(probs))
            conf = int(round(float(probs[pred]) * 100.0))
            cmd = f"B:{conf}" if pred == 1 else f"G:{conf}"
            nome = "BANANA (Orgânico)" if pred == 1 else "GARRAFA (Reciclável)"
            print(f"Resultado: {nome} — {conf}% | CMD='{cmd}' | {dt_ms:.1f} ms | ROI={res['label_roi']}")
        esp.enviar(cmd, forcar=True)
        esp.fechar()
        return

    cams_ativas = detectar_cameras_ativas()
    cam_indices = [i for i, _ in cams_ativas] if cams_ativas else [args.camera]
    cam_nomes = {i: n for i, n in cams_ativas}
    cam_idx_atual = args.camera if args.camera in cam_indices else cam_indices[0]
    if cams_ativas:
        print("📷 Câmeras ativas:", ", ".join(f"[{i}] {n}" for i, n in cams_ativas))

    cap = cv2.VideoCapture(cam_idx_atual)
    if not cap.isOpened():
        esp.fechar()
        raise RuntimeError(f"Não foi possível abrir a webcam no índice {cam_idx_atual}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    controlador = ControladorEstabilidadeEsteira(
        janela=args.janela_media,
        votos_min=max(1, args.janela_media - 1),
        conf_min=args.conf_min,
        margem_min=0.25,
    )
    modos_ciclo = ["pdi", "caixa_fixa", "sem_roi", "yolo"]
    modo_atual = args.roi
    presets_disp = [k for k in PRESETS_DEMO if (MODELOS_DEMO_DIR / f"{k}.pkl").exists()]
    preset_atual = args.preset or (presets_disp[0] if presets_disp else "modelo_pdi")
    t_prev = time.perf_counter()

    janela = "Esteira PDI - Tempo Real (Plano B Leve)"
    cv2.namedWindow(janela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(janela, 860, 660)

    estado_ui = {"acao_pendente": None, "hitboxes": []}

    def _ao_clicar(event, mx, my, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for acao, x1, y1, x2, y2 in estado_ui["hitboxes"]:
            if x1 <= mx <= x2 and y1 <= my <= y2:
                estado_ui["acao_pendente"] = acao
                return

    cv2.setMouseCallback(janela, _ao_clicar)

    try:
        while True:
            # Permite fechar clicando no [X] da janela sem travar
            if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            res, cmd, status, cor = controlador.atualizar(frame, modelo, extratores, cfg_base, modo_atual)
            agora = time.perf_counter()
            fps = 1.0 / max(agora - t_prev, 1e-4)
            t_prev = agora

            esp.enviar(cmd)
            cam_lbl = f"[C] Cam:{cam_idx_atual}"
            esp_lbl = f"[P] ESP:{esp.porta.split('/')[-1]}" if esp.conectado and esp.porta else "[P] ESP:Conectar"
            botoes = [
                ("cam", cam_lbl, (37, 99, 235)),
                ("roi", f"[R] ROI:{modo_atual}", (13, 148, 136)),
                ("modelo", f"[M] {preset_atual}", (124, 58, 237)),
                ("esp", esp_lbl, (22, 163, 74) if esp.conectado else (100, 116, 139)),
                ("sair", "[Q] SAIR", (220, 38, 38)),
            ]
            painel, hitboxes = desenhar_painel(frame, res, cmd, status, cor, fps, esp.conectado, botoes_topo=botoes)
            estado_ui["hitboxes"] = hitboxes
            cv2.imshow(janela, painel)

            tecla = cv2.waitKey(15) & 0xFF
            acao = estado_ui["acao_pendente"]
            estado_ui["acao_pendente"] = None

            if tecla in (ord("q"), 27) or acao == "sair":
                break
            elif tecla == ord("c") or acao == "cam":
                cap.release()
                novas = detectar_cameras_ativas()
                if novas:
                    cam_indices = [i for i, _ in novas]
                    cam_nomes = {i: n for i, n in novas}
                pos = (cam_indices.index(cam_idx_atual) + 1) % len(cam_indices) if cam_idx_atual in cam_indices else 0
                cam_idx_atual = cam_indices[pos]
                cap = cv2.VideoCapture(cam_idx_atual)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                controlador.reset()
                print(f"📷 Câmera ativa: [{cam_idx_atual}] {cam_nomes.get(cam_idx_atual, '')}")
            elif tecla == ord("r") or acao == "roi":
                idx = (modos_ciclo.index(modo_atual) + 1) % len(modos_ciclo) if modo_atual in modos_ciclo else 0
                modo_atual = modos_ciclo[idx]
                controlador.reset()
            elif (tecla == ord("m") or acao == "modelo") and presets_disp:
                pos = (presets_disp.index(preset_atual) + 1) % len(presets_disp) if preset_atual in presets_disp else 0
                preset_atual = presets_disp[pos]
                modelo, extratores, cfg_base = carregar_modelo(MODELOS_DEMO_DIR / f"{preset_atual}.pkl")
                controlador.reset()
                print(f"🧠 Preset trocado para: {preset_atual} ({extratores})")
            elif tecla == ord("p") or acao == "esp":
                esp.fechar()
                portas = listar_portas_seriais()
                esp = PonteSerialESP(portas[0] if portas else None, baud=args.baud)
            elif tecla == ord("w"):
                controlador.reset()
                esp.enviar("WAIT", forcar=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        esp.fechar()


if __name__ == "__main__":
    main()
