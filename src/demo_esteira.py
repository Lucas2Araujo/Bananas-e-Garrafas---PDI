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
import pickle
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from caracteristicas import extrair_vetor_caracteristicas
from segmentacao import executar_pipeline_unificado

try:
    import serial
except ImportError:
    serial = None

RAIZ = Path(__file__).resolve().parents[1]
MODELO_PADRAO = RAIZ / "dataset" / "modelo_pdi.pkl"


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
    mask_f = res["mask_feat"]
    cobertura_roi = float((mask_f > 0).sum()) / float(max(mask_f.size, 1))

    # Detecção de esteira vazia (muito poucos pixels ativos ou frame inteiro estourado)
    if cobertura_roi < 0.02 or cobertura_roi > 0.88:
        return res, None, cobertura_roi

    x = extrair_vetor_caracteristicas(res["roi_bgr_feat"], mask_f, extratores=extratores).reshape(1, -1)
    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(x)[0]
    else:
        pred = int(modelo.predict(x)[0])
        probs = np.array([1.0, 0.0]) if pred == 0 else np.array([0.0, 1.0])
    return res, probs, cobertura_roi


def desenhar_painel(
    frame_bgr: np.ndarray,
    res: dict,
    cmd_atual: str,
    texto_status: str,
    cor_banner: tuple[int, int, int],
    fps: float,
    esp_ok: bool,
) -> np.ndarray:
    vis = res["roi_vis"].copy()
    h, w = vis.shape[:2]

    # Miniatura da máscara no canto superior direito
    mask_bgr = cv2.cvtColor(res["mask_final"], cv2.COLOR_GRAY2BGR)
    mw = max(120, w // 4)
    mh = int(h * (mw / max(w, 1)))
    mini = cv2.resize(mask_bgr, (mw, mh), interpolation=cv2.INTER_NEAREST)
    vis[10 : 10 + mh, w - mw - 10 : w - 10] = mini
    cv2.rectangle(vis, (w - mw - 10, 10), (w - 10, 10 + mh), (255, 255, 255), 2)

    # Banner inferior de decisão
    barra_h = 74
    banner = np.full((barra_h, w, 3), cor_banner, dtype=np.uint8)
    cv2.putText(banner, texto_status, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    esp_txt = "ESP: CONECTADA" if esp_ok else "ESP: SIMULADOR"
    sub = f"CMD: {cmd_atual:<6} | ROI: {res['label_roi']} | {fps:4.1f} FPS | {esp_txt} | [R] ROI [W] Wait [Q] Sair"
    cv2.putText(banner, sub, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([vis, banner])


def main():
    parser = argparse.ArgumentParser(description="Esteira PDI Tempo Real (Plano B Leve + ESP32/ESP8266 Serial).")
    parser.add_argument("--modelo", type=Path, default=MODELO_PADRAO, help="Caminho do .pkl treinado.")
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam (padrão 0).")
    parser.add_argument("--porta", type=str, default=None, help="Porta Serial da ESP (ex.: /dev/ttyUSB0 ou COM3).")
    parser.add_argument("--baud", type=int, default=115200, help="Baudrate Serial (padrão 115200).")
    parser.add_argument(
        "--roi",
        choices=["pdi", "caixa_fixa", "sem_roi", "yolo"],
        default="pdi",
        help="Modo de ROI ('pdi' e 'caixa_fixa' não usam PyTorch — recomendados no Atom 2GB).",
    )
    parser.add_argument("--janela-media", type=int, default=5, help="Frames para média móvel da confiança (padrão 5).")
    parser.add_argument("--conf-min", type=float, default=0.60, help="Confiança mínima para acionar LED da classe.")
    parser.add_argument("--teste-imagem", type=Path, default=None, help="Testa 1 imagem offline sem abrir webcam.")
    args = parser.parse_args()

    modelo, extratores, cfg_base = carregar_modelo(args.modelo)
    print(f"✅ Modelo carregado: {args.modelo.name} | Extratores={extratores} | ROI={args.roi}")

    esp = PonteSerialESP(args.porta, baud=args.baud)

    if args.teste_imagem is not None:
        img = cv2.imread(str(args.teste_imagem))
        if img is None:
            raise FileNotFoundError(f"Não foi possível ler {args.teste_imagem}")
        t0 = time.perf_counter()
        res, probs, cob = processar_frame(img, modelo, extratores, cfg_base, args.roi)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if probs is None:
            cmd = "WAIT"
            print(f"Resultado: ESTEIRA VAZIA (cobertura={cob:.2%}) | {dt_ms:.1f} ms")
        else:
            pred = int(np.argmax(probs))
            conf = int(round(float(probs[pred]) * 100.0))
            cmd = f"B:{conf}" if pred == 1 else f"G:{conf}"
            nome = "BANANA (Orgânico)" if pred == 1 else "GARRAFA (Reciclável)"
            print(f"Resultado: {nome} — {conf}% | CMD='{cmd}' | {dt_ms:.1f} ms | ROI={res['label_roi']}")
        esp.enviar(cmd, forcar=True)
        esp.fechar()
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        esp.fechar()
        raise RuntimeError(f"Não foi possível abrir a webcam no índice {args.camera}.")
    # Resolução leve para manter alto FPS mesmo em Intel Atom
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    historico_probs: deque[np.ndarray] = deque(maxlen=max(1, args.janela_media))
    modos_ciclo = ["pdi", "caixa_fixa", "sem_roi"]
    modo_atual = args.roi
    t_prev = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            res, probs, _ = processar_frame(frame, modelo, extratores, cfg_base, modo_atual)
            agora = time.perf_counter()
            fps = 1.0 / max(agora - t_prev, 1e-4)
            t_prev = agora

            if probs is None:
                historico_probs.clear()
                cmd = "WAIT"
                status = "ESTEIRA PRONTA — AGUARDANDO ITEM..."
                cor = (60, 70, 85)
            else:
                historico_probs.append(probs)
                p_media = np.mean(historico_probs, axis=0)
                pred = int(np.argmax(p_media))
                conf_val = float(p_media[pred])
                conf_pct = int(round(conf_val * 100.0))

                if conf_val < args.conf_min:
                    cmd = "WAIT"
                    status = f"ANALISANDO... (conf={conf_pct}%)"
                    cor = (90, 90, 90)
                elif pred == 1:
                    cmd = f"B:{conf_pct}"
                    status = f"BANANA (ORGANICO) — {conf_pct}%  |  PROXIMA ->"
                    cor = (20, 130, 210)  # BGR âmbar/dourado
                else:
                    cmd = f"G:{conf_pct}"
                    status = f"GARRAFA (RECICLAVEL) — {conf_pct}%  |  PROXIMA ->"
                    cor = (185, 95, 25)  # BGR azul

            esp.enviar(cmd)
            painel = desenhar_painel(frame, res, cmd, status, cor, fps, esp.conectado)
            cv2.imshow("Esteira PDI — Tempo Real (Plano B Leve)", painel)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            elif tecla == ord("r"):
                idx = (modos_ciclo.index(modo_atual) + 1) % len(modos_ciclo) if modo_atual in modos_ciclo else 0
                modo_atual = modos_ciclo[idx]
                historico_probs.clear()
            elif tecla == ord("w"):
                historico_probs.clear()
                esp.enviar("WAIT", forcar=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        esp.fechar()


if __name__ == "__main__":
    main()
