"""CLI do Plano B Ultra-Leve (OpenCV + scikit-learn + pyserial, sem PySide6)."""

import argparse
import gc
import os
import resource
import time
from pathlib import Path

if os.name == "posix" and os.environ.get("XDG_SESSION_TYPE") == "wayland" and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

from src.esteira.camera import detectar_cameras_ativas
from src.esteira.estabilidade import ControladorEstabilidadeEsteira, processar_frame
from src.esteira.hud_opencv import desenhar_painel
from src.esteira.presets import MODELO_PADRAO, MODELOS_DEMO_DIR, PRESETS_DEMO, carregar_modelo, treinar_presets_demo
from src.esteira.serial_esp import PonteSerialESP, listar_portas_seriais


def main():
    parser = argparse.ArgumentParser(description="Esteira PDI Tempo Real (Plano B Leve + ESP32/ESP8266 Serial).")
    parser.add_argument("--modelo", type=Path, default=MODELO_PADRAO, help="Caminho do .pkl treinado.")
    parser.add_argument("--preset", choices=list(PRESETS_DEMO.keys()), default=None, help="Usa um dos presets pré-treinados em dataset/modelos_demo/.")
    parser.add_argument("--treinar-presets", action="store_true", help="Treina e salva os presets em dataset/modelos_demo/ e sai.")
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam (padrão 0).")
    parser.add_argument("--porta", type=str, default="auto", help="Porta Serial da ESP ('auto', '/dev/ttyUSB0', 'COM3' ou 'none').")
    parser.add_argument("--baud", type=int, default=115200, help="Baudrate Serial (padrão 115200).")
    parser.add_argument(
        "--roi",
        choices=["onnx", "pdi", "caixa_fixa", "sem_roi", "yolo"],
        default="onnx",
        help="Modo de ROI ('onnx' usa YOLO INT8 via ONNX Runtime sem PyTorch; 'pdi' e 'caixa_fixa' são OpenCV puro).",
    )
    parser.add_argument(
        "--modo-atom",
        action="store_true",
        help="Ativa modo Intel Atom (2 GB RAM): gc.collect() a cada frame, buffer=1 na câmera e resolução 320x240.",
    )
    parser.add_argument("--janela-media", type=int, default=5, help="Frames para média móvel da confiança (padrão 5).")
    parser.add_argument("--conf-min", type=float, default=0.70, help="Confiança mínima para acionar LED da classe (padrão 0.70).")
    parser.add_argument("--teste-imagem", type=Path, default=None, help="Testa 1 imagem offline sem abrir webcam.")
    args = parser.parse_args()

    if args.treinar_presets:
        res = treinar_presets_demo(progresso_cb=print)
        for k, v in res.items():
            print(f"  ✅ {k:<24} | Acc={v['acc_mean']:.2f}% | F1={v['f1_mean']:.2f}% ({v['n_amostras']} imgs)")
        return

    caminho_modelo = (MODELOS_DEMO_DIR / f"{args.preset}.pkl") if args.preset else args.modelo
    modelo, extratores, cfg_base = carregar_modelo(caminho_modelo)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"✅ Modelo carregado: {caminho_modelo.name} | Extratores={extratores} | ROI={args.roi} | RAM={rss_mb:.1f} MB")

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
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320 if args.modo_atom else 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240 if args.modo_atom else 480)

    controlador = ControladorEstabilidadeEsteira(
        janela=args.janela_media,
        votos_min=max(1, args.janela_media - 1),
        conf_min=args.conf_min,
        margem_min=0.25,
    )
    modos_ciclo = ["onnx", "pdi", "caixa_fixa", "sem_roi"] if args.modo_atom else ["onnx", "pdi", "caixa_fixa", "sem_roi", "yolo"]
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

            # Gestão rigorosa de memória (evita vazamento/acúmulo de buffers em CPUs Intel Atom 2 GB)
            del frame, res, painel
            if args.modo_atom:
                gc.collect()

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
