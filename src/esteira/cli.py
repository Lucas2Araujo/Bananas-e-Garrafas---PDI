"""CLI do Plano B Ultra-Leve (OpenCV + scikit-learn + pyserial, sem PySide6)."""

import argparse
import gc
import importlib.util
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

if os.name == "posix" and os.environ.get("XDG_SESSION_TYPE") == "wayland" and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

from src.esteira.camera import detectar_cameras_ativas
from src.esteira.estabilidade import ControladorEstabilidadeEsteira, processar_frame
from src.esteira.hud_opencv import desenhar_painel
from src.esteira.presets import MODELO_PADRAO, MODELOS_DEMO_DIR, PRESETS_DEMO, RAIZ, carregar_modelo, treinar_presets_demo
from src.esteira.serial_esp import PonteSerialESP, listar_portas_seriais


def _selecionar_imagem_nativa(pasta_inicial: Path) -> Path | None:
    """Abre o seletor de arquivos nativo do SO (zenity/kdialog/tkinter) sem pesar no Atom."""
    inicio = str(pasta_inicial) + "/" if pasta_inicial.exists() else ""

    if shutil.which("zenity"):
        cmd = [
            "zenity",
            "--file-selection",
            "--title=Escolher foto para testar (Banana / Garrafa)",
            "--file-filter=Imagens | *.jpg *.jpeg *.png *.bmp *.webp *.JPG *.JPEG *.PNG",
            "--file-filter=Todos os arquivos | *",
        ]
        if inicio:
            cmd.extend(["--filename", inicio])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        caminho = proc.stdout.strip()
        if proc.returncode == 0 and caminho:
            return Path(caminho)
        return None

    if shutil.which("kdialog"):
        cmd = [
            "kdialog",
            "--getopenfilename",
            inicio or str(Path.home()),
            "*.jpg *.jpeg *.png *.bmp *.webp|Imagens",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        caminho = proc.stdout.strip()
        if proc.returncode == 0 and caminho:
            return Path(caminho)
        return None

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        caminho = filedialog.askopenfilename(
            title="Escolher foto para testar (Banana / Garrafa)",
            initialdir=str(pasta_inicial) if pasta_inicial.exists() else str(Path.home()),
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos os arquivos", "*.*")],
        )
        root.destroy()
        return Path(caminho) if caminho else None
    except Exception:
        print("⚠️ Nenhum seletor gráfico disponível (instale 'zenity' ou use --teste-imagem <caminho>).")
        return None


def main():
    parser = argparse.ArgumentParser(description="Esteira PDI Tempo Real (Plano B Leve + ESP32/ESP8266 Serial).")
    parser.add_argument("--modelo", type=Path, default=MODELO_PADRAO, help="Caminho do .pkl treinado.")
    parser.add_argument("--preset", choices=list(PRESETS_DEMO.keys()), default=None, help="Usa um dos presets pré-treinados em dataset/modelos_demo/.")
    parser.add_argument("--treinar-presets", action="store_true", help="Treina e salva os presets em dataset/modelos_demo/ e sai.")
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam (padrão 0).")
    parser.add_argument("--porta", type=str, default="auto", help="Porta Serial da ESP ('auto', '/dev/ttyUSB0', 'COM3' ou 'none').")
    parser.add_argument("--baud", type=int, default=115200, help="Baudrate Serial (padrão 115200).")
    parser.add_argument("--wifi", type=str, default="http://192.168.4.1", help="URL HTTP do ESP32 em modo AP Wi-Fi (padrão http://192.168.4.1).")
    parser.add_argument(
        "--modo-esp",
        choices=["auto", "wifi", "serial", "simulador"],
        default="auto",
        help="Canal de comunicação com o ESP32 ('auto' tenta Wi-Fi e faz fallback para Serial).",
    )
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
    parser.add_argument(
        "--resize",
        type=int,
        choices=[256, 384, 512],
        default=None,
        help="Sobrescreve resize_max_lado do modelo (mantém morf_ksize=5 no padrão oficial 5×5).",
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

    preset_inicial = args.preset
    if preset_inicial is None and args.modo_atom and args.modelo == MODELO_PADRAO:
        if (MODELOS_DEMO_DIR / "enxuto_13d_svm.pkl").exists():
            preset_inicial = "enxuto_13d_svm"

    caminho_modelo = (MODELOS_DEMO_DIR / f"{preset_inicial}.pkl") if preset_inicial else args.modelo
    modelo, extratores, cfg_base = carregar_modelo(caminho_modelo)
    cfg_base = dict(cfg_base)

    def _aplicar_override_resize(cfg: dict) -> dict:
        if args.resize is None:
            return cfg
        morf_por_resize = {256: 5, 384: 5, 512: 5}
        novo = dict(cfg)
        novo["resize_max_lado"] = args.resize
        novo["morf_ksize"] = morf_por_resize[args.resize]
        return novo

    cfg_base = _aplicar_override_resize(cfg_base)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(
        f"✅ Modelo carregado: {caminho_modelo.name} | Extratores={extratores} | "
        f"Resize={cfg_base.get('resize_max_lado')}px | Filtro={cfg_base.get('filtro')}({cfg_base.get('filtro_ksize')}) | "
        f"γ={cfg_base.get('gamma')} | Morf={cfg_base.get('morf_ksize')}×{cfg_base.get('morf_ksize')} | "
        f"ROI={args.roi} | RAM={rss_mb:.1f} MB"
    )

    porta_alvo = args.porta
    if porta_alvo == "auto":
        portas = listar_portas_seriais()
        porta_alvo = portas[0] if portas else None
    elif porta_alvo and porta_alvo.lower() == "none":
        porta_alvo = None

    esp = PonteSerialESP(porta_alvo, baud=args.baud, wifi_url=args.wifi, modo=args.modo_esp)

    tem_ultralytics = (not getattr(sys, "frozen", False)) and (importlib.util.find_spec("ultralytics") is not None)
    modo_roi_inicial = args.roi
    if modo_roi_inicial == "yolo" and not tem_ultralytics:
        print("⚠️ 'ultralytics' não está disponível neste executável leve. Usando ROI 'onnx' automaticamente.")
        modo_roi_inicial = "onnx"

    if args.teste_imagem is not None:
        img = cv2.imread(str(args.teste_imagem))
        if img is None:
            raise FileNotFoundError(f"Não foi possível ler {args.teste_imagem}")
        t0 = time.perf_counter()
        res, probs, motivo = processar_frame(img, modelo, extratores, cfg_base, modo_roi_inicial)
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
        if esp.conectado:
            if cmd != "WAIT":
                esp.enviar("WAIT", forcar=True)
                time.sleep(0.12)
            esp.enviar(cmd, forcar=True)
            print(f"📡 Enviado para ESP32 ({esp.canal_ativo}): {cmd} — aguardando execução no hardware...")
            time.sleep(2.4 if cmd != "WAIT" else 0.35)
        else:
            esp.enviar(cmd, forcar=True)
        esp.fechar(enviar_wait=False)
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
    modos_ciclo = ["onnx", "pdi", "caixa_fixa", "sem_roi"]
    if tem_ultralytics and not args.modo_atom:
        modos_ciclo.append("yolo")
    modo_atual = modo_roi_inicial
    presets_disp = [k for k in PRESETS_DEMO if (MODELOS_DEMO_DIR / f"{k}.pkl").exists()]
    preset_atual = preset_inicial or (presets_disp[0] if presets_disp else "modelo_pdi")
    t_prev = time.perf_counter()

    nomes_curtos_preset = {
        "enxuto_13d_svm": "Enxuto 13d (512px, 5x5)",
        "estavel_6d_svm": "Estavel 6d (256px)",
        "campeao_completo_svm": "Campeao 1 (HOG+Gab)",
        "campeao_enxuto_svm": "Campeao 2 (Gabor)",
        "classico_glcm_hu_svm": "Classico 1 (GLCM+Hu)",
        "classico_forma_lbp_rf": "Classico 2 (LBP RF)",
    }

    janela = "Esteira PDI - Tempo Real (Plano B Leve)"
    cv2.namedWindow(janela, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(janela, 880, 560)

    estado_ui = {
        "acoes": deque(maxlen=4),
        "hitboxes": [],
        "mouse": (-1, -1),
        "flash_acao": None,
        "flash_ate": 0.0,
        "foto_ativa": None,  # dict(frame, res, cmd, status, cor, nome) quando testando foto
        "ultima_pasta_foto": None,
    }

    def _executar_teste_foto():
        pasta_ini = estado_ui["ultima_pasta_foto"]
        if pasta_ini is None or not Path(pasta_ini).exists():
            pasta_ini = Path.cwd() if not getattr(sys, "frozen", False) else Path.cwd()
        caminho = _selecionar_imagem_nativa(Path(pasta_ini))
        if caminho is None:
            return
        estado_ui["ultima_pasta_foto"] = caminho.parent
        img = cv2.imread(str(caminho))
        if img is None:
            print(f"⚠️ Não foi possível abrir a imagem: {caminho}")
            return
        t0 = time.perf_counter()
        res_f, probs_f, motivo_f = processar_frame(img, modelo, extratores, cfg_base, modo_atual)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if probs_f is None:
            cmd_f = "WAIT"
            status_f = f"FOTO ({caminho.name}): {motivo_f}"
            cor_f = (70, 75, 85)
        else:
            pred_f = int(np.argmax(probs_f))
            conf_f = int(round(float(probs_f[pred_f]) * 100.0))
            if pred_f == 1:
                cmd_f = f"B:{conf_f}"
                status_f = f"FOTO: BANANA ({conf_f}%) - {dt_ms:.0f}ms"
                cor_f = (20, 150, 225)
            else:
                cmd_f = f"G:{conf_f}"
                status_f = f"FOTO: GARRAFA ({conf_f}%) - {dt_ms:.0f}ms"
                cor_f = (210, 110, 30)

        estado_ui["foto_ativa"] = {
            "frame": img,
            "res": res_f,
            "cmd": cmd_f,
            "status": status_f,
            "cor": cor_f,
            "nome": caminho.name,
        }
        controlador.reset()
        if cmd_f != "WAIT":
            esp.enviar("WAIT", forcar=True)
            time.sleep(0.08)
        esp.enviar(cmd_f, forcar=True)
        print(f"🖼️ Foto testada: {caminho.name} -> {cmd_f} ({dt_ms:.0f} ms)")

    def _ao_mouse(event, mx, my, _flags, _param):
        estado_ui["mouse"] = (mx, my)
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for acao, x1, y1, x2, y2 in estado_ui["hitboxes"]:
            if x1 <= mx <= x2 and y1 <= my <= y2:
                estado_ui["acoes"].append(acao)
                estado_ui["flash_acao"] = acao
                estado_ui["flash_ate"] = time.perf_counter() + 0.18
                return

    cv2.setMouseCallback(janela, _ao_mouse)

    try:
        while True:
            if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
                break

            foto = estado_ui["foto_ativa"]
            if foto is not None:
                frame = foto["frame"]
                res = foto["res"]
                cmd = foto["cmd"]
                status = foto["status"]
                cor = foto["cor"]
                fps = 0.0
                agora = time.perf_counter()
                cv2.waitKey(1)
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    cv2.waitKey(10)
                    continue

                # Processa eventos de janela rapidamente antes da inferência
                cv2.waitKey(1)

                res, cmd, status, cor = controlador.atualizar(frame, modelo, extratores, cfg_base, modo_atual)
                agora = time.perf_counter()
                fps = 1.0 / max(agora - t_prev, 1e-4)
                t_prev = agora

                esp.enviar(cmd)
            if esp.conectado:
                esp_sub = esp.canal_ativo
                cor_esp = (94, 197, 34)       # Verde (BGR)
            elif esp.tentando_reconectar:
                esp_sub = "Buscando Wi-Fi/USB..."
                cor_esp = (11, 158, 245)      # Âmbar (BGR)
            else:
                esp_sub = f"Reconectar ({esp.ultimo_erro})" if esp.ultimo_erro else "Reconectar Wi-Fi/USB"
                cor_esp = (139, 116, 100)     # Cinza-azulado (BGR)

            sub_foto = f"{foto['nome']} (W=Camera)" if foto is not None else "Abrir foto e enviar ao ESP"
            botoes = [
                ("cam", "[C] Camera", f"Ativa: [{cam_idx_atual}] ({len(cam_indices)} disp.)", (246, 130, 59)),
                ("roi", "[R] Modo ROI", f"Atual: {modo_atual.upper()}", (166, 184, 20)),
                ("modelo", "[M] Modelo", nomes_curtos_preset.get(preset_atual, preset_atual), (246, 92, 139)),
                ("esp", "[P] ESP32", esp_sub, cor_esp),
                ("foto", "[I] Testar Foto", sub_foto, (168, 85, 247)),
                ("wait", "[W] Reset / WAIT", "Volta camera e envia WAIT" if foto is not None else "Limpa historico e envia WAIT", (8, 179, 234)),
                ("sair", "[Q] Sair", "Encerrar aplicacao", (68, 68, 239)),
            ]
            flash_ativo = estado_ui["flash_acao"] if agora < estado_ui["flash_ate"] else None
            info_extra = (
                f"{'Modo Atom (320x240)' if args.modo_atom else 'Modo Normal (640x480)'} | "
                f"Seg: {cfg_base.get('resize_max_lado', 256)}px"
            )
            painel, hitboxes = desenhar_painel(
                frame,
                res,
                cmd,
                status,
                cor,
                fps,
                esp.conectado,
                botoes_topo=botoes,
                esp_canal=esp.canal_ativo,
                mouse_pos=estado_ui["mouse"],
                acao_flash=flash_ativo,
                info_extra=info_extra,
            )
            estado_ui["hitboxes"] = hitboxes
            cv2.imshow(janela, painel)

            # Gestão rigorosa de memória (evita vazamento/acúmulo de buffers em CPUs Intel Atom 2 GB)
            if foto is None:
                del frame, res
            del painel
            if args.modo_atom:
                gc.collect()

            tecla = cv2.waitKey(10) & 0xFF
            acao = estado_ui["acoes"].popleft() if estado_ui["acoes"] else None

            if tecla in (ord("q"), 27) or acao == "sair":
                break
            elif tecla == ord("c") or acao == "cam":
                if estado_ui["foto_ativa"] is not None:
                    estado_ui["foto_ativa"] = None
                    controlador.reset()
                    continue
                cap.release()
                novas = detectar_cameras_ativas()
                if novas:
                    cam_indices = [i for i, _ in novas]
                    cam_nomes = {i: n for i, n in novas}
                pos = (cam_indices.index(cam_idx_atual) + 1) % len(cam_indices) if cam_idx_atual in cam_indices else 0
                cam_idx_atual = cam_indices[pos]
                cap = cv2.VideoCapture(cam_idx_atual)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320 if args.modo_atom else 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240 if args.modo_atom else 480)
                controlador.reset()
                print(f"📷 Câmera ativa: [{cam_idx_atual}] {cam_nomes.get(cam_idx_atual, '')}")
            elif tecla == ord("r") or acao == "roi":
                idx = (modos_ciclo.index(modo_atual) + 1) % len(modos_ciclo) if modo_atual in modos_ciclo else 0
                modo_atual = modos_ciclo[idx]
                controlador.reset()
                print(f"🎯 ROI trocado para: {modo_atual}")
            elif (tecla == ord("m") or acao == "modelo") and presets_disp:
                pos = (presets_disp.index(preset_atual) + 1) % len(presets_disp) if preset_atual in presets_disp else 0
                preset_atual = presets_disp[pos]
                modelo, extratores, cfg_base = carregar_modelo(MODELOS_DEMO_DIR / f"{preset_atual}.pkl")
                cfg_base = _aplicar_override_resize(cfg_base)
                controlador.reset()
                print(f"🧠 Preset trocado para: {preset_atual} ({extratores})")
            elif tecla == ord("i") or acao == "foto":
                _executar_teste_foto()
            elif tecla == ord("p") or acao == "esp":
                print("🔄 Tentando reconectar ESP32 (Wi-Fi / Serial USB)...")
                esp.reconectar_agora()
            elif tecla == ord("w") or acao == "wait":
                estado_ui["foto_ativa"] = None
                controlador.reset()
                esp.enviar("WAIT", forcar=True)
            elif tecla == ord("1"):
                controlador.reset()
                esp.enviar("WAIT", forcar=True)
                time.sleep(0.08)
                esp.enviar("B:96", forcar=True)
                print("🍌 Teste manual enviado ao ESP32: B:96")
            elif tecla == ord("2"):
                controlador.reset()
                esp.enviar("WAIT", forcar=True)
                time.sleep(0.08)
                esp.enviar("G:94", forcar=True)
                print("🍾 Teste manual enviado ao ESP32: G:94")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        esp.fechar()
