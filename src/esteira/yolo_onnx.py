"""
Detecção de ROI ultraleve via YOLO ONNX INT8 (ONNX Runtime CPU, sem PyTorch/Ultralytics).
Projetado para rodar com baixa RAM em processadores Intel Atom (2 GB RAM).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False

_CLASSES_ALVO = {39: "bottle", 46: "banana"}
_ORT_SESSION = None
_ORT_INPUT_NAME = None
_ORT_IMGSZ = 320


def _resolver_caminho_onnx() -> Path | None:
    raizes = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        raizes.append(Path(sys._MEIPASS))
    raizes.append(Path(__file__).resolve().parents[2])
    raizes.append(Path.cwd())

    nomes = ("yolo26n_320_int8.onnx", "yolo26n_320.onnx")
    for base in raizes:
        for sub in (base / "dataset" / "modelos_demo", base / "modelos_demo", base):
            for nome in nomes:
                p = sub / nome
                if p.exists():
                    return p
    return None


def _get_session():
    global _ORT_SESSION, _ORT_INPUT_NAME, _ORT_IMGSZ
    if not HAS_ORT:
        return None
    if _ORT_SESSION is None:
        caminho = _resolver_caminho_onnx()
        if caminho is None:
            return None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _ORT_SESSION = ort.InferenceSession(str(caminho), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = _ORT_SESSION.get_inputs()[0]
        _ORT_INPUT_NAME = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
            _ORT_IMGSZ = int(inp.shape[2])
    return _ORT_SESSION


def _letterbox(img_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_w = (imgsz - nw) // 2
    pad_h = (imgsz - nh) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, pad_w, pad_h


def detectar_roi_yolo_onnx(
    img_bgr: np.ndarray,
    padding_pct: int = 10,
    conf_min: float = 0.40,
    area_min_rel: float = 0.03,
) -> tuple[tuple[int, int, int, int], str] | None:
    """
    Detecta a melhor caixa de Garrafa (39) ou Banana (46) usando YOLO ONNX INT8.
    Retorna ((x, y, rw, rh), label) ou None caso nenhuma detecção válida seja encontrada.
    """
    sess = _get_session()
    if sess is None or img_bgr is None or img_bgr.size == 0:
        return None

    h_img, w_img = img_bgr.shape[:2]
    imgsz = _ORT_IMGSZ
    lb, scale, pad_w, pad_h = _letterbox(img_bgr, imgsz)
    blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    out = sess.run(None, {_ORT_INPUT_NAME: blob})[0]  # (1, 84, N)
    preds = out[0]
    if preds.shape[0] == 84:
        preds = preds.T  # (N, 84)

    # Analisa apenas as colunas das classes-alvo (4+39=43 bottle, 4+46=50 banana)
    scores_bottle = preds[:, 4 + 39]
    scores_banana = preds[:, 4 + 46]
    max_scores = np.maximum(scores_bottle, scores_banana)
    mask_ok = max_scores >= conf_min
    if not np.any(mask_ok):
        return None

    cand_idx = np.where(mask_ok)[0]
    melhor_rect = None
    melhor_score = -1.0
    melhor_cls = ""

    for idx in cand_idx:
        sc_b = float(scores_bottle[idx])
        sc_n = float(scores_banana[idx])
        cls_nome = "bottle" if sc_b >= sc_n else "banana"
        sc = max(sc_b, sc_n)

        cx, cy, bw, bh = preds[idx, :4]
        x1 = (cx - bw / 2.0 - pad_w) / scale
        y1 = (cy - bh / 2.0 - pad_h) / scale
        x2 = (cx + bw / 2.0 - pad_w) / scale
        y2 = (cy + bh / 2.0 - pad_h) / scale

        x1 = max(0.0, min(float(w_img), float(x1)))
        y1 = max(0.0, min(float(h_img), float(y1)))
        x2 = max(0.0, min(float(w_img), float(x2)))
        y2 = max(0.0, min(float(h_img), float(y2)))

        rw = x2 - x1
        rh = y2 - y1
        if (rw * rh) / float(max(w_img * h_img, 1)) < area_min_rel:
            continue

        if sc > melhor_score:
            pad_x = rw * (padding_pct / 100.0)
            pad_y = rh * (padding_pct / 100.0)
            rx1 = int(max(0, round(x1 - pad_x)))
            ry1 = int(max(0, round(y1 - pad_y)))
            rx2 = int(min(w_img, round(x2 + pad_x)))
            ry2 = int(min(h_img, round(y2 + pad_y)))
            melhor_rect = (rx1, ry1, max(4, rx2 - rx1), max(4, ry2 - ry1))
            melhor_score = sc
            melhor_cls = cls_nome

    if melhor_rect is None:
        return None
    return melhor_rect, f"ONNX-INT8: {melhor_cls} {melhor_score * 100:.0f}%"
