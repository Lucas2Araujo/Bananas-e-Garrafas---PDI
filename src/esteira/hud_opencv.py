"""HUD leve em OpenCV para o modo Plano B (sem dependência de PySide6)."""

import unicodedata
import cv2
import numpy as np


def texto_ascii_cv2(texto: str) -> str:
    """Converte texto UTF-8 para ASCII limpo para evitar '???' no cv2.putText."""
    t = texto.replace("—", "-").replace("–", "-").replace("➜", "->").replace("→", "->")
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii").strip()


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
                topo, texto_ascii_cv2(rotulo)[:22], (x1 + 6, y1 + 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
            )
            hitboxes.append((acao, x1, y1, x2, y2))

    mask_bgr = cv2.cvtColor(res["mask_final"], cv2.COLOR_GRAY2BGR)
    mw = max(120, w // 4)
    mh = int(h * (mw / max(w, 1)))
    mini = cv2.resize(mask_bgr, (mw, mh), interpolation=cv2.INTER_NEAREST)
    vis[10 : 10 + mh, w - mw - 10 : w - 10] = mini
    cv2.rectangle(vis, (w - mw - 10, 10), (w - 10, 10 + mh), (255, 255, 255), 2)

    barra_h = 74
    banner = np.full((barra_h, w, 3), cor_banner, dtype=np.uint8)
    cv2.putText(banner, texto_ascii_cv2(texto_status), (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2, cv2.LINE_AA)
    esp_txt = "ESP: CONECTADA" if esp_ok else "ESP: SIMULADOR"
    sub = texto_ascii_cv2(
        f"CMD: {cmd_atual:<6} | ROI: {res['label_roi']} | {fps:4.1f} FPS | {esp_txt}"
    )
    cv2.putText(banner, sub, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([topo, vis, banner]), hitboxes
