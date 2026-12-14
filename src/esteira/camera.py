"""Descoberta de câmeras ativas (webcams físicas e virtuais v4l2)."""

from pathlib import Path
import cv2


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
