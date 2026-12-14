"""Tema visual claro acadêmico (compartilhado entre Estúdio PDI e Modo Apresentação) e utilitários Qt."""

from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap

from src.core.validacao_metricas import DATASET_DIR

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STYLESHEET = """
QMainWindow, QWidget {
    background-color: #f1f5f9;
    color: #0f172a;
    font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #cbd5e1;
    background: #f1f5f9;
    border-radius: 8px;
}
QTabBar::tab {
    background: #e2e8f0;
    color: #334155;
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #1d4ed8;
    border: 1px solid #cbd5e1;
    border-bottom: none;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 700;
    color: #1e293b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #1d4ed8;
}
QPushButton {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1d4ed8;
}
QPushButton:disabled {
    background-color: #94a3b8;
}
QPushButton[variant="secondary"] {
    background-color: #e2e8f0;
    color: #1e293b;
}
QPushButton[variant="secondary"]:hover {
    background-color: #cbd5e1;
}
QPushButton[variant="success"] {
    background-color: #16a34a;
}
QPushButton[variant="success"]:hover {
    background-color: #15803d;
}
QPushButton[variant="danger"] {
    background-color: #dc2626;
}
QPushButton[variant="danger"]:hover {
    background-color: #b91c1c;
}
QComboBox {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
}
QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background-color: #e2e8f0;
    text-align: center;
    font-weight: 700;
    height: 22px;
}
QTextEdit {
    background-color: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    padding: 8px;
    font-family: "Consolas", "Fira Code", monospace;
    font-size: 12px;
}
"""


def cv2_to_qpixmap(img: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    """Converte matriz OpenCV (Gray ou BGR) para QPixmap mantendo proporção."""
    if img is None or img.size == 0:
        return QPixmap()
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def carregar_gt_para_arquivo(caminho_img: str | None) -> np.ndarray | None:
    """Tenta localizar a máscara GT correspondente em dataset/masks/{reciclavel,organico}."""
    if not caminho_img:
        return None
    stem = Path(caminho_img).stem
    for sub in ("organico", "reciclavel"):
        cand = DATASET_DIR / "masks" / sub / f"{stem}.png"
        if cand.exists():
            return cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
    return None
