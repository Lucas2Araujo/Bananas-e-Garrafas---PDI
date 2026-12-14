"""Widgets reutilizáveis do Estúdio PDI e do Modo Apresentação."""

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from src.ui.tema import cv2_to_qpixmap


class EtapaCard(QFrame):
    """Card clicável da esteira do pipeline."""

    clicked = Signal(str)

    def __init__(self, chave: str, titulo: str, cor_badge: str, largura: int = 154, altura_min: int = 172):
        super().__init__()
        self.chave = chave
        self.cor_badge = cor_badge
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(largura)
        self.setMinimumHeight(altura_min)
        self._selecionado = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.lbl_titulo = QLabel(titulo)
        self.lbl_titulo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_titulo.setStyleSheet(
            f"background-color: {cor_badge}; color: white; border-radius: 5px; padding: 3px 6px; font-weight: 700; font-size: 11px;"
        )
        layout.addWidget(self.lbl_titulo)

        self.lbl_img = QLabel("Sem imagem")
        self.lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_img.setFixedSize(largura - 14, 98)
        self.lbl_img.setStyleSheet("background-color: #0f172a; color: #94a3b8; border-radius: 6px; font-size: 11px;")
        layout.addWidget(self.lbl_img)

        self.lbl_badge = QLabel("—")
        self.lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_badge.setWordWrap(True)
        self.lbl_badge.setStyleSheet("color: #475569; font-size: 11px; font-weight: 600;")
        layout.addWidget(self.lbl_badge)

        self.set_selecionado(False)

    def set_selecionado(self, ativo: bool):
        self._selecionado = ativo
        borda = "2px solid #2563eb" if ativo else "1px solid #cbd5e1"
        bg = "#eff6ff" if ativo else "#ffffff"
        self.setStyleSheet(f"EtapaCard {{ background-color: {bg}; border: {borda}; border-radius: 10px; }}")

    def atualizar(self, img: np.ndarray | None, badge: str):
        if img is not None:
            w = max(60, self.lbl_img.width() - 4)
            h = max(40, self.lbl_img.height() - 4)
            self.lbl_img.setPixmap(cv2_to_qpixmap(img, w, h))
            self.lbl_img.setText("")
        else:
            self.lbl_img.clear()
            self.lbl_img.setText("Sem imagem")
        self.lbl_badge.setText(badge)

    def mousePressEvent(self, event):
        self.clicked.emit(self.chave)
        super().mousePressEvent(event)
