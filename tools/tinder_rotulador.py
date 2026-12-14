import csv
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from download_datasets import (
    HAS_REMBG,
    VALID_EXTS,
    compose_on_custom_background,
    compute_dhash,
    compute_md5,
    deduplicate_all,
    download_batch,
    generate_catalog,
    record_rejected_hash,
)


STAGING_DIR = Path("dataset_staging")
DATASET_DIR = Path("dataset")
MASKS_DIR = DATASET_DIR / "masks"
REJECTED_FILE = STAGING_DIR / "rejected_hashes.txt"
DEFAULT_BG_PATH = DATASET_DIR / "Fundos" / "20261213_172040.jpg"
CLIP_AUDIT_JSON = Path("resultados/auditoria_clip.json")

CLASS_TO_LABEL = {
    "organico": "Banana",
    "reciclavel": "Garrafa",
}

TARGET_MAP = {
    "Ambas": "ambas",
    "Só Bananas": "organico",
    "Bananas Maduras/Escuras": "bananas_maduras",
    "Só Cascas (Banana)": "cascas",
    "Só Garrafas": "reciclavel",
    "Garrafas Amassadas (PET)": "garrafas_amassadas",
}


UNLABELED_LIST_FILE = DATASET_DIR / "nao_rotuladas.txt"


def export_unlabeled_list() -> tuple[Path, dict[str, list[str]]]:
    """Gera dataset/nao_rotuladas.txt com todas as imagens sem máscara para rotulação manual."""
    unlabeled: dict[str, list[str]] = {"organico": [], "reciclavel": []}
    for cls_name in ("organico", "reciclavel"):
        img_dir = DATASET_DIR / cls_name
        mask_dir = MASKS_DIR / cls_name
        if not img_dir.exists():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in VALID_EXTS:
                if not (mask_dir / f"{p.stem}.png").exists():
                    unlabeled[cls_name].append(f"{cls_name}/{p.name}")

    lines = [
        "# Fotos aprovadas sem máscara (rotular manualmente depois)",
        f"# Total: {len(unlabeled['organico']) + len(unlabeled['reciclavel'])} "
        f"(organico={len(unlabeled['organico'])}, reciclavel={len(unlabeled['reciclavel'])})",
        "",
    ]
    for cls_name in ("organico", "reciclavel"):
        if unlabeled[cls_name]:
            lines.append(f"## {cls_name} ({len(unlabeled[cls_name])})")
            lines.extend(unlabeled[cls_name])
            lines.append("")

    UNLABELED_LIST_FILE.write_text("\n".join(lines), encoding="utf-8")
    return UNLABELED_LIST_FILE, unlabeled


def get_dataset_balance() -> dict[str, tuple[int, int, int]]:
    """Retorna {classe: (com_mascara, total_imagens, na_fila_staging)}."""
    stats: dict[str, tuple[int, int, int]] = {}
    for cls_name in ("organico", "reciclavel"):
        img_dir = DATASET_DIR / cls_name
        mask_dir = MASKS_DIR / cls_name
        stg_dir = STAGING_DIR / cls_name
        total_imgs = (
            sum(1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
            if img_dir.exists()
            else 0
        )
        total_masks = (
            sum(1 for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            if mask_dir.exists()
            else 0
        )
        total_stg = (
            sum(
                1
                for p in stg_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_EXTS and not p.name.endswith(".rembg_mask.png")
            )
            if stg_dir.exists()
            else 0
        )
        stats[cls_name] = (total_masks, total_imgs, total_stg)
    return stats


def get_subclass_counts() -> dict[str, int]:
    """Lê dataset/catalog.csv e retorna a contagem de imagens por subclasse CLIP."""
    counts: dict[str, int] = {}
    catalog_path = DATASET_DIR / "catalog.csv"
    if not catalog_path.exists():
        return counts
    try:
        with open(catalog_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sub = (row.get("subclass") or "").strip()
                cls_name = (row.get("class") or "").strip()
                if sub:
                    counts[sub] = counts.get(sub, 0) + 1
                elif cls_name:
                    key = f"sem_clip_{cls_name}"
                    counts[key] = counts.get(key, 0) + 1
    except Exception:
        pass
    return counts


def get_next_index(cls_dir: Path) -> int:
    """Retorna o próximo índice numérico disponível na pasta da classe."""
    max_idx = 2000
    if cls_dir.exists():
        for p in cls_dir.iterdir():
            if p.is_file() and p.stem.isdigit():
                max_idx = max(max_idx, int(p.stem))
    return max_idx + 1


def extract_auto_polygon(img_bgr: np.ndarray, v_thresh: int = 25) -> tuple[list[list[float]], np.ndarray]:
    """Extrai automaticamente o polígono do objeto principal em fundo escuro."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]

    _, mask = cv2.threshold(v_channel, v_thresh, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], mask

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 200:
        return [], mask

    epsilon = 0.003 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    points = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]

    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return points, clean_mask


def save_labelme_json(
    json_path: Path,
    image_filename: str,
    label: str,
    points: list[list[float]],
    height: int,
    width: int,
) -> None:
    """Salva anotação no formato LabelMe compatível com o dataset existente."""
    data = {
        "version": "7.11.0",
        "flags": {},
        "shapes": [
            {
                "label": label,
                "points": points,
                "group_id": None,
                "description": "",
                "shape_type": "polygon",
                "flags": {},
                "mask": None,
            }
        ],
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class DuplicatesDialog(QDialog):
    """Visualizador lado a lado de quase-duplicatas detectadas pelo CLIP."""

    def __init__(self, pairs: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quase-Duplicatas Visuais (CLIP)")
        self.resize(980, 620)
        self.pairs = [
            p for p in pairs
            if (DATASET_DIR / p["img_a"]).exists() and (DATASET_DIR / p["img_b"]).exists()
        ]
        self.idx = 0
        self.removed_count = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.lbl_header = QLabel("")
        self.lbl_header.setStyleSheet("font-size: 15px; font-weight: bold; color: #ffd54f;")
        layout.addWidget(self.lbl_header)

        imgs_row = QHBoxLayout()
        imgs_row.setSpacing(14)

        col_a = QVBoxLayout()
        self.lbl_name_a = QLabel("")
        self.lbl_name_a.setAlignment(Qt.AlignCenter)
        self.lbl_img_a = QLabel("")
        self.lbl_img_a.setAlignment(Qt.AlignCenter)
        self.lbl_img_a.setMinimumSize(420, 380)
        self.lbl_img_a.setStyleSheet("background-color: #141414; border: 1px solid #333; border-radius: 10px;")
        col_a.addWidget(self.lbl_name_a)
        col_a.addWidget(self.lbl_img_a, 1)
        imgs_row.addLayout(col_a, 1)

        col_b = QVBoxLayout()
        self.lbl_name_b = QLabel("")
        self.lbl_name_b.setAlignment(Qt.AlignCenter)
        self.lbl_img_b = QLabel("")
        self.lbl_img_b.setAlignment(Qt.AlignCenter)
        self.lbl_img_b.setMinimumSize(420, 380)
        self.lbl_img_b.setStyleSheet("background-color: #141414; border: 1px solid #333; border-radius: 10px;")
        col_b.addWidget(self.lbl_name_b)
        col_b.addWidget(self.lbl_img_b, 1)
        imgs_row.addLayout(col_b, 1)

        layout.addLayout(imgs_row, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_del_a = QPushButton("🗑 Excluir Esquerda (A)")
        self.btn_del_a.setObjectName("btnReject")
        self.btn_del_a.setMinimumHeight(52)
        self.btn_del_a.clicked.connect(lambda: self._delete_side("img_a"))
        btn_row.addWidget(self.btn_del_a)

        self.btn_keep = QPushButton("⏭ Manter Ambas")
        self.btn_keep.setObjectName("btnNeutral")
        self.btn_keep.setMinimumHeight(52)
        self.btn_keep.clicked.connect(self._next_pair)
        btn_row.addWidget(self.btn_keep)

        self.btn_del_b = QPushButton("🗑 Excluir Direita (B)")
        self.btn_del_b.setObjectName("btnReject")
        self.btn_del_b.setMinimumHeight(52)
        self.btn_del_b.clicked.connect(lambda: self._delete_side("img_b"))
        btn_row.addWidget(self.btn_del_b)

        layout.addLayout(btn_row)
        self._show_pair()

    def _load_pix(self, path: Path) -> QPixmap:
        pix = QPixmap(str(path))
        if pix.isNull():
            return pix
        return pix.scaled(410, 370, Qt.KeepAspectRatio, Qt.SmoothTransformation)

    def _show_pair(self):
        while self.idx < len(self.pairs):
            p = self.pairs[self.idx]
            pa = DATASET_DIR / p["img_a"]
            pb = DATASET_DIR / p["img_b"]
            if pa.exists() and pb.exists():
                sim = p.get("similaridade", 0.0)
                aviso = "" if p.get("mesma_classe", True) else "   ⚠ CLASSES DIFERENTES!"
                self.lbl_header.setText(
                    f"Par {self.idx + 1}/{len(self.pairs)}   •   Similaridade CLIP: {sim:.4f}{aviso}   •   Excluídas: {self.removed_count}"
                )
                self.lbl_name_a.setText(f"A: {p['img_a']}")
                self.lbl_name_b.setText(f"B: {p['img_b']}")
                self.lbl_img_a.setPixmap(self._load_pix(pa))
                self.lbl_img_b.setPixmap(self._load_pix(pb))
                return
            self.idx += 1

        QMessageBox.information(
            self,
            "Revisão concluída",
            f"Todos os pares foram revisados.\nImagens excluídas: {self.removed_count}",
        )
        self.accept()

    def _delete_side(self, key: str):
        if self.idx >= len(self.pairs):
            return
        rel_fp = self.pairs[self.idx][key]
        img_path = DATASET_DIR / rel_fp
        if img_path.exists():
            img = cv2.imread(str(img_path))
            dh = compute_dhash(img) if img is not None else None
            md5 = compute_md5(img_path)
            record_rejected_hash(STAGING_DIR, dh, md5)
            cls_name = img_path.parent.name
            img_path.unlink(missing_ok=True)
            (DATASET_DIR / cls_name / f"{img_path.stem}.json").unlink(missing_ok=True)
            (MASKS_DIR / cls_name / f"{img_path.stem}.png").unlink(missing_ok=True)
            self.removed_count += 1
        self._next_pair()

    def _next_pair(self):
        self.idx += 1
        self._show_pair()


class ClipAuditWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def run(self):
        try:
            script_path = Path(__file__).resolve().parent / "rotular_subclasses_clip.py"
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or f"Código de saída {proc.returncode}").strip()
                self.failed.emit(err[-600:])
                return
            self.finished_ok.emit(get_subclass_counts())
        except Exception as exc:
            self.failed.emit(str(exc))


class RembgWorker(QThread):
    finished_ok = Signal(Path, bool)
    failed = Signal(str)

    def __init__(self, img_path: Path, bg_path: Path | None):
        super().__init__()
        self.img_path = img_path
        self.bg_path = bg_path

    def run(self):
        try:
            ok, _ = compose_on_custom_background(
                self.img_path,
                bg_path=self.bg_path,
                feather_px=2,
                save_mask=True,
            )
            self.finished_ok.emit(self.img_path, ok)
        except Exception as exc:
            self.failed.emit(str(exc))


class DownloadWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(int, int)
    failed = Signal(str)

    def __init__(
        self,
        target: str,
        custom_query: str,
        samples_per_query: int,
        allow_any_bg: bool = False,
        custom_bg_path: Path | None = None,
    ):
        super().__init__()
        self.target = target
        self.custom_query = custom_query
        self.samples_per_query = samples_per_query
        self.allow_any_bg = allow_any_bg
        self.custom_bg_path = custom_bg_path

    def run(self):
        class QtLogHandler(logging.Handler):
            def __init__(self, emit_fn):
                super().__init__()
                self.emit_fn = emit_fn

            def emit(self, record):
                msg = self.format(record)
                if "Response status code" in msg or "timed out" in msg or "ERROR" in msg:
                    short = msg.split(" - ")[-1][:100]
                    self.emit_fn(f"[!] {short}")

        handler = QtLogHandler(self.progress.emit)
        dl_logger = logging.getLogger("downloader")
        dl_logger.addHandler(handler)
        try:
            org_kept, rec_kept = download_batch(
                target=self.target,
                custom_query=self.custom_query,
                samples_per_query=self.samples_per_query,
                progress_cb=self.progress.emit,
                allow_any_bg=self.allow_any_bg,
                custom_bg_path=self.custom_bg_path,
            )
            self.finished_ok.emit(org_kept, rec_kept)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            dl_logger.removeHandler(handler)


class SwipeImageCard(QWidget):
    """Área de imagem grande com gesto de arrastar (touch/mouse) para aprovar ou rejeitar."""

    swiped_right = Signal()
    swiped_left = Signal()

    SWIPE_THRESHOLD = 110

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(320)
        self._pixmap: QPixmap | None = None
        self._empty_text = "Nenhuma imagem na fila.\nToque em '⬇ Baixar' acima para buscar novas imagens!"
        self._dragging = False
        self._start_pos = QPoint()
        self._drag_dx = 0

    def set_image_bgr(self, img_bgr: np.ndarray | None):
        self._drag_dx = 0
        if img_bgr is None:
            self._pixmap = None
        else:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._pixmap is not None:
            self._dragging = True
            self._start_pos = event.position().toPoint()
            self._drag_dx = 0

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._drag_dx = event.position().toPoint().x() - self._start_pos.x()
            self.update()

    def mouseReleaseEvent(self, event):
        if not self._dragging:
            return
        self._dragging = False
        dx = self._drag_dx
        self._drag_dx = 0
        self.update()
        if dx >= self.SWIPE_THRESHOLD:
            self.swiped_right.emit()
        elif dx <= -self.SWIPE_THRESHOLD:
            self.swiped_left.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        rect = self.rect().adjusted(6, 6, -6, -6)
        painter.setBrush(QColor("#141414"))
        painter.setPen(QColor("#2c2c2c"))
        painter.drawRoundedRect(rect, 18, 18)

        if self._pixmap is None:
            painter.setPen(QColor("#81c784"))
            painter.setFont(QFont("Segoe UI", 16, QFont.Bold))
            painter.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, self._empty_text)
            return

        inner = rect.adjusted(14, 14, -14, -14)
        scaled = self._pixmap.scaled(inner.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = inner.x() + (inner.width() - scaled.width()) // 2 + int(self._drag_dx * 0.45)
        y = inner.y() + (inner.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)

        # Indicador visual de swipe
        if abs(self._drag_dx) > 25:
            alpha = min(220, int(abs(self._drag_dx) * 1.6))
            if self._drag_dx > 0:
                badge_color = QColor(46, 125, 50, alpha)
                label = "✓ APROVAR"
            else:
                badge_color = QColor(198, 40, 40, alpha)
                label = "✕ REJEITAR"
            painter.setBrush(badge_color)
            painter.setPen(Qt.NoPen)
            badge_w, badge_h = 260, 74
            bx = rect.center().x() - badge_w // 2
            by = rect.center().y() - badge_h // 2
            painter.drawRoundedRect(bx, by, badge_w, badge_h, 16, 16)
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("Segoe UI", 18, QFont.Bold))
            painter.drawText(bx, by, badge_w, badge_h, Qt.AlignCenter, label)


class TinderRotuladorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dataset Studio Touch — Bananas & Garrafas")
        self.resize(1280, 820)

        self.queue: list[tuple[Path, str]] = []
        self.history: list[dict] = []
        self.current_img_bgr: np.ndarray | None = None
        self.current_points: list[list[float]] = []
        self.current_mask: np.ndarray | None = None
        self.download_worker: DownloadWorker | None = None
        self.rembg_worker: RembgWorker | None = None
        self.clip_worker: ClipAuditWorker | None = None
        self.qty_value = 10
        self.custom_bg_path: Path | None = DEFAULT_BG_PATH if DEFAULT_BG_PATH.exists() else None

        self._cleanup_undo_files()
        self._load_queue()
        self._build_ui()
        self._apply_touch_styles()
        self._bind_shortcuts()
        self._update_balance_bar()

        if self.queue:
            self._show_current()
        else:
            self._show_empty()
            self.drawer.setVisible(True)

    def _cleanup_undo_files(self):
        if STAGING_DIR.exists():
            for p in STAGING_DIR.glob(".undo_*"):
                if p.is_file():
                    p.unlink(missing_ok=True)

    def closeEvent(self, event):
        self._cleanup_undo_files()
        export_unlabeled_list()
        super().closeEvent(event)

    def _load_queue(self):
        existing_paths = {p for p, _ in self.queue}
        for cls_name in ("organico", "reciclavel"):
            cls_staging = STAGING_DIR / cls_name
            if cls_staging.exists():
                for p in sorted(cls_staging.iterdir()):
                    if (
                        p.is_file()
                        and p.suffix.lower() in VALID_EXTS
                        and not p.name.endswith(".rembg_mask.png")
                        and p not in existing_paths
                    ):
                        self.queue.append((p, cls_name))

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(16, 12, 16, 14)
        root_layout.setSpacing(10)

        # 1. Barra Superior (Equilíbrio + Ações de Download)
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        self.lbl_balance = QLabel("")
        self.lbl_balance.setObjectName("balancePill")
        self.lbl_balance.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        top_bar.addWidget(self.lbl_balance)

        self.btn_clip = QPushButton("🔍 CLIP Subclasses")
        self.btn_clip.setObjectName("btnNeutral")
        self.btn_clip.setMinimumHeight(52)
        self.btn_clip.setToolTip("Atualiza a contagem de subclasses (banana inteira/madura/casca e garrafa inteira/amassada) via CLIP")
        self.btn_clip.clicked.connect(self.run_clip_audit)
        top_bar.addWidget(self.btn_clip)

        self.btn_clip_dups = QPushButton("👯 Ver Repetidas")
        self.btn_clip_dups.setObjectName("btnNeutral")
        self.btn_clip_dups.setMinimumHeight(52)
        self.btn_clip_dups.setToolTip("Mostra lado a lado as imagens quase-duplicadas detectadas pelo CLIP para exclusão")
        self.btn_clip_dups.clicked.connect(self.open_clip_duplicates)
        top_bar.addWidget(self.btn_clip_dups)

        self.btn_labelme = QPushButton("🏷 Labelme")
        self.btn_labelme.setObjectName("btnPurple")
        self.btn_labelme.setMinimumHeight(52)
        self.btn_labelme.clicked.connect(self.open_labelme)
        top_bar.addWidget(self.btn_labelme)

        self.btn_dedup = QPushButton("🧹 Limpar Repetidas")
        self.btn_dedup.setObjectName("btnNeutral")
        self.btn_dedup.setMinimumHeight(52)
        self.btn_dedup.clicked.connect(self.deduplicate_now)
        top_bar.addWidget(self.btn_dedup)

        self.btn_balance = QPushButton("⚖ Equilibrar")
        self.btn_balance.setObjectName("btnBalance")
        self.btn_balance.setMinimumHeight(52)
        self.btn_balance.clicked.connect(self.start_balance_download)
        top_bar.addWidget(self.btn_balance)

        self.btn_toggle_dl = QPushButton("⬇ Baixar")
        self.btn_toggle_dl.setObjectName("btnPrimary")
        self.btn_toggle_dl.setMinimumHeight(52)
        self.btn_toggle_dl.setCheckable(True)
        self.btn_toggle_dl.clicked.connect(lambda checked: self.drawer.setVisible(checked))
        top_bar.addWidget(self.btn_toggle_dl)

        root_layout.addLayout(top_bar)

        # 2. Gaveta Retrátil de Download (touch-friendly)
        self.drawer = QFrame()
        self.drawer.setObjectName("drawerFrame")
        self.drawer.setVisible(False)
        drawer_layout = QVBoxLayout(self.drawer)
        drawer_layout.setContentsMargins(14, 12, 14, 12)
        drawer_layout.setSpacing(10)

        row_dl = QHBoxLayout()
        row_dl.setSpacing(10)

        self.combo_target = QComboBox()
        self.combo_target.addItems(list(TARGET_MAP.keys()))
        self.combo_target.setMinimumHeight(50)
        self.combo_target.setMinimumWidth(220)
        self.combo_target.currentTextChanged.connect(self._on_target_changed)
        row_dl.addWidget(self.combo_target)

        self.entry_query = QLineEdit()
        self.entry_query.setPlaceholderText("Busca opcional (ex: banana peel)...")
        self.entry_query.setMinimumHeight(50)
        row_dl.addWidget(self.entry_query, 1)

        btn_qty_minus = QPushButton("−")
        btn_qty_minus.setObjectName("btnStep")
        btn_qty_minus.setFixedSize(50, 50)
        btn_qty_minus.clicked.connect(lambda: self._step_qty(-5))
        row_dl.addWidget(btn_qty_minus)

        self.lbl_qty = QLabel(f"{self.qty_value}/busca")
        self.lbl_qty.setAlignment(Qt.AlignCenter)
        self.lbl_qty.setMinimumWidth(90)
        self.lbl_qty.setStyleSheet("font-size: 15px; font-weight: bold; color: #ffffff;")
        row_dl.addWidget(self.lbl_qty)

        btn_qty_plus = QPushButton("+")
        btn_qty_plus.setObjectName("btnStep")
        btn_qty_plus.setFixedSize(50, 50)
        btn_qty_plus.clicked.connect(lambda: self._step_qty(5))
        row_dl.addWidget(btn_qty_plus)

        self.btn_start_dl = QPushButton("Iniciar Download")
        self.btn_start_dl.setObjectName("btnPrimary")
        self.btn_start_dl.setMinimumHeight(50)
        self.btn_start_dl.clicked.connect(self.start_download)
        row_dl.addWidget(self.btn_start_dl)

        drawer_layout.addLayout(row_dl)

        # Linha de Fundo Real / rembg (para baixar imagens gerais e compor na foto da estante/esteira)
        row_bg = QHBoxLayout()
        row_bg.setSpacing(10)

        self.chk_any_bg = QCheckBox("Qualquer fundo (compor com rembg)")
        self.chk_any_bg.setStyleSheet("font-size: 14px; font-weight: bold; color: #e0e0e0;")
        self.chk_any_bg.setChecked(False)
        row_bg.addWidget(self.chk_any_bg)

        self.btn_pick_bg = QPushButton("🖼 Foto de Fundo...")
        self.btn_pick_bg.setObjectName("btnNeutral")
        self.btn_pick_bg.setMinimumHeight(42)
        self.btn_pick_bg.clicked.connect(self._choose_custom_bg)
        row_bg.addWidget(self.btn_pick_bg)

        self.lbl_bg_name = QLabel("")
        row_bg.addWidget(self.lbl_bg_name, 1)
        self._refresh_bg_label()

        self.btn_clear_bg = QPushButton("↺")
        self.btn_clear_bg.setObjectName("btnStep")
        self.btn_clear_bg.setFixedSize(40, 40)
        self.btn_clear_bg.setToolTip("Restaurar fundo padrão (20261213_172040.jpg)")
        self.btn_clear_bg.clicked.connect(self._clear_custom_bg)
        row_bg.addWidget(self.btn_clear_bg)

        drawer_layout.addLayout(row_bg)

        row_prog = QHBoxLayout()
        self.lbl_dl_status = QLabel("Pronto para baixar.")
        self.lbl_dl_status.setStyleSheet("color: #90caf9; font-size: 13px;")
        row_prog.addWidget(self.lbl_dl_status, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setFixedWidth(220)
        self.progress.setFixedHeight(14)
        row_prog.addWidget(self.progress)
        drawer_layout.addLayout(row_prog)

        root_layout.addWidget(self.drawer)

        # 3. Barra de Status da Imagem Atual + Botão de Classe Tappable
        info_bar = QHBoxLayout()
        info_bar.setSpacing(10)

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("font-size: 15px; font-weight: bold; color: #e0e0e0;")
        info_bar.addWidget(self.lbl_status)

        info_bar.addStretch()

        self.btn_swap_bg = QPushButton("✨ Trocar Fundo (rembg)")
        self.btn_swap_bg.setObjectName("btnNeutral")
        self.btn_swap_bg.setMinimumHeight(44)
        self.btn_swap_bg.setToolTip("Remove o fundo desta foto com rembg e aplica a foto de fundo escolhida")
        self.btn_swap_bg.clicked.connect(self.apply_rembg_to_current)
        info_bar.addWidget(self.btn_swap_bg)

        self.btn_class_pill = QPushButton("")
        self.btn_class_pill.setObjectName("classPill")
        self.btn_class_pill.setMinimumHeight(44)
        self.btn_class_pill.clicked.connect(self.toggle_class)
        info_bar.addWidget(self.btn_class_pill)

        root_layout.addLayout(info_bar)

        # 4. Card Principal com Swipe
        self.card = SwipeImageCard()
        self.card.swiped_right.connect(lambda: self.approve_current(with_label=True))
        self.card.swiped_left.connect(self.reject_current)
        root_layout.addWidget(self.card, 1)

        # 5. Controles Inferiores 100% Touch
        controls = QFrame()
        controls.setObjectName("controlsFrame")
        ctrl_layout = QVBoxLayout(controls)
        ctrl_layout.setContentsMargins(14, 12, 14, 12)
        ctrl_layout.setSpacing(12)

        # Linha do Threshold com botões -/+ grandes
        thresh_row = QHBoxLayout()
        thresh_row.setSpacing(10)

        lbl_th_title = QLabel("Contorno:")
        lbl_th_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #cccccc;")
        thresh_row.addWidget(lbl_th_title)

        btn_th_minus = QPushButton("−")
        btn_th_minus.setObjectName("btnStep")
        btn_th_minus.setFixedSize(52, 52)
        btn_th_minus.clicked.connect(lambda: self.slider_thresh.setValue(max(5, self.slider_thresh.value() - 3)))
        thresh_row.addWidget(btn_th_minus)

        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(5, 100)
        self.slider_thresh.setValue(25)
        self.slider_thresh.setMinimumHeight(46)
        self.slider_thresh.valueChanged.connect(self._on_thresh_change)
        thresh_row.addWidget(self.slider_thresh, 1)

        btn_th_plus = QPushButton("+")
        btn_th_plus.setObjectName("btnStep")
        btn_th_plus.setFixedSize(52, 52)
        btn_th_plus.clicked.connect(lambda: self.slider_thresh.setValue(min(100, self.slider_thresh.value() + 3)))
        thresh_row.addWidget(btn_th_plus)

        self.lbl_thresh = QLabel("25")
        self.lbl_thresh.setAlignment(Qt.AlignCenter)
        self.lbl_thresh.setFixedWidth(48)
        self.lbl_thresh.setStyleSheet("font-size: 18px; font-weight: bold; color: #ffffff;")
        thresh_row.addWidget(self.lbl_thresh)

        ctrl_layout.addLayout(thresh_row)

        # Linha dos Botões Principais (grandes, fáceis de tocar)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_reject = QPushButton("✕  Rejeitar")
        self.btn_reject.setObjectName("btnReject")
        self.btn_reject.setMinimumHeight(68)
        self.btn_reject.clicked.connect(self.reject_current)
        btn_row.addWidget(self.btn_reject, 2)

        self.btn_undo = QPushButton("↩  Desfazer")
        self.btn_undo.setObjectName("btnNeutral")
        self.btn_undo.setMinimumHeight(68)
        self.btn_undo.clicked.connect(self.undo_last)
        btn_row.addWidget(self.btn_undo, 1)

        self.btn_swap = QPushButton("⇄  Trocar Classe")
        self.btn_swap.setObjectName("btnPurple")
        self.btn_swap.setMinimumHeight(68)
        self.btn_swap.clicked.connect(self.toggle_class)
        btn_row.addWidget(self.btn_swap, 1)

        self.btn_no_label = QPushButton("Sem Rótulo")
        self.btn_no_label.setObjectName("btnOrange")
        self.btn_no_label.setMinimumHeight(68)
        self.btn_no_label.clicked.connect(lambda: self.approve_current(with_label=False))
        btn_row.addWidget(self.btn_no_label, 1)

        self.btn_approve = QPushButton("✓  Aprovar + Rotular")
        self.btn_approve.setObjectName("btnApprove")
        self.btn_approve.setMinimumHeight(68)
        self.btn_approve.clicked.connect(lambda: self.approve_current(with_label=True))
        btn_row.addWidget(self.btn_approve, 2)

        ctrl_layout.addLayout(btn_row)
        root_layout.addWidget(controls)

    def _apply_touch_styles(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #121212;
                color: #f5f5f5;
                font-family: "Segoe UI", sans-serif;
            }
            #balancePill {
                background-color: #1e2228;
                border: 1px solid #30363d;
                border-radius: 12px;
                padding: 10px 14px;
                font-size: 14px;
                font-weight: bold;
            }
            #drawerFrame, #controlsFrame {
                background-color: #1e1e1e;
                border: 1px solid #2e2e2e;
                border-radius: 14px;
            }
            QComboBox, QLineEdit {
                background-color: #2b2b2b;
                border: 1px solid #444444;
                border-radius: 10px;
                padding: 6px 12px;
                font-size: 15px;
                color: #ffffff;
            }
            QPushButton {
                border: none;
                border-radius: 12px;
                font-size: 16px;
                font-weight: bold;
                padding: 8px 14px;
                color: #ffffff;
            }
            QPushButton:disabled {
                opacity: 0.45;
            }
            #btnPrimary { background-color: #1565c0; }
            #btnPrimary:pressed { background-color: #0d47a1; }
            #btnBalance { background-color: #00695c; }
            #btnBalance:pressed { background-color: #004d40; }
            #btnStep { background-color: #37474f; font-size: 22px; }
            #btnStep:pressed { background-color: #263238; }
            #classPill {
                background-color: #3a2b00;
                border: 2px solid #ffd54f;
                color: #ffd54f;
                border-radius: 12px;
                padding: 6px 16px;
                font-size: 15px;
            }
            #btnReject { background-color: #c62828; font-size: 17px; }
            #btnReject:pressed { background-color: #8e0000; }
            #btnNeutral { background-color: #455a64; }
            #btnNeutral:pressed { background-color: #263238; }
            #btnPurple { background-color: #6a1b9a; }
            #btnPurple:pressed { background-color: #4a148c; }
            #btnOrange { background-color: #ef6c00; }
            #btnOrange:pressed { background-color: #e65100; }
            #btnApprove { background-color: #2e7d32; font-size: 17px; }
            #btnApprove:pressed { background-color: #1b5e20; }

            QSlider::groove:horizontal {
                height: 12px;
                background: #333333;
                border-radius: 6px;
            }
            QSlider::sub-page:horizontal {
                background: #42a5f5;
                border-radius: 6px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                border: 3px solid #42a5f5;
                width: 34px;
                height: 34px;
                margin: -13px 0;
                border-radius: 19px;
            }
        """)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Left), self, self.reject_current)
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self.approve_current(with_label=True))
        QShortcut(QKeySequence("z"), self, self.undo_last)
        QShortcut(QKeySequence("c"), self, self.toggle_class)
        QShortcut(QKeySequence("s"), self, lambda: self.approve_current(with_label=False))

    def _step_qty(self, delta: int):
        self.qty_value = max(5, min(50, self.qty_value + delta))
        self.lbl_qty.setText(f"{self.qty_value}/busca")

    def _update_balance_bar(self):
        stats = get_dataset_balance()
        org_m, org_t, org_s = stats["organico"]
        rec_m, rec_t, rec_s = stats["reciclavel"]
        org_sem = max(0, org_t - org_m)
        rec_sem = max(0, rec_t - rec_m)
        diff = org_m - rec_m
        if diff > 0:
            bal_txt = f"P/ igualar: +{diff} Garrafas"
            color = "#ffb74d"
        elif diff < 0:
            bal_txt = f"P/ igualar: +{-diff} Bananas"
            color = "#ffb74d"
        else:
            bal_txt = "Dataset equilibrado!"
            color = "#81c784"
        subs = get_subclass_counts()
        sub_org = (
            f"Inteira: {subs.get('banana_inteira', 0)} | "
            f"Madura: {subs.get('banana_madura', 0)} | "
            f"Casca: {subs.get('casca_banana', 0)}"
        )
        if subs.get("sem_clip_organico", 0) > 0:
            sub_org += f" | s/CLIP: {subs['sem_clip_organico']}"

        sub_rec = (
            f"Inteira: {subs.get('garrafa_inteira', 0)} | "
            f"Amassada: {subs.get('garrafa_amassada', 0)}"
        )
        if subs.get("sem_clip_reciclavel", 0) > 0:
            sub_rec += f" | s/CLIP: {subs['sem_clip_reciclavel']}"

        self.lbl_balance.setText(
            f"Bananas: {org_m} rot. ({org_sem} sem másc. | {org_s} fila) [{sub_org}]\n"
            f"Garrafas: {rec_m} rot. ({rec_sem} sem másc. | {rec_s} fila) [{sub_rec}]   •   {bal_txt}"
        )
        self.lbl_balance.setStyleSheet(f"color: {color};")

    def run_clip_audit(self):
        if self.clip_worker and self.clip_worker.isRunning():
            return
        self.btn_clip.setEnabled(False)
        self.btn_clip.setText("⏳ CLIP...")
        self.clip_worker = ClipAuditWorker()
        self.clip_worker.finished_ok.connect(self._on_clip_done)
        self.clip_worker.failed.connect(self._on_clip_error)
        self.clip_worker.start()

    def _on_clip_done(self, counts: dict):
        self.btn_clip.setEnabled(True)
        self.btn_clip.setText("🔍 CLIP Subclasses")
        self._update_balance_bar()
        resumo = "\n".join(f"• {k}: {v}" for k, v in sorted(counts.items()) if not k.startswith("sem_clip_"))
        n_dups = 0
        if CLIP_AUDIT_JSON.exists():
            try:
                audit = json.loads(CLIP_AUDIT_JSON.read_text(encoding="utf-8"))
                n_dups = len(audit.get("quase_duplicatas", []))
            except Exception:
                pass
        extra = f"\n\nQuase-duplicatas encontradas: {n_dups} pares (clique em '👯 Ver Repetidas' para revisar)." if n_dups else ""
        QMessageBox.information(
            self,
            "CLIP atualizado",
            f"Subclasses atualizadas no catalog.csv:\n\n{resumo or 'Nenhuma imagem encontrada.'}{extra}",
        )

    def open_clip_duplicates(self):
        if not CLIP_AUDIT_JSON.exists():
            QMessageBox.information(
                self,
                "Sem auditoria CLIP",
                "Clique primeiro em '🔍 CLIP Subclasses' para gerar a análise de quase-duplicatas.",
            )
            return
        try:
            audit = json.loads(CLIP_AUDIT_JSON.read_text(encoding="utf-8"))
            pairs = audit.get("quase_duplicatas", [])
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao ler auditoria CLIP", str(exc))
            return

        active_pairs = [
            p for p in pairs
            if (DATASET_DIR / p["img_a"]).exists() and (DATASET_DIR / p["img_b"]).exists()
        ]
        if not active_pairs:
            QMessageBox.information(
                self,
                "Sem repetidas",
                "Nenhuma quase-duplicata pendente no dataset atual.",
            )
            return

        dlg = DuplicatesDialog(active_pairs, self)
        dlg.exec()
        if dlg.removed_count > 0:
            generate_catalog(DATASET_DIR)
            self._update_balance_bar()

    def _on_clip_error(self, err: str):
        self.btn_clip.setEnabled(True)
        self.btn_clip.setText("🔍 CLIP Subclasses")
        QMessageBox.critical(self, "Erro ao executar CLIP", err)

    def start_balance_download(self):
        if self.download_worker and self.download_worker.isRunning():
            return
        stats = get_dataset_balance()
        org_m, _, _ = stats["organico"]
        rec_m, _, _ = stats["reciclavel"]
        diff = org_m - rec_m
        if diff == 0:
            QMessageBox.information(self, "Equilibrado", f"O dataset já está equilibrado ({org_m} vs {rec_m} máscaras).")
            return
        if diff > 0:
            self.combo_target.setCurrentText("Só Garrafas")
            faltam = diff
        else:
            self.combo_target.setCurrentText("Só Bananas")
            faltam = -diff
        self.entry_query.clear()
        self.qty_value = max(5, min(25, (faltam // 4) + 4))
        self.lbl_qty.setText(f"{self.qty_value}/busca")
        self.drawer.setVisible(True)
        self.btn_toggle_dl.setChecked(True)
        self.start_download()

    def _on_target_changed(self, text: str):
        if TARGET_MAP.get(text) == "garrafas_amassadas":
            self.chk_any_bg.setChecked(True)

    def _refresh_bg_label(self):
        if self.custom_bg_path is not None and self.custom_bg_path.exists():
            is_default = self.custom_bg_path.resolve() == DEFAULT_BG_PATH.resolve()
            suffix = " (padrão)" if is_default else ""
            self.lbl_bg_name.setText(f"Fundo: {self.custom_bg_path.name}{suffix}")
            self.lbl_bg_name.setStyleSheet("color: #81c784; font-size: 13px; font-weight: bold;")
        else:
            self.lbl_bg_name.setText("Fundo: padrão escuro natural")
            self.lbl_bg_name.setStyleSheet("color: #b0bec5; font-size: 13px;")

    def _choose_custom_bg(self):
        start_dir = DEFAULT_BG_PATH.parent if DEFAULT_BG_PATH.parent.exists() else Path.cwd()
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Escolher foto real de fundo (estante / esteira)",
            str(start_dir),
            "Imagens (*.jpg *.jpeg *.png *.webp)",
        )
        if fname:
            self.custom_bg_path = Path(fname)
            self._refresh_bg_label()
            self.chk_any_bg.setChecked(True)

    def _clear_custom_bg(self):
        self.custom_bg_path = DEFAULT_BG_PATH if DEFAULT_BG_PATH.exists() else None
        self._refresh_bg_label()

    def apply_rembg_to_current(self):
        if not self.queue or self.current_img_bgr is None:
            return
        if self.rembg_worker and self.rembg_worker.isRunning():
            return
        if not HAS_REMBG:
            QMessageBox.warning(
                self,
                "rembg não instalado",
                "Instale o rembg no .venv para usar troca de fundo automática:\n.venv/bin/pip install rembg",
            )
            return
        img_path, _ = self.queue[0]
        self.btn_swap_bg.setEnabled(False)
        self.lbl_status.setText(f"⏳ Removendo fundo (isnet-general-use) em {img_path.name}...")
        self.rembg_worker = RembgWorker(img_path, self.custom_bg_path)
        self.rembg_worker.finished_ok.connect(self._on_rembg_done)
        self.rembg_worker.failed.connect(self._on_rembg_error)
        self.rembg_worker.start()

    def _on_rembg_done(self, img_path: Path, ok: bool):
        self.btn_swap_bg.setEnabled(True)
        if not self.queue or self.queue[0][0] != img_path:
            return
        if ok:
            self.current_img_bgr = cv2.imread(str(img_path))
            self.lbl_status.setText(f"Restantes: {len(self.queue)}   •   {img_path.name} (fundo composto)")
            self._update_preview()
        else:
            self.lbl_status.setText(f"Restantes: {len(self.queue)}   •   {img_path.name}")
            QMessageBox.warning(self, "Falha no rembg", "Não foi possível isolar o objeto nesta imagem.")

    def _on_rembg_error(self, err: str):
        self.btn_swap_bg.setEnabled(True)
        QMessageBox.critical(self, "Erro no rembg", err)

    def start_download(self):
        if self.download_worker and self.download_worker.isRunning():
            return
        target = TARGET_MAP[self.combo_target.currentText()]
        custom_q = self.entry_query.text().strip()
        allow_any_bg = self.chk_any_bg.isChecked()
        bg_for_download = self.custom_bg_path if allow_any_bg else None

        if allow_any_bg and not HAS_REMBG:
            QMessageBox.warning(
                self,
                "rembg não disponível",
                "O modo 'Qualquer fundo' depende do rembg para remover o fundo original.\n"
                "As imagens serão baixadas sem troca de fundo até o rembg ser instalado.",
            )

        self.btn_start_dl.setEnabled(False)
        self.btn_balance.setEnabled(False)
        self.progress.setVisible(True)
        self.lbl_dl_status.setText(f"Iniciando download ({self.combo_target.currentText()})...")

        self.download_worker = DownloadWorker(
            target,
            custom_q,
            self.qty_value,
            allow_any_bg=allow_any_bg,
            custom_bg_path=bg_for_download,
        )
        self.download_worker.progress.connect(self.lbl_dl_status.setText)
        self.download_worker.finished_ok.connect(self._on_download_done)
        self.download_worker.failed.connect(self._on_download_error)
        self.download_worker.start()

    def _on_download_done(self, org_kept: int, rec_kept: int):
        self.progress.setVisible(False)
        self.btn_start_dl.setEnabled(True)
        self.btn_balance.setEnabled(True)
        self.lbl_dl_status.setText(f"✓ +{org_kept} Bananas, +{rec_kept} Garrafas prontas para triagem.")
        self._load_queue()
        self._update_balance_bar()
        if self.current_img_bgr is None and self.queue:
            self._show_current()
        elif self.queue:
            img_path, _ = self.queue[0]
            self.lbl_status.setText(f"Restantes: {len(self.queue)}   •   {img_path.name}")

    def _on_download_error(self, err: str):
        self.progress.setVisible(False)
        self.btn_start_dl.setEnabled(True)
        self.btn_balance.setEnabled(True)
        self.lbl_dl_status.setText("✕ Erro no download.")
        QMessageBox.critical(self, "Erro ao baixar", err)

    def _on_thresh_change(self, val: int):
        self.lbl_thresh.setText(str(val))
        if self.current_img_bgr is not None:
            self._update_preview()

    def _show_current(self):
        if not self.queue:
            self._show_empty()
            return

        img_path, cls_name = self.queue[0]
        self.current_img_bgr = cv2.imread(str(img_path))
        if self.current_img_bgr is None:
            self.queue.pop(0)
            self._show_current()
            return

        label = CLASS_TO_LABEL[cls_name]
        self.lbl_status.setText(f"Restantes: {len(self.queue)}   •   {img_path.name}")
        self.btn_class_pill.setText(f"{cls_name.upper()} ({label})  ⇄")
        self._update_preview()

    def _update_preview(self):
        if self.current_img_bgr is None:
            return
        mask_rembg_path = None
        if self.queue:
            p_cur = self.queue[0][0]
            cand = p_cur.with_name(f"{p_cur.stem}.rembg_mask.png")
            if cand.exists():
                mask_rembg_path = cand

        if mask_rembg_path is not None:
            rmask = cv2.imread(str(mask_rembg_path), cv2.IMREAD_GRAYSCALE)
            if rmask is not None and rmask.shape[:2] == self.current_img_bgr.shape[:2]:
                thresh = self.slider_thresh.value()
                alpha_cut = int(np.clip(thresh * 2.4, 5, 250))
                _, rmask_bin = cv2.threshold(rmask, alpha_cut, 255, cv2.THRESH_BINARY)

                # Ajuste fino morfológico para o slider responder bem tanto em máscaras suaves quanto binárias antigas
                delta = (thresh - 25) // 8
                if delta != 0:
                    k = abs(delta) * 2 + 1
                    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                    if delta > 0:
                        rmask_bin = cv2.erode(rmask_bin, kern, iterations=1)
                    else:
                        rmask_bin = cv2.dilate(rmask_bin, kern, iterations=1)

                contours, _ = cv2.findContours(rmask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    eps = 0.003 * cv2.arcLength(largest, True)
                    approx = cv2.approxPolyDP(largest, eps, True)
                    self.current_points = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]
                    clean_mask = np.zeros_like(rmask_bin)
                    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
                    self.current_mask = clean_mask
                else:
                    self.current_points, self.current_mask = extract_auto_polygon(
                        self.current_img_bgr, thresh
                    )
            else:
                self.current_points, self.current_mask = extract_auto_polygon(
                    self.current_img_bgr, self.slider_thresh.value()
                )
        else:
            thresh = self.slider_thresh.value()
            self.current_points, self.current_mask = extract_auto_polygon(self.current_img_bgr, thresh)

        vis = self.current_img_bgr.copy()
        if self.current_points:
            pts_np = np.array(self.current_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts_np], isClosed=True, color=(0, 255, 0), thickness=3)

        self.card.set_image_bgr(vis)

    def _show_empty(self):
        self.current_img_bgr = None
        _, unlabeled = export_unlabeled_list()
        total_unlabeled = len(unlabeled["organico"]) + len(unlabeled["reciclavel"])
        self.card._empty_text = (
            "Nenhuma imagem na fila!\n\n"
            f"Lista de não rotuladas salva em:\n{UNLABELED_LIST_FILE} ({total_unlabeled} fotos)\n\n"
            "Toque em '⬇ Baixar' ou '⚖ Equilibrar' acima para buscar mais."
        )
        self.card.set_image_bgr(None)
        self.lbl_status.setText("Restantes: 0")
        self.btn_class_pill.setText("Sem classe")
        generate_catalog(DATASET_DIR)

    def open_labelme(self):
        export_unlabeled_list()
        venv_labelme = Path(sys.executable).parent / "labelme"
        labelme_bin = str(venv_labelme) if venv_labelme.exists() else shutil.which("labelme")
        if not labelme_bin:
            QMessageBox.warning(
                self,
                "Labelme não encontrado",
                "Não encontrei o executável 'labelme' no .venv nem no PATH.\n"
                f"Você pode abrir manualmente a pasta {DATASET_DIR} usando {UNLABELED_LIST_FILE}.",
            )
            return
        try:
            subprocess.Popen([labelme_bin, str(DATASET_DIR)], start_new_session=True)
        except Exception as exc:
            QMessageBox.critical(self, "Erro ao abrir Labelme", str(exc))

    def deduplicate_now(self):
        removed = deduplicate_all(DATASET_DIR, STAGING_DIR)
        self.queue.clear()
        self._load_queue()
        self._update_balance_bar()
        if self.queue:
            self._show_current()
        else:
            self._show_empty()
        QMessageBox.information(
            self,
            "Limpeza concluída",
            f"{removed} foto(s) repetida(s) removida(s) e bloqueada(s) contra novos downloads.",
        )

    def toggle_class(self):
        if not self.queue:
            return
        img_path, cls_name = self.queue[0]
        new_cls = "reciclavel" if cls_name == "organico" else "organico"
        self.queue[0] = (img_path, new_cls)
        label = CLASS_TO_LABEL[new_cls]
        self.btn_class_pill.setText(f"{new_cls.upper()} ({label})  ⇄")

    def approve_current(self, with_label: bool = True):
        if not self.queue or self.current_img_bgr is None:
            return

        img_path, cls_name = self.queue.pop(0)
        dst_dir = DATASET_DIR / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        mask_dir = MASKS_DIR / cls_name
        mask_dir.mkdir(parents=True, exist_ok=True)

        next_idx = get_next_index(dst_dir)
        new_stem = f"{next_idx:06d}"
        dst_img = dst_dir / f"{new_stem}.jpg"

        cv2.imwrite(str(dst_img), self.current_img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = self.current_img_bgr.shape[:2]

        created_files = [dst_img]
        if with_label and self.current_points:
            dst_json = dst_dir / f"{new_stem}.json"
            save_labelme_json(
                dst_json, dst_img.name, CLASS_TO_LABEL[cls_name], self.current_points, h, w
            )
            created_files.append(dst_json)

            if self.current_mask is not None:
                dst_mask = mask_dir / f"{new_stem}.png"
                cv2.imwrite(str(dst_mask), self.current_mask)
                created_files.append(dst_mask)

        backup_path = STAGING_DIR / f".undo_{img_path.name}"
        shutil.move(str(img_path), str(backup_path))
        img_path.with_name(f"{img_path.stem}.rembg_mask.png").unlink(missing_ok=True)

        self.history.append({
            "action": "approve",
            "src": img_path,
            "backup": backup_path,
            "cls": cls_name,
            "created": created_files,
        })
        if not with_label:
            export_unlabeled_list()
        self._update_balance_bar()
        self._show_current()

    def reject_current(self):
        if not self.queue or self.current_img_bgr is None:
            return

        img_path, cls_name = self.queue.pop(0)
        h = compute_dhash(self.current_img_bgr)
        md5 = compute_md5(img_path)
        record_rejected_hash(STAGING_DIR, h, md5)

        backup_path = STAGING_DIR / f".undo_{img_path.name}"
        shutil.move(str(img_path), str(backup_path))
        img_path.with_name(f"{img_path.stem}.rembg_mask.png").unlink(missing_ok=True)

        self.history.append({
            "action": "reject",
            "src": img_path,
            "backup": backup_path,
            "cls": cls_name,
        })
        self._update_balance_bar()
        self._show_current()

    def undo_last(self):
        if not self.history:
            QMessageBox.information(self, "Desfazer", "Nenhuma ação para desfazer.")
            return

        last = self.history.pop()
        if last["backup"].exists():
            shutil.move(str(last["backup"]), str(last["src"]))
        if last["action"] == "approve":
            for f in last["created"]:
                f.unlink(missing_ok=True)

        self.queue.insert(0, (last["src"], last["cls"]))
        self._update_balance_bar()
        self._show_current()


def main():
    app = QApplication(sys.argv)
    win = TinderRotuladorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
