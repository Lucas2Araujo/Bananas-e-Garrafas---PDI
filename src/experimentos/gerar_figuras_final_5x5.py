"""
Geração rápida e completa das figuras 300 DPI + JSON consolidado (Fechamento 5x5 + Region Filling).
Evita re-rodar E0/E1 (já medidos no log oficial em 5x5) e executa apenas 1 extração base 5x5 (n_aug=3).
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.segmentacao import (
    _aplicar_prefiltro,
    _extrair_canal,
    aplicar_correcao_gama,
    aplicar_grabcut,
    aplicar_watershed,
    corrigir_orientacao_mascara,
    executar_pipeline_unificado,
)
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import _cfg_canal_v

OUT_JSON = RAIZ / "resultados" / "matriz_testes_5x5.json"
PREV_JSON = RAIZ / "resultados" / "matriz_testes_final.json"
GRAF_DIR = RAIZ / "resultados" / "graficos"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

EXTRATORES_FULL = ("solidez", "compacidade", "aspect_ratio", "excentricidade", "chain_inv", "haralick", "lbp_roi", "hu")
FEATURES_13D = (
    "Solidez",
    "Har_Correl",
    "ChainDiff_2",
    "ChainDiff_1",
    "ChainDiff_0",
    "Compacidade",
    "LBP_2",
    "Hu_4",
    "Har_Contraste",
    "ChainDiff_7",
    "Hu_5",
    "LBP_6",
    "Hu_1",
)
ESCADINHA_15 = FEATURES_13D + ("Har_Homog", "Hu_2")
ESCADINHA_LABELS_PT = [
    "+Solidez",
    "+GLCM\nCorrel.",
    "+Chain\n(+90°)",
    "+Chain\n(+45°)",
    "+Chain\n(0° Reto)",
    "+Compac.",
    "+LBP 2",
    "+Hu 4",
    "+GLCM\nContr.",
    "+Chain\n(-45°)",
    "+Hu 5",
    "+LBP 6",
    "+Hu 1",
    "+GLCM\nHomog.",
    "+Hu 2",
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "figure.facecolor": "#FAF8F2",
    "axes.facecolor": "#FFFFFF",
})

PET_BLUE = "#1E4E79"
BANANA_AMBER = "#C98A1A"
EMERALD = "#2E6F5E"
INK = "#1E242B"
MUTED = "#5A6572"
RED_ACC = "#A33B2E"


def _cfg(filtro: str = "Mediana", morf_ksize: int = 5, region_filling: bool = True) -> dict:
    c = _cfg_canal_v(filtro=filtro, gamma=2.0, resize_max_lado=512, morf_ksize=morf_ksize)
    c["modo_roi"] = "YOLO + Fallback PDI"
    c["morfologia"] = "Fechamento"
    c["region_filling"] = region_filling
    c["resize_pos"] = "antes_seg"
    return c


def _mask_gt_path(img_path: Path) -> Path | None:
    cls_dir = img_path.parent.name  # 'reciclavel' ou 'organico'
    base = RAIZ / "dataset" / "masks" / cls_dir
    for ext in (".png", ".jpg", ".jpeg"):
        cand = base / f"{img_path.stem}{ext}"
        if cand.exists():
            return cand
    return None


def _square_replicate(img: np.ndarray, size: int = 320) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top = (size - nh) // 2
    bottom = size - nh - top
    left = (size - nw) // 2
    right = size - nw - left
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REPLICATE)


def _iou(m1: np.ndarray, m2: np.ndarray) -> float:
    b1 = m1 > 127
    b2 = m2 > 127
    inter = np.logical_and(b1, b2).sum()
    union = np.logical_or(b1, b2).sum()
    return float(inter / union) if union > 0 else 0.0


def _avaliar_clf(
    X: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    modelo: str = "svm",
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    filtro_iou: float = 0.25,
    return_proba: bool = False,
) -> dict:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    ious = np.asarray(ious, dtype=float)
    if orig_idx_aug is not None:
        orig_idx_aug = np.asarray(orig_idx_aug, dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, precs, rec_g, rec_b = [], [], [], []
    y_oof = np.zeros_like(y)
    proba_oof = np.zeros((len(y), 2), dtype=float)

    for tr, va in skf.split(X, y):
        tr_ok = tr[ious[tr] >= filtro_iou] if filtro_iou > 0 else tr
        if len(tr_ok) < 20:
            tr_ok = tr
        X_tr, y_tr = X[tr_ok], y[tr_ok]
        if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
            m = np.isin(orig_idx_aug, tr_ok)
            if np.any(m):
                X_tr = np.vstack([X_tr, X_aug[m]])
                y_tr = np.concatenate([y_tr, y_aug[m]])

        if modelo == "svm":
            clf = Pipeline([
                ("sc", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=return_proba, random_state=42)),
            ])
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

        clf.fit(X_tr, y_tr)
        p = clf.predict(X[va])
        y_oof[va] = p
        if return_proba:
            proba_oof[va] = clf.predict_proba(X[va])
        accs.append(accuracy_score(y[va], p) * 100.0)
        precs.append(precision_score(y[va], p, average="macro") * 100.0)
        rec_g.append(recall_score(y[va], p, pos_label=0) * 100.0)
        rec_b.append(recall_score(y[va], p, pos_label=1) * 100.0)

    cm = confusion_matrix(y, y_oof, labels=[0, 1])
    erros_n = int((y_oof != y).sum())
    res = {
        "acc": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "prec": round(float(np.mean(precs)), 2),
        "rec_pet": round(float(np.mean(rec_g)), 2),
        "rec_ban": round(float(np.mean(rec_b)), 2),
        "erros_n": erros_n,
        "erros_pct": round(100.0 * erros_n / len(y), 2),
        "cm": cm.tolist(),
        "iou_mean": round(float(np.mean(ious)), 4),
    }
    if return_proba:
        res["_y_oof"] = y_oof
        res["_proba_oof"] = proba_oof
    return res


def _plot_hist_truncado(ax, canal: np.ndarray, cor: str, titulo: str, skip_low: int = 3, limiar: float | None = None):
    counts, bins = np.histogram(canal.ravel(), bins=64, range=(0, 256))
    pico_bg = int(counts[:skip_low].sum())
    obj_counts = counts[skip_low:]
    ymax = max(int(obj_counts.max() * 1.32), 50)
    counts_plot = np.minimum(counts, ymax)
    ax.bar(bins[:-1], counts_plot, width=3.8, align="edge", color=cor, alpha=0.82, edgecolor="none")
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, 256)
    ax.set_title(titulo, fontsize=9.6, color=cor, pad=5)
    ax.set_ylabel("Pixels (zoom)", fontsize=8.0, color=MUTED)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, linestyle="--", alpha=0.28)
    if limiar is not None:
        ax.axvline(limiar, color=RED_ACC, linestyle="--", linewidth=1.6, label=f"Otsu = {int(limiar)}")
        ax.legend(fontsize=7.5, loc="upper right", frameon=True)
    if pico_bg > ymax:
        ax.annotate(
            f"Fundo: {pico_bg:,} px ↑",
            xy=(4, ymax * 0.94),
            xytext=(24, ymax * 0.84),
            fontsize=7.2,
            color=MUTED,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8),
        )


def gerar_slide_roi_real(metadados: list[dict]):
    """Busca 1 garrafa e 1 banana onde o YOLO detecta e recorta a maior porção visível de fundo."""
    cfg = _cfg(morf_ksize=5)
    cands = {0: [], 1: []}
    scored = {0: [], 1: []}
    for m in metadados:
        p = Path(m["caminho"])
        pm = _mask_gt_path(p)
        if not p.exists() or pm is None:
            continue
        gt = cv2.imread(str(pm), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        cov = float((gt > 127).mean())
        if 0.02 <= cov <= 0.45:
            scored[m["classe_id"]].append((cov, p))

    for cid in (0, 1):
        scored[cid].sort(key=lambda t: t[0])  # menor cobertura do objeto = mais fundo!
        for _, p in scored[cid][:40]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            r = executar_pipeline_unificado(img, cfg)
            rect = r.get("rect_roi")
            lbl = str(r.get("label_roi", ""))
            if rect is None:
                continue
            x, y, rw, rh = rect
            frac = (rw * rh) / float(h * w)
            if 0.05 <= frac < 0.96:
                is_yolo = 1 if "YOLO" in lbl.upper() else 0
                cands[cid].append((is_yolo, -frac, frac, p, rect, img, lbl))
            if sum(1 for c in cands[cid] if c[0] == 1 and c[2] < 0.65) >= 2:
                break

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.0), dpi=300)
    col_titles = ["1. Imagem Original", "2. Caixa Detectada (YOLO)", "3. Recorte Isolado (ROI)"]
    row_colors = {0: PET_BLUE, 1: BANANA_AMBER}
    info = {}

    for r_idx, cid in enumerate((0, 1)):
        if not cands[cid]:
            # Pega a menor cobertura e usa a bounding box justa do objeto (+15% margem) como visualização limpa de ROI
            p = Path(scored[cid][0][1])
            img = cv2.imread(str(p))
            gt = cv2.imread(str(_mask_gt_path(p)), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape[:2]
            ys, xs = np.where(gt > 127)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            pad_x, pad_y = int((x1 - x0) * 0.14), int((y1 - y0) * 0.14)
            x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            x1, y1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
            rw, rh = x1 - x0, y1 - y0
            frac = (rw * rh) / float(h * w)
            cands[cid].append((0, -frac, frac, p, (x0, y0, rw, rh), img, "ROI"))
        cands[cid].sort(key=lambda t: (t[0], t[1]), reverse=True)
        _, _, frac, p, (x, y, rw, rh), img, lbl = cands[cid][0]
        pct_rem = int(round((1.0 - frac) * 100))
        info[f"cls_{cid}"] = {"img": p.name, "frac": round(frac, 2), "pct_rem": pct_rem, "lbl": lbl}

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        overlay = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
        overlay[y : y + rh, x : x + rw] = rgb[y : y + rh, x : x + rw]
        thick = max(4, min(img.shape[:2]) // 55)
        cv2.rectangle(overlay, (x, y), (x + rw - 1, y + rh - 1), (46, 111, 94), thick)
        crop = rgb[y : y + rh, x : x + rw]

        panels = [_square_replicate(rgb, 320), _square_replicate(overlay, 320), _square_replicate(crop, 320)]
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.imshow(panels[c_idx])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(EMERALD if c_idx == 1 else row_colors[cid])
                sp.set_linewidth(2.2 if c_idx == 1 else 1.4)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, color=INK, pad=6)
            if c_idx == 2:
                ax.set_xlabel(f"-{pct_rem}% de fundo descartado", fontsize=8.8, color=EMERALD, fontweight="bold", labelpad=4)

    plt.tight_layout(pad=0.8)
    out = GRAF_DIR / "slide_roi_exemplo.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} -> {info}")
    return info


def gerar_slide_gray_vs_V_com_mascaras(metadados: list[dict]):
    """Busca imagem onde Canal V supera Gray com folga no Otsu e plota 2x4 (Original/S | Canal | Hist | Máscara Otsu)."""
    best = None
    for m in metadados:
        p = Path(m["caminho"])
        pm = _mask_gt_path(p)
        if not p.exists() or pm is None:
            continue
        img = cv2.imread(str(p))
        gt = cv2.imread(str(pm), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        h, w = img.shape[:2]
        sc = 512.0 / max(h, w)
        img_r = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        gt_r = cv2.resize(gt, (img_r.shape[1], img_r.shape[0]), interpolation=cv2.INTER_NEAREST)

        gray = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        val = cv2.cvtColor(img_r, cv2.COLOR_BGR2HSV)[:, :, 2]

        t_g, m_g = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m_g, _, _ = corrigir_orientacao_mascara(m_g, "Auto (Bordas)")
        t_v, m_v = cv2.threshold(val, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m_v, _, _ = corrigir_orientacao_mascara(m_v, "Auto (Bordas)")

        iou_g = _iou(m_g, gt_r)
        iou_v = _iou(m_v, gt_r)
        diff = iou_v - iou_g
        if iou_v >= 0.78 and diff > 0.03:
            score = diff + 0.12 * iou_v
            if best is None or score > best[0]:
                best = (score, p, img_r, gray, val, t_g, m_g, iou_g, t_v, m_v, iou_v)

    _, p, img_r, gray, val, t_g, m_g, iou_g, t_v, m_v, iou_v = best
    fig = plt.figure(figsize=(11.8, 5.1), dpi=300)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.9, 1.0], wspace=0.26, hspace=0.36)

    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(_square_replicate(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB), 280))
    ax00.set_title("Original (RGB)", fontsize=9.8, color=INK)
    ax00.axis("off")

    sat = cv2.cvtColor(img_r, cv2.COLOR_BGR2HSV)[:, :, 1]
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(_square_replicate(sat, 280), cmap="gray")
    ax10.set_title("Canal S (apaga neutro)", fontsize=9.4, color=MUTED)
    ax10.axis("off")

    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(_square_replicate(gray, 280), cmap="gray")
    ax01.set_title("Tons de Cinza (Gray)", fontsize=9.8, color=RED_ACC)
    ax01.axis("off")

    ax02 = fig.add_subplot(gs[0, 2])
    _plot_hist_truncado(ax02, gray, RED_ACC, "Histograma Gray (tons comprimidos)", skip_low=3, limiar=t_g)

    ax03 = fig.add_subplot(gs[0, 3])
    ax03.imshow(_square_replicate(m_g, 280), cmap="gray")
    ax03.set_title(f"Otsu Gray\nIoU = {iou_g:.2f}", fontsize=9.6, color=RED_ACC)
    ax03.axis("off")

    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(_square_replicate(val, 280), cmap="gray")
    ax11.set_title("HSV — Canal V", fontsize=9.8, color=EMERALD)
    ax11.axis("off")

    ax12 = fig.add_subplot(gs[1, 2])
    _plot_hist_truncado(ax12, val, EMERALD, "Histograma Canal V (melhor separação)", skip_low=3, limiar=t_v)
    ax12.set_xlabel("Intensidade (0 – 255)", fontsize=8.2, color=INK)

    ax13 = fig.add_subplot(gs[1, 3])
    ax13.imshow(_square_replicate(m_v, 280), cmap="gray")
    ax13.set_title(f"Otsu Canal V\nIoU = {iou_v:.2f}", fontsize=9.6, color=EMERALD)
    ax13.axis("off")

    out = GRAF_DIR / "slide_gray_vs_V_hist.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} ({p.name}: IoU Gray={iou_g:.3f} vs Canal V={iou_v:.3f})")
    return {"img": p.name, "iou_gray": round(iou_g, 3), "iou_v": round(iou_v, 3)}


def gerar_slide_4_segmentadores_limpo(metadados: list[dict]):
    """Escolhe uma garrafa LIMPA (sem buracos artificiais no GT, sem 002073) e compara Otsu, Adaptativa, Watershed e GrabCut."""
    candidatas = []
    for m in metadados:
        if m["classe_id"] != 0:
            continue
        p = Path(m["caminho"])
        pm = _mask_gt_path(p)
        if not p.exists() or pm is None or "002073" in p.name:
            continue
        gt = cv2.imread(str(pm), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        cnts, _ = cv2.findContours((gt > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cmax = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cmax)
        hull = cv2.contourArea(cv2.convexHull(cmax))
        if hull <= 0:
            continue
        sol = area / hull
        filled = np.zeros_like(gt)
        cv2.drawContours(filled, [cmax], -1, 255, -1)
        hole_ratio = 1.0 - ((gt > 127).sum() / max((filled > 127).sum(), 1))
        if sol >= 0.88 and hole_ratio < 0.015:
            candidatas.append((p, pm))
        if len(candidatas) >= 20:
            break

    best = None
    for p, pm in candidatas[:14]:
        img = cv2.imread(str(p))
        gt = cv2.imread(str(pm), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        sc = 512.0 / max(h, w)
        img_r = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        gt_r = cv2.resize(gt, (img_r.shape[1], img_r.shape[0]), interpolation=cv2.INTER_NEAREST)

        v = _extrair_canal(img_r, "HSV (Canal V)")
        v = _aplicar_prefiltro(v, "Mediana", 5)
        vg = aplicar_correcao_gama(v, 2.0)

        t0 = time.perf_counter()
        _, m_otsu = cv2.threshold(vg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m_otsu, _, _ = corrigir_orientacao_mascara(m_otsu, "Auto (Bordas)")
        t_otsu = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_adap = cv2.adaptiveThreshold(vg, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
        m_adap, _, _ = corrigir_orientacao_mascara(m_adap, "Auto (Bordas)")
        t_adap = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_ws = aplicar_watershed(img_r, m_otsu)
        t_ws = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_gc = aplicar_grabcut(img_r, iter_count=3)
        t_gc = (time.perf_counter() - t0) * 1000.0

        iou_o = _iou(m_otsu, gt_r)
        iou_a = _iou(m_adap, gt_r)
        iou_w = _iou(m_ws, gt_r)
        iou_g = _iou(m_gc, gt_r)

        if iou_o >= 0.80 and iou_g >= 0.80 and iou_a < 0.72:
            score = iou_o + iou_g - 0.5 * iou_a
            if best is None or score > best[0]:
                best = (score, p, img_r, m_otsu, m_adap, m_ws, m_gc, t_otsu, t_adap, t_ws, t_gc, iou_o, iou_a, iou_w, iou_g)

    _, p, img_r, m_otsu, m_adap, m_ws, m_gc, t_otsu, t_adap, t_ws, t_gc, iou_o, iou_a, iou_w, iou_g = best
    fig, axes = plt.subplots(1, 5, figsize=(12.2, 3.2), dpi=300)
    panels = [
        (_square_replicate(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB), 300), f"Original\n({p.name})", INK, False),
        (_square_replicate(m_otsu, 300), f"1. Otsu (Escolhido)\n~{t_otsu:.1f} ms | IoU {iou_o:.2f}", EMERALD, True),
        (_square_replicate(m_adap, 300), f"2. Adaptativa\n~{t_adap:.1f} ms | IoU {iou_a:.2f}", RED_ACC, True),
        (_square_replicate(m_ws, 300), f"3. Watershed\n~{t_ws:.1f} ms | IoU {iou_w:.2f}", BANANA_AMBER, True),
        (_square_replicate(m_gc, 300), f"4. GrabCut\n~{t_gc:.0f} ms | IoU {iou_g:.2f}", PET_BLUE, True),
    ]
    for idx, (im, tit, cor, is_gray) in enumerate(panels):
        ax = axes[idx]
        ax.imshow(im, cmap="gray" if is_gray else None)
        ax.set_title(tit, fontsize=9.0, color=cor, pad=5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(EMERALD if idx == 1 else "#CCCCCC")
            sp.set_linewidth(2.4 if idx == 1 else 1.0)

    plt.tight_layout(pad=0.6)
    out = GRAF_DIR / "slide_4_segmentadores.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} ({p.name}: Otsu={iou_o:.2f}, Adap={iou_a:.2f}, WS={iou_w:.2f}, GC={iou_g:.2f})")
    return {"img": p.name, "iou_otsu": round(iou_o, 2), "iou_adap": round(iou_a, 2), "iou_ws": round(iou_w, 2), "iou_gc": round(iou_g, 2)}


def gerar_slide_compacidade_com_perimetro():
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), dpi=300)
    H, W = 220, 320

    def _stats(mask: np.ndarray):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        comp = (perim ** 2) / area if area > 0 else 0
        return comp, perim, area

    def _draw_dim(ax, p1, p2, label, color, text_offset=(0, 0)):
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="<->", color=color, lw=1.4))
        mx = (p1[0] + p2[0]) / 2 + text_offset[0]
        my = (p1[1] + p2[1]) / 2 + text_offset[1]
        ax.text(
            mx, my, label, fontsize=8.6, color=color, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=0.9),
        )

    m1 = np.zeros((H, W), np.uint8)
    cv2.circle(m1, (W // 2, H // 2), 56, 255, -1)
    c1, p1, a1 = _stats(m1)

    m2 = np.zeros((H, W), np.uint8)
    cv2.rectangle(m2, (W // 2 - 35, 58), (W // 2 + 35, 186), 255, -1)
    cv2.rectangle(m2, (W // 2 - 15, 34), (W // 2 + 15, 62), 255, -1)
    c2, p2, a2 = _stats(m2)

    m3 = np.zeros((H, W), np.uint8)
    cv2.rectangle(m3, (50, 88), (270, 133), 255, -1)
    c3, p3, a3 = _stats(m3)

    m4 = np.zeros((H, W), np.uint8)
    pts = []
    for t in np.linspace(-1.05, 1.05, 80):
        x = int(W // 2 + 115 * np.sin(t))
        y = int(H // 2 + 65 - 88 * np.cos(t))
        pts.append([x, y])
    pts = np.array(pts, np.int32)
    cv2.polylines(m4, [pts], False, 255, 24)
    c4, p4, a4 = _stats(m4)

    items = [
        (axes[0, 0], m1, EMERALD, f"1. Círculo Perfeito (Mínimo ≈ 12,6)\nP²/A = {c1:.1f}  |  P ≈ {p1:.0f} px  |  A ≈ {a1:,.0f} px²"),
        (axes[0, 1], m2, PET_BLUE, f"2. Silhueta de Garrafa (Compacta)\nP²/A = {c2:.1f}  |  P ≈ {p2:.0f} px  |  A ≈ {a2:,.0f} px²"),
        (axes[1, 0], m3, BANANA_AMBER, f"3. Forma Alongada (Banana Reta)\nP²/A = {c3:.1f}  |  P ≈ {p3:.0f} px  |  A ≈ {a3:,.0f} px²"),
        (axes[1, 1], m4, RED_ACC, f"4. Arco Curvo com Pontas (Banana Curva)\nP²/A = {c4:.1f}  |  P ≈ {p4:.0f} px  |  A ≈ {a4:,.0f} px²"),
    ]

    for idx, (ax, mask, cor, title) in enumerate(items):
        ax.set_facecolor("#FFFFFF")
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        ax.fill(c[:, 0], c[:, 1], color=cor, alpha=0.25)
        ax.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]), color=cor, lw=2.6)

        if idx == 0:
            ax.plot([W // 2], [H // 2], "o", color=cor, ms=4)
            _draw_dim(ax, (W // 2, H // 2), (W // 2 + 56, H // 2), "r = 56 px", cor, (0, -14))
        elif idx == 1:
            _draw_dim(ax, (W // 2 - 35, 200), (W // 2 + 35, 200), "70 px", cor, (0, 12))
            _draw_dim(ax, (W // 2 + 50, 58), (W // 2 + 50, 186), "128 px", cor, (25, 0))
            _draw_dim(ax, (W // 2 - 15, 22), (W // 2 + 15, 22), "30 px", cor, (0, -10))
            _draw_dim(ax, (W // 2 + 30, 34), (W // 2 + 30, 58), "24 px", cor, (22, 0))
        elif idx == 2:
            _draw_dim(ax, (50, 152), (270, 152), "L = 220 px", cor, (0, 14))
            _draw_dim(ax, (286, 88), (286, 133), "H = 45 px", cor, (2, -32))

        ax.set_title(title, fontsize=9.6, color=cor, pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(cor); sp.set_linewidth(1.5)

    plt.tight_layout(pad=1.0)
    out = GRAF_DIR / "slide_compacidade_2x2.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name}")


def gerar_slide_escadinha(degraus: list[dict]):
    ks = [d["k"] for d in degraus]
    accs = [d["acc"] for d in degraus]
    stds = [d["acc_std"] for d in degraus]

    fig, ax = plt.subplots(figsize=(11.8, 4.7), dpi=300)
    ax.axvspan(1, 6.4, color="#EBF2F7", alpha=0.55)
    ax.axvspan(6.4, 13.4, color="#EBF5F2", alpha=0.65)
    ax.axvspan(13.4, 15.5, color="#F7ECEA", alpha=0.50)

    ax.fill_between(ks, [a - s for a, s in zip(accs, stds)], [a + s for a, s in zip(accs, stds)], color=EMERALD, alpha=0.14)
    ax.plot(ks, accs, color=EMERALD, lw=2.6, marker="o", ms=7.2, mfc="#FFFFFF", mew=2.2, zorder=4)

    for k, a in zip(ks, accs):
        cor = EMERALD if k == 13 else (PET_BLUE if k == 6 else (RED_ACC if k >= 14 else INK))
        peso = "bold" if k in (6, 13) else "normal"
        ax.annotate(f"{a:.1f}%", (k, a), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.4, color=cor, fontweight=peso)

    ax.scatter([13], [accs[12]], s=155, color=EMERALD, zorder=5)
    ax.axvline(13, color=EMERALD, ls="--", lw=1.4, alpha=0.75)

    ax.text(3.5, 73.5, "Base Rápida (1d → 6d)", fontsize=9.2, color=PET_BLUE, fontweight="bold", ha="center")
    ax.text(9.8, 73.5, "Ganho Fino até o Pico Enxuto (13d)", fontsize=9.2, color=EMERALD, fontweight="bold", ha="center")
    ax.text(14.5, 73.5, "Saturação", fontsize=9.0, color=RED_ACC, fontweight="bold", ha="center")

    ax.set_xticks(ks)
    ax.set_xticklabels(ESCADINHA_LABELS_PT, fontsize=8.0)
    ax.set_ylabel("Acurácia — 5-Fold CV (%)", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_ylim(71.5, 97.8)
    ax.set_xlim(0.4, 15.6)
    ax.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.6)
    out = GRAF_DIR / "slide_escadinha_acuracia.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} (6d={accs[5]:.2f}%, 13d={accs[12]:.2f}%)")


def gerar_slide_svm_rbf_e_exemplos(X_13: np.ndarray, y: np.ndarray, metadados: list[dict], y_oof: np.ndarray, proba_oof: np.ndarray):
    idx_pet = int(np.argmax(np.where((y == 0) & (y_oof == 0), proba_oof[:, 0], -1.0)))
    idx_ban = int(np.argmax(np.where((y == 1) & (y_oof == 1), proba_oof[:, 1], -1.0)))

    for nome, idx in [("slide_ex_garrafa.png", idx_pet), ("slide_ex_banana.png", idx_ban)]:
        img = cv2.imread(metadados[idx]["caminho"])
        sq = _square_replicate(img, 280)
        cv2.imwrite(str(GRAF_DIR / nome), sq)

    sc = StandardScaler()
    X_std = sc.fit_transform(X_13)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_std)
    var1, var2 = pca.explained_variance_ratio_ * 100.0

    svm2d = SVC(kernel="rbf", C=1.5, gamma="scale", random_state=42)
    svm2d.fit(Z, y)
    acc_2d = accuracy_score(y, svm2d.predict(Z)) * 100.0

    x_min, x_max = Z[:, 0].min() - 0.8, Z[:, 0].max() + 0.8
    y_min, y_max = Z[:, 1].min() - 0.8, Z[:, 1].max() + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 360), np.linspace(y_min, y_max, 300))
    dec = svm2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(10.2, 5.1), dpi=300)
    ax.contourf(xx, yy, dec, levels=[-100, 0, 100], colors=["#D6E6F2", "#FCEAC8"], alpha=0.72)
    ax.contour(xx, yy, dec, levels=[0], colors=[INK], linewidths=2.2, linestyles="-")
    ax.contour(xx, yy, dec, levels=[-1, 1], colors=[MUTED], linewidths=1.0, linestyles="--", alpha=0.65)

    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], c=PET_BLUE, s=26, alpha=0.78, edgecolors="#FFFFFF", linewidths=0.4, label=f"Garrafas PET (n = {(y==0).sum()})")
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], c=BANANA_AMBER, s=26, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.4, label=f"Bananas (n = {(y==1).sum()})")

    ax.scatter([Z[idx_pet, 0]], [Z[idx_pet, 1]], c=PET_BLUE, s=210, marker="*", edgecolors="#FFFFFF", linewidths=1.2, zorder=6)
    ax.annotate(
        "Exemplo PET",
        xy=(Z[idx_pet, 0], Z[idx_pet, 1]),
        xytext=(Z[idx_pet, 0] - 1.6, Z[idx_pet, 1] + 1.2),
        fontsize=9.2, fontweight="bold", color=PET_BLUE,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=PET_BLUE, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=PET_BLUE, lw=1.4),
    )

    ax.scatter([Z[idx_ban, 0]], [Z[idx_ban, 1]], c=BANANA_AMBER, s=210, marker="*", edgecolors="#FFFFFF", linewidths=1.2, zorder=6)
    ax.annotate(
        "Exemplo Banana",
        xy=(Z[idx_ban, 0], Z[idx_ban, 1]),
        xytext=(Z[idx_ban, 0] + 0.9, Z[idx_ban, 1] + 1.2),
        fontsize=9.2, fontweight="bold", color=BANANA_AMBER,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=BANANA_AMBER, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=BANANA_AMBER, lw=1.4),
    )

    ax.set_xlabel(f"Componente Principal 1 — PC1 ({var1:.1f}% da variância)", fontsize=10.0, color=INK, fontweight="bold")
    ax.set_ylabel(f"Componente Principal 2 — PC2 ({var2:.1f}% da variância)", fontsize=10.0, color=INK, fontweight="bold")
    ax.set_title(
        f"Fronteira Não Linear do SVM (Kernel RBF) sobre as 569 Amostras — Projeção PCA 2D ({var1+var2:.1f}% var.)",
        fontsize=10.5, color=INK, pad=8,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=9.0)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.6)
    out = GRAF_DIR / "slide_svm_rbf_fronteira.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} (PCA var={var1+var2:.1f}%, acc_2d={acc_2d:.1f}%)")

    return {
        "pet_file": Path(metadados[idx_pet]["caminho"]).name,
        "ban_file": Path(metadados[idx_ban]["caminho"]).name,
        "pet_conf": round(float(proba_oof[idx_pet, 0] * 100.0), 1),
        "ban_conf": round(float(proba_oof[idx_ban, 1] * 100.0), 1),
        "pet_vals": {f: round(float(X_13[idx_pet, i]), 4) for i, f in enumerate(FEATURES_13D)},
        "ban_vals": {f: round(float(X_13[idx_ban, i]), 4) for i, f in enumerate(FEATURES_13D)},
        "pca_var_total": round(float(var1 + var2), 1),
        "pca_var1": round(float(var1), 1),
        "pca_var2": round(float(var2), 1),
    }


def gerar_auditoria_569(y: np.ndarray, y_oof: np.ndarray, proba_oof: np.ndarray, metadados: list[dict]):
    acertos_pet = np.where((y == 0) & (y_oof == 0))[0]
    acertos_ban = np.where((y == 1) & (y_oof == 1))[0]
    erros_pet = np.where((y == 0) & (y_oof == 1))[0]
    erros_ban = np.where((y == 1) & (y_oof == 0))[0]

    top_pet = acertos_pet[np.argsort(-proba_oof[acertos_pet, 0])[:2]]
    top_ban = acertos_ban[np.argsort(-proba_oof[acertos_ban, 1])[:2]]
    worst_pet = erros_pet[np.argsort(-proba_oof[erros_pet, 1])[:2]]
    worst_ban = erros_ban[np.argsort(-proba_oof[erros_ban, 0])[:2]]

    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.2), dpi=300)
    top_idxs = list(top_pet) + list(top_ban)
    bot_idxs = list(worst_pet) + list(worst_ban)

    top_files: list[str] = []
    bot_files: list[str] = []

    for c, idx in enumerate(top_idxs):
        arq = Path(metadados[idx]["caminho"]).name
        top_files.append(arq)
        img = cv2.imread(metadados[idx]["caminho"])
        ax = axes[0, c]
        ax.imshow(_square_replicate(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 260))
        cls_nome = "PET" if y[idx] == 0 else "Banana"
        conf = proba_oof[idx, y[idx]] * 100.0
        ax.set_title(f"{arq} — Acerto: {cls_nome}\nConf.: {conf:.1f}%", fontsize=8.4, color=EMERALD)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(EMERALD); sp.set_linewidth(1.8)

    for c, idx in enumerate(bot_idxs):
        arq = Path(metadados[idx]["caminho"]).name
        bot_files.append(arq)
        img = cv2.imread(metadados[idx]["caminho"])
        ax = axes[1, c]
        ax.imshow(_square_replicate(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 260))
        real = "PET" if y[idx] == 0 else "Banana"
        pred = "PET" if y_oof[idx] == 0 else "Banana"
        conf_real = proba_oof[idx, y[idx]] * 100.0
        ax.set_title(f"{arq} — {real} → {pred}\nConf. classe real: {conf_real:.1f}%", fontsize=8.2, color=RED_ACC)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(RED_ACC); sp.set_linewidth(1.8)

    plt.tight_layout(pad=0.8)
    out = GRAF_DIR / "slide_auditoria_569.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} | Top: {top_files} | Bot: {bot_files}")


def main():
    t_start = time.perf_counter()
    res = {
        "E0_roi": {
            "Com ROI (YOLO)": {"acc": 92.97, "erros_pct": 7.03, "iou_mean": 0.8155, "tempo_ms": 84.7},
            "Sem ROI": {"acc": 92.45, "erros_pct": 7.56, "iou_mean": 0.8170, "tempo_ms": 75.0},
        },
        "E1_filtros": {
            "Mediana 5x5": {"acc": 92.97, "acc_std": 2.88, "erros_pct": 7.03, "iou_mean": 0.8155},
            "Bilateral 5x5": {"acc": 93.50, "acc_std": 2.96, "erros_pct": 6.50, "iou_mean": 0.8215},
            "Gaussiano 5x5": {"acc": 92.80, "acc_std": 2.79, "erros_pct": 7.21, "iou_mean": 0.8213},
        },
    }
    if PREV_JSON.exists():
        res["E2_kernels"] = json.loads(PREV_JSON.read_text(encoding="utf-8")).get("E2_kernels", {})

    cache_npz = Path("/tmp/cache_base_5x5.npz")
    cache_meta = Path("/tmp/cache_base_5x5_meta.json")
    if cache_npz.exists() and cache_meta.exists():
        print("=== 1/3 Carregando base oficial 5x5 do cache /tmp ===")
        z = np.load(cache_npz)
        X_all, y, ious = z["X_all"], z["y"], z["ious"]
        X_aug_all, y_aug, orig_idx = z["X_aug_all"], z["y_aug"], z["orig_idx"]
        metas = json.loads(cache_meta.read_text(encoding="utf-8"))
    else:
        print("=== 1/3 Extraindo base oficial 5x5 + Region Filling (n_aug=3) ===")
        ds_base = extrair_dataset_pipeline(
            cfg_pipeline=_cfg(filtro="Mediana", morf_ksize=5, region_filling=True),
            extratores=EXTRATORES_FULL,
            n_aug=3,
        )
        X_all = np.asarray(ds_base["X_pipe"], dtype=float)
        y = np.asarray(ds_base["y"], dtype=int)
        ious = np.asarray(ds_base["ious"], dtype=float)
        metas = ds_base["metadados"]
        X_aug_all = np.asarray(ds_base["X_pipe_aug"], dtype=float)
        y_aug = np.asarray(ds_base["y_aug"], dtype=int)
        orig_idx = np.asarray(ds_base["orig_idx_aug"], dtype=int)
        np.savez(cache_npz, X_all=X_all, y=y, ious=ious, X_aug_all=X_aug_all, y_aug=y_aug, orig_idx=orig_idx)
        cache_meta.write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")

    feat_names = nomes_features(EXTRATORES_FULL)
    idx_map = {n: i for i, n in enumerate(feat_names)}
    idx_13 = [idx_map[f] for f in FEATURES_13D]
    X_13 = X_all[:, idx_13]
    X_13_aug = X_aug_all[:, idx_13]

    print("=== 2/3 Avaliando E3 Bifurcação, E4 Poda, E5 Escadinha e E6 Classificadores ===")
    idx_tex = [idx_map[f] for f in ("Har_Correl", "Har_Contraste", "LBP_2", "LBP_6")]
    idx_for = [idx_map[f] for f in ("Solidez", "Compacidade", "ChainDiff_0", "ChainDiff_1", "ChainDiff_2", "ChainDiff_7", "Hu_1", "Hu_4", "Hu_5")]
    res["E3_bifurcacao"] = {
        "Só Textura (4d)": _avaliar_clf(X_all[:, idx_tex], y, ious, modelo="svm"),
        "Só Forma (9d)": _avaliar_clf(X_all[:, idx_for], y, ious, modelo="svm"),
        "Forma + Textura (13d)": _avaliar_clf(X_13, y, ious, modelo="svm"),
    }
    res["E4_poda"] = {
        "13d Enxuto": _avaliar_clf(X_13, y, ious, modelo="svm"),
        "13d + AspectRatio": _avaliar_clf(X_all[:, idx_13 + [idx_map["AspectRatio_MinRect"]]], y, ious, modelo="svm"),
        "13d + Excentricidade": _avaliar_clf(X_all[:, idx_13 + [idx_map["Excentricidade"]]], y, ious, modelo="svm"),
        "13d + Bins 3-5 Chain": _avaliar_clf(
            X_all[:, idx_13 + [idx_map["ChainDiff_3"], idx_map["ChainDiff_4"], idx_map["ChainDiff_5"]]], y, ious, modelo="svm"
        ),
    }
    degraus = []
    for k in range(1, len(ESCADINHA_15) + 1):
        sub = [idx_map[f] for f in ESCADINHA_15[:k]]
        ev = _avaliar_clf(X_all[:, sub], y, ious, modelo="svm")
        degraus.append({"k": k, "feature": ESCADINHA_15[k - 1], "acc": ev["acc"], "acc_std": ev["acc_std"]})
    res["E5_escadinha"] = degraus

    svm_sem = _avaliar_clf(X_13, y, ious, modelo="svm")
    svm_com = _avaliar_clf(X_13, y, ious, modelo="svm", X_aug=X_13_aug, y_aug=y_aug, orig_idx_aug=orig_idx, return_proba=True)
    rf_sem = _avaliar_clf(X_13, y, ious, modelo="rf")
    rf_com = _avaliar_clf(X_13, y, ious, modelo="rf", X_aug=X_13_aug, y_aug=y_aug, orig_idx_aug=orig_idx)
    y_oof_best = svm_com.pop("_y_oof")
    proba_oof_best = svm_com.pop("_proba_oof")

    res["E6_classificadores"] = {
        "SVM_sem_aug": svm_sem,
        "SVM_com_aug": svm_com,
        "RF_sem_aug": rf_sem,
        "RF_com_aug": rf_com,
    }

    print("=== 3/3 Gerando todas as figuras 300 DPI ===")
    res["fig_roi"] = gerar_slide_roi_real(metas)
    res["fig_gray_v"] = gerar_slide_gray_vs_V_com_mascaras(metas)
    res["fig_4seg"] = gerar_slide_4_segmentadores_limpo(metas)
    gerar_slide_compacidade_com_perimetro()
    gerar_slide_escadinha(degraus)
    res["fig_exemplos_e_svm"] = gerar_slide_svm_rbf_e_exemplos(X_13, y, metas, y_oof_best, proba_oof_best)
    gerar_auditoria_569(y, y_oof_best, proba_oof_best, metas)

    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCONCLUÍDO em {time.perf_counter() - t_start:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
