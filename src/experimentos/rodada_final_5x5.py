"""
Rodada Final (Fechamento 5x5 + Region Filling) — Experimentos Completos + Figuras 300 DPI.
Saída numérica: resultados/matriz_testes_5x5.json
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


def _cfg(
    filtro: str = "Mediana",
    morf_ksize: int = 5,
    region_filling: bool = True,
    morfologia: str = "Fechamento",
    modo_roi: str = "YOLO + Fallback PDI",
) -> dict:
    c = _cfg_canal_v(filtro=filtro, gamma=2.0, resize_max_lado=512, morf_ksize=morf_ksize)
    c["modo_roi"] = modo_roi
    c["morfologia"] = morfologia
    c["region_filling"] = region_filling
    c["resize_pos"] = "antes_seg"
    return c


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


def _plot_hist_truncado(ax, canal: np.ndarray, cor: str, titulo: str, skip_low: int = 2, limiar: float | None = None):
    counts, bins = np.histogram(canal.ravel(), bins=64, range=(0, 256))
    pico_bg = int(counts[:skip_low].sum())
    obj_counts = counts[skip_low:]
    ymax = max(int(obj_counts.max() * 1.32), 50)
    counts_plot = np.minimum(counts, ymax)
    ax.bar(bins[:-1], counts_plot, width=3.8, align="edge", color=cor, alpha=0.82, edgecolor="none")
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, 256)
    ax.set_title(titulo, fontsize=9.8, color=cor, pad=5)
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
            xytext=(24, ymax * 0.85),
            fontsize=7.2,
            color=MUTED,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8),
        )


def gerar_slide_roi_real(metadados: list[dict], roi_cache: dict):
    """Escolhe 1 garrafa e 1 banana onde o YOLO realmente recorta bastante fundo (área ROI < 62% da imagem)."""
    cands = {0: [], 1: []}
    for m in metadados[::5]:
        p = Path(m["caminho"])
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = executar_pipeline_unificado(img, _cfg(morf_ksize=5))
        rect = res.get("rect_roi")
        if rect is None:
            continue
        x, y, rw, rh = rect
        frac = (rw * rh) / float(h * w)
        if 0.12 <= frac <= 0.62:
            cands[m["classe_id"]].append((frac, p, rect, img))
        if len(cands[0]) >= 6 and len(cands[1]) >= 6:
            break

    escolhidas = {}
    for cid in (0, 1):
        cands[cid].sort(key=lambda t: abs(t[0] - 0.38))
        if cands[cid]:
            escolhidas[cid] = cands[cid][0]
        else:
            # fallback: qualquer imagem com menor fração
            best = None
            for m in metadados:
                if m["classe_id"] != cid:
                    continue
                img = cv2.imread(m["caminho"])
                if img is None:
                    continue
                res = executar_pipeline_unificado(img, _cfg(morf_ksize=5))
                rect = res.get("rect_roi")
                if rect:
                    x, y, rw, rh = rect
                    frac = (rw * rh) / float(img.shape[0] * img.shape[1])
                    if best is None or frac < best[0]:
                        best = (frac, Path(m["caminho"]), rect, img)
            escolhidas[cid] = best

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.0), dpi=300)
    col_titles = ["1. Imagem Original", "2. Caixa Detectada (YOLO)", "3. Recorte Isolado (ROI)"]
    row_colors = {0: PET_BLUE, 1: BANANA_AMBER}

    for r, cid in enumerate((0, 1)):
        frac, p, (x, y, rw, rh), img = escolhidas[cid]
        pct_removido = int(round((1.0 - frac) * 100))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Imagem 2: escurece fora da ROI e desenha caixa verde esmeralda grossa
        overlay = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
        overlay[y : y + rh, x : x + rw] = rgb[y : y + rh, x : x + rw]
        cv2.rectangle(overlay, (x, y), (x + rw - 1, y + rh - 1), (46, 111, 94), max(4, min(img.shape[:2]) // 60))
        crop = rgb[y : y + rh, x : x + rw]

        panels = [
            _square_replicate(rgb, 320),
            _square_replicate(overlay, 320),
            _square_replicate(crop, 320),
        ]
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(panels[c])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(EMERALD if c == 1 else row_colors[cid])
                sp.set_linewidth(2.0 if c == 1 else 1.4)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, color=INK, pad=6)
            if c == 2:
                ax.set_xlabel(f"-{pct_removido}% de fundo removido", fontsize=8.8, color=EMERALD, fontweight="bold", labelpad=4)

    plt.tight_layout(pad=0.8)
    out = GRAF_DIR / "slide_roi_exemplo.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} (PET frac={escolhidas[0][0]:.2f}, Ban frac={escolhidas[1][0]:.2f})")
    return {"pet_img": escolhidas[0][1].name, "pet_rem": int(round((1 - escolhidas[0][0]) * 100)),
            "ban_img": escolhidas[1][1].name, "ban_rem": int(round((1 - escolhidas[1][0]) * 100))}


def gerar_slide_gray_vs_V_com_mascaras(metadados: list[dict]):
    """Encontra imagem onde Canal V supera Gray com margem visível no Otsu e plota 2x3 (Imagem | Histograma | Máscara Otsu)."""
    best = None
    for idx, m in enumerate(metadados[::2]):  # amostra rápida de metade do dataset
        p = Path(m["caminho"])
        pm = Path(m.get("caminho_mascara", ""))
        if not p.exists() or not pm.exists():
            continue
        img = cv2.imread(str(p))
        gt = cv2.imread(str(pm), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None:
            continue
        # Redimensiona mantendo proporção para 512px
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
        if iou_v >= 0.80 and diff > 0.05:
            score = diff + 0.15 * iou_v
            if best is None or score > best[0]:
                best = (score, p, img_r, gray, val, t_g, m_g, iou_g, t_v, m_v, iou_v)

    # Se não achou com >0.05 em metade, testa com garrafa/banana escura ou menor limiar
    if best is None:
        for m in metadados:
            p = Path(m["caminho"])
            pm = Path(m.get("caminho_mascara", ""))
            if not p.exists() or not pm.exists():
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
            iou_g, iou_v = _iou(m_g, gt_r), _iou(m_v, gt_r)
            diff = iou_v - iou_g
            if best is None or (iou_v >= 0.72 and diff > best[0]):
                best = (diff, p, img_r, gray, val, t_g, m_g, iou_g, t_v, m_v, iou_v)

    _, p, img_r, gray, val, t_g, m_g, iou_g, t_v, m_v, iou_v = best
    fig = plt.figure(figsize=(11.6, 5.1), dpi=300)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.95, 1.0], wspace=0.25, hspace=0.35)

    # Coluna 0: RGB original (cima) e Canal S (baixo)
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(_square_replicate(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB), 280))
    ax00.set_title("Original (RGB)", fontsize=9.8, color=INK)
    ax00.axis("off")

    sat = cv2.cvtColor(img_r, cv2.COLOR_BGR2HSV)[:, :, 1]
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(_square_replicate(sat, 280), cmap="gray")
    ax10.set_title("Canal S (apaga neutro)", fontsize=9.5, color=MUTED)
    ax10.axis("off")

    # Linha 0: Gray | Hist Gray | Máscara Gray
    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(_square_replicate(gray, 280), cmap="gray")
    ax01.set_title("Tons de Cinza (Gray)", fontsize=9.8, color=RED_ACC)
    ax01.axis("off")

    ax02 = fig.add_subplot(gs[0, 2])
    _plot_hist_truncado(ax02, gray, RED_ACC, "Histograma Gray (tons comprimidos)", skip_low=3, limiar=t_g)

    ax03 = fig.add_subplot(gs[0, 3])
    ax03.imshow(_square_replicate(m_g, 280), cmap="gray")
    ax03.set_title(f"Otsu Gray (IoU = {iou_g:.2f})", fontsize=9.6, color=RED_ACC)
    ax03.axis("off")

    # Linha 1: Canal V | Hist V | Máscara V
    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(_square_replicate(val, 280), cmap="gray")
    ax11.set_title("HSV — Canal V", fontsize=9.8, color=EMERALD)
    ax11.axis("off")

    ax12 = fig.add_subplot(gs[1, 2])
    _plot_hist_truncado(ax12, val, EMERALD, "Histograma Canal V (melhor separação)", skip_low=3, limiar=t_v)
    ax12.set_xlabel("Intensidade (0 – 255)", fontsize=8.2, color=INK)

    ax13 = fig.add_subplot(gs[1, 3])
    ax13.imshow(_square_replicate(m_v, 280), cmap="gray")
    ax13.set_title(f"Otsu Canal V (IoU = {iou_v:.2f})", fontsize=9.6, color=EMERALD)
    ax13.axis("off")

    out = GRAF_DIR / "slide_gray_vs_V_hist.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} ({p.name}: IoU Gray={iou_g:.3f} vs Canal V={iou_v:.3f})")
    return {"img": p.name, "iou_gray": round(iou_g, 3), "iou_v": round(iou_v, 3)}


def gerar_slide_4_segmentadores_limpo(metadados: list[dict]):
    """Escolhe uma garrafa LIMPA (sem buracos artificiais no GT) e compara Otsu, Adaptativa, Watershed e GrabCut."""
    candidatas = []
    for m in metadados:
        if m["classe_id"] != 0:
            continue
        p = Path(m["caminho"])
        pm = Path(m.get("caminho_mascara", ""))
        if not p.exists() or not pm.exists() or "002073" in p.name:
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
        # Checa ausência de buracos no GT (área preenchida vs área atual)
        filled = np.zeros_like(gt)
        cv2.drawContours(filled, [cmax], -1, 255, -1)
        hole_ratio = 1.0 - ((gt > 127).sum() / max((filled > 127).sum(), 1))
        if sol >= 0.88 and hole_ratio < 0.02:
            candidatas.append((p, pm))
        if len(candidatas) >= 18:
            break

    best = None
    for p, pm in candidatas[:12]:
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
        m_ws = aplicar_watershed(img_r, vg)
        t_ws = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_gc = aplicar_grabcut(img_r, iteracoes=3)
        t_gc = (time.perf_counter() - t0) * 1000.0

        iou_o = _iou(m_otsu, gt_r)
        iou_a = _iou(m_adap, gt_r)
        iou_w = _iou(m_ws, gt_r)
        iou_g = _iou(m_gc, gt_r)

        # Queremos uma imagem limpa onde Otsu e GrabCut fiquem bons (>0.82), Adaptativa fragmentada (<0.65)
        if iou_o >= 0.80 and iou_g >= 0.80 and iou_a < 0.70:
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
        ax.set_xticks([])
        ax.set_yticks([])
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
    """Grid 2x2 de Compacidade incluindo Perímetro P no título e cotas de dimensão nas formas."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.1), dpi=300)
    H, W = 220, 320

    def _stats(mask: np.ndarray):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        comp = (perim ** 2) / area if area > 0 else 0
        return comp, perim, area

    def _draw_dim(ax, p1, p2, label, color, text_offset=(0, 0)):
        ax.annotate(
            "", xy=p2, xytext=p1,
            arrowprops=dict(arrowstyle="<->", color=color, lw=1.35),
        )
        mx = (p1[0] + p2[0]) / 2 + text_offset[0]
        my = (p1[1] + p2[1]) / 2 + text_offset[1]
        ax.text(mx, my, label, fontsize=8.4, color=color, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=0.88))

    # 1. Círculo (r = 56 px)
    m1 = np.zeros((H, W), np.uint8)
    cv2.circle(m1, (W // 2, H // 2), 56, 255, -1)
    c1, p1, a1 = _stats(m1)

    # 2. Silhueta de Garrafa (corpo 70x128 + gargalo 30x24)
    m2 = np.zeros((H, W), np.uint8)
    cv2.rectangle(m2, (W // 2 - 35, 58), (W // 2 + 35, 186), 255, -1)
    cv2.rectangle(m2, (W // 2 - 15, 34), (W // 2 + 15, 62), 255, -1)
    c2, p2, a2 = _stats(m2)

    # 3. Forma Alongada (Banana Reta: 220 x 45 px)
    m3 = np.zeros((H, W), np.uint8)
    cv2.rectangle(m3, (50, 88), (270, 133), 255, -1)
    c3, p3, a3 = _stats(m3)

    # 4. Arco Curvo (Banana Curva)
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
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        ax.fill(c[:, 0], c[:, 1], color=cor, alpha=0.26)
        ax.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]), color=cor, lw=2.6)

        if idx == 0:
            # Raio r = 56 px
            ax.plot([W // 2], [H // 2], "o", color=cor, ms=4)
            _draw_dim(ax, (W // 2, H // 2), (W // 2 + 56, H // 2), "r = 56 px", cor, (0, -14))
        elif idx == 1:
            # Garrafa: largura corpo 70 px, altura corpo 128 px, gargalo 30x24 px
            _draw_dim(ax, (W // 2 - 35, 200), (W // 2 + 35, 200), "70 px", cor, (0, 12))
            _draw_dim(ax, (W // 2 + 50, 58), (W // 2 + 50, 186), "128 px", cor, (25, 0))
            _draw_dim(ax, (W // 2 - 15, 22), (W // 2 + 15, 22), "30 px", cor, (0, -10))
            _draw_dim(ax, (W // 2 + 30, 34), (W // 2 + 30, 58), "24 px", cor, (22, 0))
        elif idx == 2:
            # Retângulo: L = 220 px, H = 45 px
            _draw_dim(ax, (50, 152), (270, 152), "L = 220 px", cor, (0, 14))
            _draw_dim(ax, (286, 88), (286, 133), "H = 45 px", cor, (2, -32))

        ax.set_title(title, fontsize=9.6, color=cor, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(cor)
            sp.set_linewidth(1.5)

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
    ax.set_ylim(71.5, 97.5)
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
    """
    1) Seleciona 1 Garrafa PET e 1 Banana protótipos (confiança máxima, limpas) e salva miniaturas + vetor 13d.
    2) Plota distribuição de todo o dataset (n=569) em PCA 2D + região de decisão não linear do SVM RBF,
       marcando as duas imagens de exemplo no gráfico!
    """
    # Escolhe protótipos limpos com confiança >= 0.98
    idx_pet = int(np.argmax(np.where((y == 0) & (y_oof == 0), proba_oof[:, 0], -1.0)))
    idx_ban = int(np.argmax(np.where((y == 1) & (y_oof == 1), proba_oof[:, 1], -1.0)))

    for nome, idx in [("slide_ex_garrafa.png", idx_pet), ("slide_ex_banana.png", idx_ban)]:
        img = cv2.imread(metadados[idx]["caminho"])
        sq = _square_replicate(img, 280)
        cv2.imwrite(str(GRAF_DIR / nome), sq)

    # PCA 2D sobre X_13 padronizado
    sc = StandardScaler()
    X_std = sc.fit_transform(X_13)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_std)
    var1, var2 = pca.explained_variance_ratio_ * 100.0

    svm2d = SVC(kernel="rbf", C=1.5, gamma="scale", random_state=42)
    svm2d.fit(Z, y)
    acc_2d = accuracy_score(y, svm2d.predict(Z)) * 100.0

    # Grid para contorno de decisão
    x_min, x_max = Z[:, 0].min() - 0.8, Z[:, 0].max() + 0.8
    y_min, y_max = Z[:, 1].min() - 0.8, Z[:, 1].max() + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 360), np.linspace(y_min, y_max, 300))
    dec = svm2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(9.8, 5.1), dpi=300)
    # Fundo colorido por classe prevista
    ax.contourf(xx, yy, dec, levels=[-100, 0, 100], colors=["#D6E6F2", "#FCEAC8"], alpha=0.72)
    # Fronteira de decisão (dec == 0) e margens (-1, +1)
    ax.contour(xx, yy, dec, levels=[0], colors=[INK], linewidths=2.2, linestyles="-")
    ax.contour(xx, yy, dec, levels=[-1, 1], colors=[MUTED], linewidths=1.0, linestyles="--", alpha=0.65)

    # Pontos do dataset
    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], c=PET_BLUE, s=26, alpha=0.78, edgecolors="#FFFFFF", linewidths=0.4, label=f"Garrafas PET (n = {(y==0).sum()})")
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], c=BANANA_AMBER, s=26, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.4, label=f"Bananas (n = {(y==1).sum()})")

    # Destaca os 2 exemplos numéricos do slide anterior
    ax.scatter([Z[idx_pet, 0]], [Z[idx_pet, 1]], c=PET_BLUE, s=190, marker="*", edgecolors="#FFFFFF", linewidths=1.2, zorder=6)
    ax.annotate(
        "Exemplo PET",
        xy=(Z[idx_pet, 0], Z[idx_pet, 1]),
        xytext=(Z[idx_pet, 0] - 1.5, Z[idx_pet, 1] + 1.1),
        fontsize=9.0, fontweight="bold", color=PET_BLUE,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=PET_BLUE, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=PET_BLUE, lw=1.3),
    )

    ax.scatter([Z[idx_ban, 0]], [Z[idx_ban, 1]], c=BANANA_AMBER, s=190, marker="*", edgecolors="#FFFFFF", linewidths=1.2, zorder=6)
    ax.annotate(
        "Exemplo Banana",
        xy=(Z[idx_ban, 0], Z[idx_ban, 1]),
        xytext=(Z[idx_ban, 0] + 0.9, Z[idx_ban, 1] + 1.1),
        fontsize=9.0, fontweight="bold", color=BANANA_AMBER,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=BANANA_AMBER, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=BANANA_AMBER, lw=1.3),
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
    """Regenera Anexo C (Auditoria n=569) usando o campeão 5x5."""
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

    for c, idx in enumerate(top_idxs):
        img = cv2.imread(metadados[idx]["caminho"])
        ax = axes[0, c]
        ax.imshow(_square_replicate(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 260))
        cls_nome = "PET" if y[idx] == 0 else "Banana"
        conf = proba_oof[idx, y[idx]] * 100.0
        ax.set_title(f"Acerto: {cls_nome}\nConf.: {conf:.1f}%", fontsize=9.2, color=EMERALD)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(EMERALD); sp.set_linewidth(1.8)

    for c, idx in enumerate(bot_idxs):
        img = cv2.imread(metadados[idx]["caminho"])
        ax = axes[1, c]
        ax.imshow(_square_replicate(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 260))
        real = "PET" if y[idx] == 0 else "Banana"
        pred = "PET" if y_oof[idx] == 0 else "Banana"
        conf_real = proba_oof[idx, y[idx]] * 100.0
        ax.set_title(f"Real: {real} → Pred: {pred}\nConf. classe real: {conf_real:.1f}%", fontsize=8.8, color=RED_ACC)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(RED_ACC); sp.set_linewidth(1.8)

    plt.tight_layout(pad=0.8)
    out = GRAF_DIR / "slide_auditoria_569.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name}")


def main():
    t_start = time.perf_counter()
    res = {}

    # Carrega E2 (kernels) já calculado anteriormente para preservar tempos/comparativo
    if PREV_JSON.exists():
        prev = json.loads(PREV_JSON.read_text(encoding="utf-8"))
        res["E2_kernels"] = prev.get("E2_kernels", {})

    # 1. Base 5x5 + Region Filling com n_aug=3 (popula roi_cache!)
    print("\n=== 1/6 Extraindo base oficial 5x5 + Region Filling (n_aug=3) ===")
    roi_cache = {}
    t0 = time.perf_counter()
    ds_base = extrair_dataset_pipeline(
        cfg_pipeline=_cfg(filtro="Mediana", morf_ksize=5, region_filling=True),
        extratores=EXTRATORES_FULL,
        roi_cache=roi_cache,
        n_aug=3,
    )
    t_roi_total = time.perf_counter() - t0
    X_all = np.asarray(ds_base["X_pipe"], dtype=float)
    y = np.asarray(ds_base["y"], dtype=int)
    ious = np.asarray(ds_base["ious"], dtype=float)
    metas = ds_base["metadados"]
    X_aug_all = np.asarray(ds_base["X_pipe_aug"], dtype=float) if ds_base["X_pipe_aug"] is not None else None
    y_aug = np.asarray(ds_base["y_aug"], dtype=int) if ds_base["y_aug"] is not None else None
    orig_idx = np.asarray(ds_base["orig_idx_aug"], dtype=int) if ds_base["orig_idx_aug"] is not None else None
    feat_names = nomes_features(EXTRATORES_FULL)
    idx_map = {n: i for i, n in enumerate(feat_names)}
    idx_13 = [idx_map[f] for f in FEATURES_13D]

    X_13 = X_all[:, idx_13]
    X_13_aug = X_aug_all[:, idx_13] if X_aug_all is not None else None

    # Mede tempo médio por imagem (amostra de 24 imagens) com ROI vs Sem ROI
    sample_imgs = [cv2.imread(m["caminho"]) for m in metas[::22][:24]]
    t0 = time.perf_counter()
    for im in sample_imgs:
        executar_pipeline_unificado(im, _cfg(morf_ksize=5, modo_roi="YOLO + Fallback PDI"))
    ms_com_roi = (time.perf_counter() - t0) * 1000.0 / len(sample_imgs)

    t0 = time.perf_counter()
    for im in sample_imgs:
        executar_pipeline_unificado(im, _cfg(morf_ksize=5, modo_roi="Sem ROI"))
    ms_sem_roi = (time.perf_counter() - t0) * 1000.0 / len(sample_imgs)

    # 2. E0: Com ROI vs Sem ROI em 5x5
    print("\n=== 2/6 E0: ROI (Com ROI vs Sem ROI em 5x5) ===")
    ds_sem_roi = extrair_dataset_pipeline(
        cfg_pipeline=_cfg(filtro="Mediana", morf_ksize=5, region_filling=True, modo_roi="Sem ROI"),
        extratores=EXTRATORES_FULL,
        n_aug=0,
    )
    r_com_roi = _avaliar_clf(X_13, y, ious, modelo="svm")
    r_com_roi["tempo_ms"] = round(ms_com_roi, 1)
    r_sem_roi = _avaliar_clf(ds_sem_roi["X_pipe"][:, idx_13], ds_sem_roi["y"], ds_sem_roi["ious"], modelo="svm")
    r_sem_roi["tempo_ms"] = round(ms_sem_roi, 1)
    res["E0_roi"] = {"Com ROI (YOLO)": r_com_roi, "Sem ROI": r_sem_roi}
    print(f"  Com ROI: Acc={r_com_roi['acc']}% Err={r_com_roi['erros_pct']}% IoU={r_com_roi['iou_mean']} ({r_com_roi['tempo_ms']} ms)")
    print(f"  Sem ROI: Acc={r_sem_roi['acc']}% Err={r_sem_roi['erros_pct']}% IoU={r_sem_roi['iou_mean']} ({r_sem_roi['tempo_ms']} ms)")

    # 3. E1: Filtros em 5x5
    print("\n=== 3/6 E1: Filtros em 5x5 ===")
    res["E1_filtros"] = {"Mediana 5x5": _avaliar_clf(X_13, y, ious, modelo="svm")}
    for fnome in ("Bilateral", "Gaussiano"):
        ds_f = extrair_dataset_pipeline(
            cfg_pipeline=_cfg(filtro=fnome, morf_ksize=5, region_filling=True),
            extratores=EXTRATORES_FULL,
            roi_cache=roi_cache,
            n_aug=0,
        )
        res["E1_filtros"][f"{fnome} 5x5"] = _avaliar_clf(ds_f["X_pipe"][:, idx_13], ds_f["y"], ds_f["ious"], modelo="svm")
    for k, v in res["E1_filtros"].items():
        print(f"  {k}: Acc={v['acc']}% ± {v['acc_std']} | Err={v['erros_pct']}% | IoU={v['iou_mean']}")

    # 4. E3: Bifurcação em 5x5 (todos com máscara)
    print("\n=== 4/6 E3: Bifurcação em 5x5 ===")
    idx_tex = [idx_map[f] for f in ("Har_Correl", "Har_Contraste", "LBP_2", "LBP_6")]
    idx_for = [idx_map[f] for f in ("Solidez", "Compacidade", "ChainDiff_0", "ChainDiff_1", "ChainDiff_2", "ChainDiff_7", "Hu_1", "Hu_4", "Hu_5")]
    res["E3_bifurcacao"] = {
        "Só Textura (4d)": _avaliar_clf(X_all[:, idx_tex], y, ious, modelo="svm"),
        "Só Forma (9d)": _avaliar_clf(X_all[:, idx_for], y, ious, modelo="svm"),
        "Forma + Textura (13d)": _avaliar_clf(X_13, y, ious, modelo="svm"),
    }
    for k, v in res["E3_bifurcacao"].items():
        print(f"  {k}: Acc={v['acc']}% | Prec={v['prec']}% | Rec PET/Ban={v['rec_pet']}/{v['rec_ban']} | Err={v['erros_pct']}%")

    # 5. E4: Poda + E5: Escadinha + E6: Classificadores (SVM vs RF, s/ e c/ aug)
    print("\n=== 5/6 E4 Poda, E5 Escadinha, E6 Classificadores (5x5) ===")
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
    for k, v in res["E6_classificadores"].items():
        print(f"  {k}: Acc={v['acc']}% ± {v['acc_std']} | Prec={v['prec']}% | Rec={v['rec_pet']}/{v['rec_ban']} | Err={v['erros_pct']}% | CM={v['cm']}")

    # 6. Gerar todas as figuras
    print("\n=== 6/6 Gerando figuras 300 DPI ===")
    res["fig_roi"] = gerar_slide_roi_real(metas, roi_cache)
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
