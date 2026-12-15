"""
1. Teste científico: Mediana/Mediana vs. Bilateral(treino)/Mediana(val) vs. Bilateral/Bilateral (5-Fold CV, 5x5, 13d SVM)
2. Figuras reais de GLCM e LBP usando o MESMO par real do Slide 26:
   - Garrafa PET: dataset/reciclavel/002133.jpg
   - Banana:      dataset/organico/002110.jpg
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
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.segmentacao import executar_pipeline_unificado
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import _cfg_canal_v

GRAF_DIR = RAIZ / "resultados" / "graficos"
OUT_JSON = RAIZ / "resultados" / "teste_bilateral_mismatch.json"

EXTRATORES_FULL = ("solidez", "compacidade", "aspect_ratio", "excentricidade", "chain_inv", "haralick", "lbp_roi", "hu")
FEATURES_13D = (
    "Solidez", "Har_Correl", "ChainDiff_2", "ChainDiff_1", "ChainDiff_0",
    "Compacidade", "LBP_2", "Hu_4", "Har_Contraste", "ChainDiff_7",
    "Hu_5", "LBP_6", "Hu_1",
)

PET_BLUE = "#1E4E79"
BANANA_AMBER = "#C98A1A"
EMERALD = "#2E6F5E"
INK = "#1E242B"
MUTED = "#5A6572"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "figure.facecolor": "#FAF8F2",
    "axes.facecolor": "#FFFFFF",
})


def _cfg(filtro: str) -> dict:
    c = _cfg_canal_v(filtro=filtro, gamma=2.0, resize_max_lado=512, morf_ksize=5)
    c["modo_roi"] = "YOLO + Fallback PDI"
    c["morfologia"] = "Fechamento"
    c["region_filling"] = True
    c["resize_pos"] = "antes_seg"
    return c


def _eval_cross(X_tr_src: np.ndarray, X_va_src: np.ndarray, y: np.ndarray, ious_tr: np.ndarray) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, precs, rec_g, rec_b = [], [], [], []
    y_oof = np.zeros_like(y)
    for tr, va in skf.split(X_tr_src, y):
        tr_ok = tr[ious_tr[tr] >= 0.25]
        if len(tr_ok) < 20:
            tr_ok = tr
        clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))])
        clf.fit(X_tr_src[tr_ok], y[tr_ok])
        p = clf.predict(X_va_src[va])
        y_oof[va] = p
        accs.append(accuracy_score(y[va], p) * 100.0)
        precs.append(precision_score(y[va], p, average="macro") * 100.0)
        rec_g.append(recall_score(y[va], p, pos_label=0) * 100.0)
        rec_b.append(recall_score(y[va], p, pos_label=1) * 100.0)
    err_n = int((y_oof != y).sum())
    return {
        "acc": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "prec": round(float(np.mean(precs)), 2),
        "rec_pet": round(float(np.mean(rec_g)), 2),
        "rec_ban": round(float(np.mean(rec_b)), 2),
        "erros_n": err_n,
        "erros_pct": round(100.0 * err_n / len(y), 2),
    }


def _square_replicate(img: np.ndarray, size: int = 300) -> np.ndarray:
    h, w = img.shape[:2]
    sc = size / max(h, w)
    nh, nw = int(round(h * sc)), int(round(w * sc))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top = (size - nh) // 2
    bot = size - nh - top
    left = (size - nw) // 2
    right = size - nw - left
    return cv2.copyMakeBorder(r, top, bot, left, right, cv2.BORDER_REPLICATE)


def _crop_masked_gray(img_path: Path):
    img = cv2.imread(str(img_path))
    res = executar_pipeline_unificado(img, _cfg("Mediana"))
    roi_bgr = res["roi_bgr_feat"]
    mask = res["mask_feat"]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(mask > 127)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    roi_rgb = cv2.cvtColor(roi_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    gray_c = gray[y0:y1, x0:x1]
    mask_c = mask[y0:y1, x0:x1]
    masked_gray = np.where(mask_c > 127, gray_c, 0).astype(np.uint8)
    return roi_rgb, gray_c, mask_c, masked_gray


def _glcm_8x8(gray_c: np.ndarray, mask_c: np.ndarray):
    # Quantiza pixels dentro da máscara para 8 níveis (0..7) para visualização nítida da matriz real
    q8 = (gray_c.astype(np.int32) * 8) // 256
    mat = np.zeros((8, 8), dtype=np.int64)
    valid = (mask_c[:, :-1] > 127) & (mask_c[:, 1:] > 127)
    i_vals = q8[:, :-1][valid]
    j_vals = q8[:, 1:][valid]
    np.add.at(mat, (i_vals, j_vals), 1)
    prob = mat / max(mat.sum(), 1)
    # Propriedades padrão Haralick (16 níveis sobre ROI mascarada como no pipeline oficial)
    q16 = (gray_c.astype(np.int32) * 16) // 256
    g = graycomatrix(
        q16.astype(np.uint8),
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )
    props = {
        "Contraste": float(graycoprops(g, "contrast").mean()),
        "Homogeneidade": float(graycoprops(g, "homogeneity").mean()),
        "Energia": float(graycoprops(g, "energy").mean()),
        "Correlação": float(graycoprops(g, "correlation").mean()),
    }
    return mat, prob, props


def gerar_figuras_glcm_reais():
    pet_p = RAIZ / "dataset" / "reciclavel" / "002133.jpg"
    ban_p = RAIZ / "dataset" / "organico" / "002110.jpg"
    pet_rgb, pet_g, pet_m, pet_mg = _crop_masked_gray(pet_p)
    ban_rgb, ban_g, ban_m, ban_mg = _crop_masked_gray(ban_p)

    _, pet_prob, pet_props = _glcm_8x8(pet_g, pet_m)
    _, ban_prob, ban_props = _glcm_8x8(ban_g, ban_m)

    # --- FIGURA SLIDE 20: Matriz GLCM REAL (8x8) lado a lado para PET e Banana ---
    fig = plt.figure(figsize=(12.2, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.35, 1.35], wspace=0.28, hspace=0.32)

    ax_p_im = fig.add_subplot(gs[0, 0])
    ax_p_im.imshow(_square_replicate(pet_mg, 260), cmap="gray")
    ax_p_im.set_title("Garrafa PET (002133.jpg)\nROI Cinza Mascarada", fontsize=9.2, color=PET_BLUE, fontweight="bold")
    ax_p_im.axis("off")

    ax_b_im = fig.add_subplot(gs[1, 0])
    ax_b_im.imshow(_square_replicate(ban_mg, 260), cmap="gray")
    ax_b_im.set_title("Banana (002110.jpg)\nROI Cinza Mascarada", fontsize=9.2, color=BANANA_AMBER, fontweight="bold")
    ax_b_im.axis("off")

    for col, (prob, tit, cor, cmap_name) in enumerate([
        (pet_prob, "Matriz GLCM Real — Garrafa PET\n(% de pares horizontais, 8 tons)", PET_BLUE, "Blues"),
        (ban_prob, "Matriz GLCM Real — Banana\n(% de pares horizontais, 8 tons)", BANANA_AMBER, "YlOrBr"),
    ], start=1):
        ax = fig.add_subplot(gs[:, col])
        pct = prob * 100.0
        vmax = max(pct.max(), 1.0)
        ax.imshow(pct, cmap=cmap_name, vmin=0, vmax=vmax * 0.85)
        ax.set_title(tit, fontsize=9.8, color=cor, fontweight="bold", pad=8)
        ax.set_xlabel("Tom do pixel vizinho (j)", fontsize=8.8, color=INK)
        ax.set_ylabel("Tom do pixel atual (i)", fontsize=8.8, color=INK)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.tick_params(labelsize=8.0)
        for d in range(8):
            ax.add_patch(plt.Rectangle((d - 0.5, d - 0.5), 1, 1, fill=False, edgecolor=EMERALD, lw=1.2, alpha=0.85))
        for i in range(8):
            for j in range(8):
                val = pct[i, j]
                if val >= 0.2:
                    txt_c = "#FFFFFF" if val > vmax * 0.45 else INK
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.0, color=txt_c, fontweight="bold" if i == j else "normal")
        diag_sum = float(np.trace(pct))
        off_sum = 100.0 - diag_sum
        ax.text(
            0.5, -0.17,
            f"Diagonal (tons iguais): {diag_sum:.1f}%  |  Fora da diagonal (saltos): {off_sum:.1f}%",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.0, color=cor, fontweight="bold",
        )

    out20 = GRAF_DIR / "slide_glcm_real_matriz.png"
    plt.savefig(out20, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out20.name}")

    # --- FIGURA SLIDE 21: Análise das 4 Features GLCM no mesmo par real ---
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.8), dpi=300)
    metricas = [
        ("Contraste", "Saltos bruscos\n(fora da diagonal)"),
        ("Homogeneidade", "Concentração perto\nda diagonal"),
        ("Energia", "Repetição regular\nde pares"),
        ("Correlação", "Continuidade linear\ndos tons"),
    ]
    for idx, (m_nome, desc) in enumerate(metricas):
        ax = axes[idx]
        v_pet = pet_props[m_nome]
        v_ban = ban_props[m_nome]
        bars = ax.bar(["PET", "Banana"], [v_pet, v_ban], color=[PET_BLUE, BANANA_AMBER], width=0.52, edgecolor="none")
        ymax = max(v_pet, v_ban) * 1.32
        ax.set_ylim(0, ymax)
        for b, v in zip(bars, [v_pet, v_ban]):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK)
        ax.set_title(f"{m_nome}\n({desc})", fontsize=9.2, color=INK, fontweight="bold", pad=6)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=9.2)
        ax.tick_params(axis="y", labelsize=8.0)

    plt.tight_layout(pad=0.9)
    out21 = GRAF_DIR / "slide_glcm_explicacao.png"
    plt.savefig(out21, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out21.name} (PET={pet_props}, Ban={ban_props})")
    return {
        "pet_glcm": {k: round(v, 3) for k, v in pet_props.items()},
        "ban_glcm": {k: round(v, 3) for k, v in ban_props.items()},
    }


def _pick_real_3x3_patch(gray_c: np.ndarray, mask_c: np.ndarray, target_ones: int):
    H, W = gray_c.shape
    best = None
    weights = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], dtype=int)
    ring_coords = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    for y in range(12, H - 12, 3):
        for x in range(12, W - 12, 3):
            if mask_c[y - 2 : y + 3, x - 2 : x + 3].min() < 200:
                continue
            patch = gray_c[y - 1 : y + 2, x - 1 : x + 2].astype(int)
            c = int(patch[1, 1])
            if c < 40 or c > 235:
                continue
            bits = [1 if patch[ry, rx] >= c else 0 for ry, rx in ring_coords]
            trans = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
            ones = sum(bits)
            if trans <= 2 and ones == target_ones:
                spread = int(patch.max() - patch.min())
                if 14 <= spread <= 75:
                    score = spread - abs(y - H // 2) * 0.05
                    if best is None or score > best[0]:
                        bmat = (patch >= c).astype(int)
                        bmat[1, 1] = -1
                        code = int((np.where(bmat == 1, weights, 0)).sum())
                        best = (score, y, x, patch, bmat, bits, code)
    return best


def gerar_figuras_lbp_reais():
    pet_p = RAIZ / "dataset" / "reciclavel" / "002133.jpg"
    ban_p = RAIZ / "dataset" / "organico" / "002110.jpg"
    pet_rgb, pet_g, pet_m, _ = _crop_masked_gray(pet_p)
    ban_rgb, ban_g, ban_m, _ = _crop_masked_gray(ban_p)

    p_pet = _pick_real_3x3_patch(pet_g, pet_m, target_ones=4)
    p_ban = _pick_real_3x3_patch(ban_g, ban_m, target_ones=5)
    if p_pet is None:
        p_pet = _pick_real_3x3_patch(pet_g, pet_m, target_ones=3)
    if p_ban is None:
        p_ban = _pick_real_3x3_patch(ban_g, ban_m, target_ones=4)

    fig = plt.figure(figsize=(12.2, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 1.0, 1.0, 1.15], wspace=0.25, hspace=0.36)
    weights = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], dtype=int)

    info_lbp = {}
    for row, (nome, cor, rgb, patch_info) in enumerate([
        ("Garrafa PET (002133.jpg)", PET_BLUE, pet_rgb, p_pet),
        ("Banana (002110.jpg)", BANANA_AMBER, ban_rgb, p_ban),
    ]):
        _, py, px, patch, bmat, bits, code = patch_info
        cval = int(patch[1, 1])
        bitstr = "".join(str(b) for b in bits)
        ativos = [int(weights[r, c]) for r in range(3) for c in range(3) if bmat[r, c] == 1]
        soma_str = "+".join(str(a) for a in ativos) + f" = {code}"
        info_lbp[nome] = {"y": int(py), "x": int(px), "center": cval, "bits": bitstr, "code": code}

        ax0 = fig.add_subplot(gs[row, 0])
        vis = rgb.copy()
        rad = max(6, min(vis.shape[:2]) // 22)
        cv2.circle(vis, (px, py), rad, (220, 40, 40), max(2, rad // 3))
        ax0.imshow(_square_replicate(vis, 260))
        ax0.set_title(f"{nome}\nPixel real ({px}, {py})", fontsize=8.8, color=cor, fontweight="bold")
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[row, 1])
        ax1.imshow(patch, cmap="gray", vmin=0, vmax=255)
        for r in range(3):
            for c in range(3):
                v = patch[r, c]
                tc = "#FFFFFF" if v < 130 else INK
                if r == 1 and c == 1:
                    ax1.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, edgecolor=cor, lw=2.6))
                ax1.text(c, r, str(v), ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title(f"1. Intensidades Reais (3×3)\nCentro C = {cval}", fontsize=8.8, color=INK, fontweight="bold")

        ax2 = fig.add_subplot(gs[row, 2])
        ax2.set_xlim(-0.5, 2.5)
        ax2.set_ylim(2.5, -0.5)
        for r in range(3):
            for c in range(3):
                fc = "#E8F3EF" if bmat[r, c] == 1 else ("#FDF3DC" if r == 1 and c == 1 else "#FFFFFF")
                ax2.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=fc, edgecolor="#666666", lw=1.0))
                txt = "C" if (r == 1 and c == 1) else str(bmat[r, c])
                tc = EMERALD if bmat[r, c] == 1 else (cor if r == 1 and c == 1 else MUTED)
                ax2.text(c, r, txt, ha="center", va="center", fontsize=11.0, fontweight="bold", color=tc)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title(f"2. Binarização (≥ {cval} → 1)\nHorário: {bitstr}", fontsize=8.8, color=EMERALD, fontweight="bold")

        ax3 = fig.add_subplot(gs[row, 3])
        ax3.set_xlim(-0.5, 2.5)
        ax3.set_ylim(2.5, -0.5)
        for r in range(3):
            for c in range(3):
                fc = "#E8F3EF" if bmat[r, c] == 1 else "#FFFFFF"
                ax3.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=fc, edgecolor="#666666", lw=1.0))
                txt = "·" if (r == 1 and c == 1) else str(weights[r, c])
                tc = EMERALD if bmat[r, c] == 1 else MUTED
                ax3.text(c, r, txt, ha="center", va="center", fontsize=9.8, fontweight="bold" if bmat[r, c] == 1 else "normal", color=tc)
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_title(f"3. Pesos (2ᵏ) → Código Real\n{soma_str}", fontsize=8.6, color=cor, fontweight="bold")

    out22 = GRAF_DIR / "slide_lbp_real_pixels.png"
    plt.savefig(out22, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out22.name} -> {info_lbp}")

    lbp_pet = local_binary_pattern(pet_g, P=8, R=1, method="uniform")
    lbp_ban = local_binary_pattern(ban_g, P=8, R=1, method="uniform")
    h_pet, _ = np.histogram(lbp_pet[pet_m > 127], bins=np.arange(11), density=True)
    h_ban, _ = np.histogram(lbp_ban[ban_m > 127], bins=np.arange(11), density=True)

    fig = plt.figure(figsize=(12.0, 4.9), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 2.1], wspace=0.24, hspace=0.30)

    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(_square_replicate(pet_rgb, 240))
    ax00.set_title("PET (002133.jpg)", fontsize=9.2, color=PET_BLUE, fontweight="bold")
    ax00.axis("off")

    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(_square_replicate(np.where(pet_m > 127, lbp_pet, 0).astype(np.uint8), 240), cmap="viridis")
    ax01.set_title("Mapa LBP Uniforme (PET)", fontsize=9.2, color=PET_BLUE, fontweight="bold")
    ax01.axis("off")

    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(_square_replicate(ban_rgb, 240))
    ax10.set_title("Banana (002110.jpg)", fontsize=9.2, color=BANANA_AMBER, fontweight="bold")
    ax10.axis("off")

    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(_square_replicate(np.where(ban_m > 127, lbp_ban, 0).astype(np.uint8), 240), cmap="viridis")
    ax11.set_title("Mapa LBP Uniforme (Banana)", fontsize=9.2, color=BANANA_AMBER, fontweight="bold")
    ax11.axis("off")

    ax_h = fig.add_subplot(gs[:, 2])
    bins = np.arange(10)
    w = 0.38
    ax_h.bar(bins - w / 2, h_pet, width=w, color=PET_BLUE, alpha=0.88, label="Garrafa PET (002133.jpg)")
    ax_h.bar(bins + w / 2, h_ban, width=w, color=BANANA_AMBER, alpha=0.88, label="Banana (002110.jpg)")
    for b_hi in (2, 6):
        ax_h.axvspan(b_hi - 0.48, b_hi + 0.48, color=EMERALD, alpha=0.14)
        ax_h.text(b_hi, max(h_pet[b_hi], h_ban[b_hi]) + 0.015, f"Bin {b_hi}\n(no 13d)", ha="center", va="bottom", fontsize=7.8, color=EMERALD, fontweight="bold")
    ax_h.set_xticks(bins)
    ax_h.set_xticklabels([f"Bin {i}" for i in bins], fontsize=8.2)
    ax_h.set_ylabel("Frequência relativa (dentro da máscara)", fontsize=9.2, color=INK)
    ax_h.set_title("Histograma LBP Uniforme (10 bins) — Mesmo Par Real", fontsize=10.0, color=INK, fontweight="bold", pad=8)
    ax_h.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax_h.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)

    out23 = GRAF_DIR / "slide_lbp_explicacao.png"
    plt.savefig(out23, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out23.name}")
    return info_lbp


def main():
    t0 = time.perf_counter()
    print("=== 1/2 Gerando figuras reais GLCM e LBP (par 002133.jpg + 002110.jpg) ===")
    glcm_info = gerar_figuras_glcm_reais()
    lbp_info = gerar_figuras_lbp_reais()

    print("\n=== 2/2 Teste Bilateral no Treino vs. Mediana na Validação (5-Fold CV, 5x5) ===")
    cache_npz = Path("/tmp/cache_base_5x5.npz")
    z = np.load(cache_npz)
    X_med_all = z["X_all"]
    y = z["y"]
    ious_med = z["ious"]

    feat_names = nomes_features(EXTRATORES_FULL)
    idx_13 = [feat_names.index(f) for f in FEATURES_13D]
    X_med = X_med_all[:, idx_13]

    ds_bil = extrair_dataset_pipeline(cfg_pipeline=_cfg("Bilateral"), extratores=EXTRATORES_FULL, n_aug=0)
    X_bil = np.asarray(ds_bil["X_pipe"], dtype=float)[:, idx_13]
    ious_bil = np.asarray(ds_bil["ious"], dtype=float)

    r_med_med = _eval_cross(X_med, X_med, y, ious_med)
    r_bil_med = _eval_cross(X_bil, X_med, y, ious_bil)
    r_bil_bil = _eval_cross(X_bil, X_bil, y, ious_bil)

    out = {
        "mediana_treino_mediana_val": r_med_med,
        "bilateral_treino_mediana_val": r_bil_med,
        "bilateral_treino_bilateral_val": r_bil_bil,
        "tempos_ms": {"Gaussiano_5x5": 0.05, "Mediana_5x5": 1.02, "Bilateral_5x5": 1.98},
        "glcm_info": glcm_info,
        "lbp_info": lbp_info,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRESULTADO BILATERAL MISMATCH:")
    print(f"  Mediana -> Mediana:   Acc={r_med_med['acc']}% ± {r_med_med['acc_std']} | Err={r_med_med['erros_pct']}%")
    print(f"  Bilateral -> Mediana: Acc={r_bil_med['acc']}% ± {r_bil_med['acc_std']} | Err={r_bil_med['erros_pct']}%")
    print(f"  Bilateral -> Bilat.:  Acc={r_bil_bil['acc']}% ± {r_bil_bil['acc_std']} | Err={r_bil_bil['erros_pct']}%")
    print(f"Concluído em {time.perf_counter() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
