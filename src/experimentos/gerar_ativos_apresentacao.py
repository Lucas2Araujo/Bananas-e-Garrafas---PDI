"""
Gera todos os ativos visuais e métricas sincronizadas para a apresentação final
(20 slides + 2 Anexos) no pipeline oficial (n=569, 512 px, Canal V, Mediana 5x5,
Gama 2.0, Otsu, Fechamento 11x11 + Region Filling, 13 features).

Saídas:
  - resultados/ativos_slides.json
  - resultados/graficos/slide_canal_S_vs_V.png
  - resultados/graficos/slide_dataset_exemplos.png
  - resultados/graficos/slide_espacos_cor.png
  - resultados/graficos/slide_4_segmentadores.png
  - resultados/graficos/slide_bifurcacao_exemplos.png
  - resultados/graficos/slide_textura_glcm_lbp.png
  - resultados/graficos/slide_auditoria_569.png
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
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.segmentacao import (
    _aplicar_prefiltro,
    _extrair_canal,
    aplicar_correcao_gama,
    aplicar_grabcut,
    aplicar_morfologia,
    aplicar_segmentacao,
    aplicar_watershed,
    corrigir_orientacao_mascara,
    executar_pipeline_unificado,
    redimensionar_proporcional,
)
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import _cfg_canal_v

OUT_JSON = RAIZ / "resultados" / "ativos_slides.json"
GRAF_DIR = RAIZ / "resultados" / "graficos"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

EXTRATORES_13D = ("solidez", "compacidade", "chain_inv", "haralick", "lbp_roi", "hu")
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

# Estilo visual harmonizado com o deck (fontes grandes para projetor)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "#FAF8F2",
    "axes.facecolor": "#FFFFFF",
})

PET_BLUE = "#1E4E79"
BANANA_AMBER = "#C98A1A"
EMERALD = "#2E6F5E"
INK = "#1E242B"
MUTED = "#5A6572"


def _cfg_oficial(morf_ksize: int = 11, region_filling: bool = True, morfologia: str = "Fechamento") -> dict:
    cfg = _cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=512, morf_ksize=morf_ksize)
    cfg["modo_roi"] = "YOLO + Fallback PDI"
    cfg["morfologia"] = morfologia
    cfg["region_filling"] = region_filling
    cfg["resize_pos"] = "antes_seg"
    return cfg


def _iou(mask: np.ndarray, gt: np.ndarray) -> float:
    a = mask > 0
    b = gt > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def _load_img_and_gt(rel_path: str) -> tuple[np.ndarray, np.ndarray | None]:
    img_path = RAIZ / "dataset" / rel_path
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {img_path}")
    # Tenta localizar máscara GT correspondente
    cls_dir, fname = rel_path.split("/", 1)
    stem = Path(fname).stem
    for cand in [
        RAIZ / "dataset" / "mascaras" / cls_dir / f"{stem}.png",
        RAIZ / "dataset" / "mascaras" / cls_dir / f"{stem}_mask.png",
        RAIZ / "dataset" / f"{cls_dir}_mascaras" / f"{stem}.png",
    ]:
        if cand.exists():
            return img, cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
    return img, None


# ----------------------------------------------------------------------------
# 1. Slide 2: Canal S (antes) vs. Canal V + Gama (agora)
# ----------------------------------------------------------------------------
def gerar_slide_canal_S_vs_V() -> None:
    img, _ = _load_img_and_gt("reciclavel/000608.jpg")
    res_v = executar_pipeline_unificado(img, _cfg_oficial())
    roi_bgr = res_v["roi_bgr_feat"]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

    # Canal S antigo + Otsu
    ch_s = _extrair_canal(roi_bgr, "S")
    ch_s_f = _aplicar_prefiltro(ch_s, "Mediana", 5)
    _, mask_s = cv2.threshold(ch_s_f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_s = corrigir_orientacao_mascara(mask_s, "Auto (Bordas)")[0]

    # Canal V + Gama 2.0 + Otsu + Morf 11x11 + Fill
    ch_v = _extrair_canal(roi_bgr, "V")
    ch_v_g = aplicar_correcao_gama(_aplicar_prefiltro(ch_v, "Mediana", 5), 2.0)
    mask_v = res_v["mask_feat"]

    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.3), dpi=300)
    titles = [
        "Garrafa PET (Original)",
        "Antes: Canal S (HSV)",
        "Máscara no Canal S\n(PET transparente some)",
        "Agora: Canal V + Gama 2,0",
        "Máscara Final (Otsu + Fill)\n(Contorno preservado)",
    ]
    imgs = [roi_rgb, ch_s, mask_s, ch_v_g, mask_v]
    cmaps = [None, "gray", "gray", "gray", "gray"]
    tcolors = [INK, "#A33B2E", "#A33B2E", EMERALD, EMERALD]

    for ax, im, t, cm, tc in zip(axes, imgs, titles, cmaps, tcolors):
        ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=11.5, color=tc, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D8D2C5")
            sp.set_linewidth(1.0)

    plt.tight_layout(w_pad=0.9)
    fig.savefig(GRAF_DIR / "slide_canal_S_vs_V.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2. Slide 4: Exemplos reais do Dataset (4 Garrafas PET + 4 Bananas)
# ----------------------------------------------------------------------------
def gerar_slide_dataset_exemplos() -> None:
    rec_files = sorted((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))
    org_files = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))
    # Seleciona 4 amostras espaçadas e bem visíveis de cada classe
    idx_r = [10, len(rec_files) // 3, (2 * len(rec_files)) // 3, len(rec_files) - 15]
    idx_o = [10, len(org_files) // 3, (2 * len(org_files)) // 3, len(org_files) - 15]
    sel_r = [rec_files[i] for i in idx_r]
    sel_o = [org_files[i] for i in idx_o]

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 5.4), dpi=300)
    for col, p in enumerate(sel_r):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[0, col].imshow(im)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        for sp in axes[0, col].spines.values():
            sp.set_edgecolor(PET_BLUE)
            sp.set_linewidth(1.6)
        if col == 0:
            axes[0, col].set_ylabel("Garrafa PET\n(n = 288)", fontsize=12, fontweight="bold", color=PET_BLUE, labelpad=10)

    for col, p in enumerate(sel_o):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[1, col].imshow(im)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        for sp in axes[1, col].spines.values():
            sp.set_edgecolor(BANANA_AMBER)
            sp.set_linewidth(1.6)
        if col == 0:
            axes[1, col].set_ylabel("Banana\n(n = 281)", fontsize=12, fontweight="bold", color=BANANA_AMBER, labelpad=10)

    plt.tight_layout(h_pad=0.7, w_pad=0.5)
    fig.savefig(GRAF_DIR / "slide_dataset_exemplos.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. Slide 6: Comparativo visual RGB / Gray / H / S / V / Otsu no V
# ----------------------------------------------------------------------------
def gerar_slide_espacos_cor() -> None:
    img, _ = _load_img_and_gt("reciclavel/001502.jpg")
    res = executar_pipeline_unificado(img, _cfg_oficial())
    roi_bgr = res["roi_bgr_feat"]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    ch_h, ch_s, ch_v = cv2.split(hsv)
    ch_v_g = aplicar_correcao_gama(_aplicar_prefiltro(ch_v, "Mediana", 5), 2.0)
    _, mask_v = cv2.threshold(ch_v_g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_v = corrigir_orientacao_mascara(mask_v, "Auto (Bordas)")[0]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), dpi=300)
    panels = [
        (roi_rgb, "RGB (Original)", None, INK),
        (gray, "Tons de Cinza (Gray)", "gray", MUTED),
        (ch_h, "HSV — Canal H (Matiz)", "gray", MUTED),
        (ch_s, "HSV — Canal S (Saturação)", "gray", "#A33B2E"),
        (ch_v, "HSV — Canal V (Escolhido)", "gray", EMERALD),
        (mask_v, "Binarização (Otsu no V)", "gray", PET_BLUE),
    ]
    for ax, (im, title, cm, col) in zip(axes.flat, panels):
        ax.imshow(im, cmap=cm)
        ax.set_title(title, fontsize=12.5, color=col, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col if col in (EMERALD, "#A33B2E") else "#D8D2C5")
            sp.set_linewidth(2.0 if col in (EMERALD, "#A33B2E") else 1.0)

    plt.tight_layout(h_pad=0.9, w_pad=0.8)
    fig.savefig(GRAF_DIR / "slide_espacos_cor.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Slide 8: Comparativo dos 4 Segmentadores na MESMA garrafa (000608.jpg)
# ----------------------------------------------------------------------------
def gerar_slide_4_segmentadores() -> None:
    img, _ = _load_img_and_gt("reciclavel/000608.jpg")
    res = executar_pipeline_unificado(img, _cfg_oficial())
    roi_bgr = res["roi_bgr_feat"]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    ch_v = _extrair_canal(roi_bgr, "V")
    ch_v_g = aplicar_correcao_gama(_aplicar_prefiltro(ch_v, "Mediana", 5), 2.0)

    # 1. Otsu puro (antes de Region Filling -> mostra buracos internos!)
    t0 = time.perf_counter()
    _, m_otsu = cv2.threshold(ch_v_g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_otsu = corrigir_orientacao_mascara(m_otsu, "Auto (Bordas)")[0]
    t_otsu = (time.perf_counter() - t0) * 1000.0

    # 2. Adaptativa
    t0 = time.perf_counter()
    m_adap = cv2.adaptiveThreshold(ch_v_g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
    m_adap = corrigir_orientacao_mascara(m_adap, "Auto (Bordas)")[0]
    t_adap = (time.perf_counter() - t0) * 1000.0

    # 3. Watershed
    t0 = time.perf_counter()
    m_wat = aplicar_watershed(roi_bgr, m_otsu)
    t_wat = (time.perf_counter() - t0) * 1000.0

    # 4. GrabCut
    t0 = time.perf_counter()
    m_grab = aplicar_grabcut(roi_bgr, iter_count=3)
    t_grab = (time.perf_counter() - t0) * 1000.0

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.4), dpi=300)
    panels = [
        (roi_rgb, "ROI Original\n(reciclavel/000608)", None, INK),
        (m_otsu, f"1. Otsu (Escolhido)\n~{t_otsu:.1f} ms — buracos internos", "gray", EMERALD),
        (m_adap, f"2. Adaptativa\n~{t_adap:.1f} ms — fragmentada", "gray", "#A33B2E"),
        (m_wat, f"3. Watershed\n~{t_wat:.1f} ms — vaza borda", "gray", BANANA_AMBER),
        (m_grab, f"4. GrabCut\n~{t_grab:.0f} ms — lento ao vivo", "gray", MUTED),
    ]
    for ax, (im, title, cm, col) in zip(axes, panels):
        ax.imshow(im, cmap=cm)
        ax.set_title(title, fontsize=11.0, color=col, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col if col == EMERALD else "#D8D2C5")
            sp.set_linewidth(2.2 if col == EMERALD else 1.0)

    plt.tight_layout(w_pad=0.7)
    fig.savefig(GRAF_DIR / "slide_4_segmentadores.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5. Slide 10: Exemplo visual da Bifurcação (Ramo Forma vs. Ramo Textura)
# ----------------------------------------------------------------------------
def gerar_slide_bifurcacao_exemplos() -> None:
    img_g, _ = _load_img_and_gt("reciclavel/000608.jpg")
    org_p = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))[25]
    img_b = cv2.imread(str(org_p))
    res_g = executar_pipeline_unificado(img_g, _cfg_oficial())
    res_b = executar_pipeline_unificado(img_b, _cfg_oficial())

    def _masked_gray(res):
        roi_bgr = res["roi_bgr_feat"]
        gray = _extrair_canal(roi_bgr, "V")
        mask = res["mask_feat"]
        masked = np.where(mask > 0, gray, 0)
        return mask, masked

    mg, tg = _masked_gray(res_g)
    mb, tb = _masked_gray(res_b)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.0), dpi=300)
    panels = [
        (mg, "Garrafa — Ramo Forma\n(Máscara binária pura)", PET_BLUE),
        (tg, "Garrafa — Ramo Textura\n(Cinza mascarada)", BANANA_AMBER),
        (mb, "Banana — Ramo Forma\n(Máscara binária pura)", PET_BLUE),
        (tb, "Banana — Ramo Textura\n(Cinza mascarada)", BANANA_AMBER),
    ]
    for ax, (im, title, col) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=11.0, color=col, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)

    plt.tight_layout(w_pad=0.8)
    fig.savefig(GRAF_DIR / "slide_bifurcacao_exemplos.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Slide 15: Descritores de Textura (GLCM + LBP Uniforme) em Garrafa vs Banana
# ----------------------------------------------------------------------------
def gerar_slide_textura_glcm_lbp() -> None:
    img_g, _ = _load_img_and_gt("reciclavel/000608.jpg")
    org_p = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))[25]
    img_b = cv2.imread(str(org_p))
    res_g = executar_pipeline_unificado(img_g, _cfg_oficial())
    res_b = executar_pipeline_unificado(img_b, _cfg_oficial())

    def _lbp_vis(res):
        roi_bgr = res["roi_bgr_feat"]
        gray = _extrair_canal(roi_bgr, "V")
        mask = res["mask_feat"]
        masked = np.where(mask > 0, gray, 0)
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        lbp_masked = np.where(mask > 0, lbp, np.nan)
        return masked, lbp_masked

    mg, lg = _lbp_vis(res_g)
    mb, lb = _lbp_vis(res_b)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3), dpi=300)
    panels = [
        (mg, "Garrafa PET — ROI Mascarada\n(Reflexos especulares lisos)", "gray", PET_BLUE),
        (lg, "Garrafa PET — Mapa LBP\n(Microtextura uniforme)", "viridis", PET_BLUE),
        (mb, "Banana — ROI Mascarada\n(Casca orgânica / manchas)", "gray", BANANA_AMBER),
        (lb, "Banana — Mapa LBP\n(Padrões locais irregulares)", "viridis", BANANA_AMBER),
    ]
    for ax, (im, title, cm, col) in zip(axes, panels):
        ax.imshow(im, cmap=cm)
        ax.set_title(title, fontsize=11.0, color=col, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)

    plt.tight_layout(w_pad=0.8)
    fig.savefig(GRAF_DIR / "slide_textura_glcm_lbp.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 7. Experimentos Reais (5-Fold Stratified CV):
#    (a) Com vs. Sem Segmentação (múltiplas métricas)
#    (b) SVM vs. Random Forest nas 13 features oficiais (n_aug=0 e n_aug=3)
#    (c) Comparativo de Kernels Morfológicos (5x5, 9x9, 11x11, 15x15)
#    (d) Auditoria regenerada no dataset limpo n=569 (Anexo B)
# ----------------------------------------------------------------------------
def _avaliar_cv_completo(
    X: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    modelo: str = "svm",
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    filtro_iou: float = 0.25,
) -> tuple[dict, np.ndarray, np.ndarray]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s, precs, rec_g, rec_b = [], [], [], [], []
    y_oof = np.zeros_like(y)
    prob_oof = np.zeros(len(y), dtype=float)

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
                ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)),
            ])
        else:
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            )

        clf.fit(X_tr, y_tr)
        p = clf.predict(X[va])
        pr = clf.predict_proba(X[va])
        y_oof[va] = p
        # Confiança atribuída à classe verdadeira
        prob_oof[va] = pr[np.arange(len(va)), y[va]]

        accs.append(accuracy_score(y[va], p) * 100.0)
        f1s.append(f1_score(y[va], p, average="macro") * 100.0)
        precs.append(precision_score(y[va], p, average="macro") * 100.0)
        rec_g.append(recall_score(y[va], p, pos_label=0) * 100.0)
        rec_b.append(recall_score(y[va], p, pos_label=1) * 100.0)

    cm = confusion_matrix(y, y_oof, labels=[0, 1]).tolist()
    metrics = {
        "acc_mean": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "f1_mean": round(float(np.mean(f1s)), 2),
        "f1_std": round(float(np.std(f1s)), 2),
        "precision_macro": round(float(np.mean(precs)), 2),
        "recall_garrafa": round(float(np.mean(rec_g)), 2),
        "recall_banana": round(float(np.mean(rec_b)), 2),
        "erros": int(np.sum(y_oof != y)),
        "matriz_confusao": cm,
    }
    return metrics, y_oof, prob_oof


def gerar_auditoria_569(metadados: list[dict], y: np.ndarray, y_oof: np.ndarray, prob_true: np.ndarray) -> None:
    """Regenera auditoria visual estritamente sobre o dataset limpo atual (n=569)."""
    # 6 piores (menor probabilidade atribuída à classe verdadeira = erros mais confiantes)
    order_worst = np.argsort(prob_true)[:6]

    # 6 protótipos (3 garrafas + 3 bananas com maior confiança correta)
    idx_g = np.where((y == 0) & (y_oof == 0))[0]
    idx_b = np.where((y == 1) & (y_oof == 1))[0]
    best_g = idx_g[np.argsort(-prob_true[idx_g])[:3]]
    best_b = idx_b[np.argsort(-prob_true[idx_b])[:3]]
    order_best = np.concatenate([best_g, best_b])

    fig, axes = plt.subplots(2, 6, figsize=(15.0, 5.2), dpi=300)
    lbl_map = {0: "PET", 1: "BAN"}

    for col, idx in enumerate(order_worst):
        meta = metadados[idx]
        p = Path(meta["caminho"])
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[0, col].imshow(im)
        axes[0, col].set_title(
            f"{p.name}\nReal:{lbl_map[int(y[idx])]} → Pred:{lbl_map[int(y_oof[idx])]}",
            fontsize=8.5,
            color="#A33B2E",
            pad=4,
        )
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        for sp in axes[0, col].spines.values():
            sp.set_edgecolor("#A33B2E")
            sp.set_linewidth(1.5)
        if col == 0:
            axes[0, col].set_ylabel("Casos Difíceis\n(Erros OOF)", fontsize=11, fontweight="bold", color="#A33B2E")

    for col, idx in enumerate(order_best):
        meta = metadados[idx]
        p = Path(meta["caminho"])
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[1, col].imshow(im)
        axes[1, col].set_title(
            f"{p.name}\n{lbl_map[int(y[idx])]} ({prob_true[idx]*100:.0f}%)",
            fontsize=8.5,
            color=EMERALD,
            pad=4,
        )
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        for sp in axes[1, col].spines.values():
            sp.set_edgecolor(EMERALD)
            sp.set_linewidth(1.5)
        if col == 0:
            axes[1, col].set_ylabel("Protótipos\n(Alta Confiança)", fontsize=11, fontweight="bold", color=EMERALD)

    plt.tight_layout(h_pad=0.8, w_pad=0.4)
    fig.savefig(GRAF_DIR / "slide_auditoria_569.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    print("[1/5] Gerando figuras visuais didáticas...")
    gerar_slide_canal_S_vs_V()
    gerar_slide_dataset_exemplos()
    gerar_slide_espacos_cor()
    gerar_slide_4_segmentadores()
    gerar_slide_bifurcacao_exemplos()
    gerar_slide_textura_glcm_lbp()

    print("[2/5] Extraindo dataset oficial (n=569, 512 px, n_aug=3)...")
    cfg = _cfg_oficial()
    roi_cache: dict = {}
    ds = extrair_dataset_pipeline(
        cfg_pipeline=cfg,
        extratores=EXTRATORES_13D,
        roi_cache=roi_cache,
        n_aug=3,
    )
    nomes_all = nomes_features(EXTRATORES_13D)
    idx_13 = [nomes_all.index(f) for f in FEATURES_13D]
    idx_tex = [i for i, n in enumerate(nomes_all) if n.startswith("Har_") or n.startswith("LBP_")]

    X_13 = ds["X_pipe"][:, idx_13]
    X_13_aug = ds["X_pipe_aug"][:, idx_13]
    X_tex_mask = ds["X_pipe"][:, idx_tex]
    y = ds["y"]
    ious = np.array(ds["ious"], dtype=float)
    y_aug = ds["y_aug"]
    orig_idx = ds["orig_idx_aug"]
    metadados = ds["metadados"]

    print("[3/5] Extraindo textura SEM segmentação (máscara cheia na ROI)...")
    X_tex_sem_seg = []
    for meta in metadados:
        img = cv2.imread(str(meta["caminho"]))
        res = executar_pipeline_unificado(img, cfg)
        roi_bgr = res["roi_bgr_feat"]
        full_mask = np.full(roi_bgr.shape[:2], 255, dtype=np.uint8)
        vec = extrair_vetor_caracteristicas(roi_bgr, full_mask, extratores=("haralick", "lbp_roi"))
        X_tex_sem_seg.append(vec)
    X_tex_sem_seg = np.vstack(X_tex_sem_seg)

    print("[4/5] Avaliando Com vs. Sem Segmentação e SVM vs. Random Forest (5-Fold CV)...")
    m_sem_seg, _, _ = _avaliar_cv_completo(X_tex_sem_seg, y, np.ones_like(ious), modelo="svm", filtro_iou=0.0)
    m_tex_mask, _, _ = _avaliar_cv_completo(X_tex_mask, y, ious, modelo="svm", filtro_iou=0.25)

    m_svm_noaug, y_oof_svm0, prob_svm0 = _avaliar_cv_completo(X_13, y, ious, modelo="svm", filtro_iou=0.25)
    m_svm_aug, y_oof_svm3, prob_svm3 = _avaliar_cv_completo(
        X_13, y, ious, modelo="svm", X_aug=X_13_aug, y_aug=y_aug, orig_idx_aug=orig_idx, filtro_iou=0.25
    )
    m_rf_noaug, _, _ = _avaliar_cv_completo(X_13, y, ious, modelo="rf", filtro_iou=0.25)
    m_rf_aug, _, _ = _avaliar_cv_completo(
        X_13, y, ious, modelo="rf", X_aug=X_13_aug, y_aug=y_aug, orig_idx_aug=orig_idx, filtro_iou=0.25
    )

    # Regenera auditoria limpa (n=569) usando o modelo oficial SVM 13d (com aug)
    gerar_auditoria_569(metadados, y, y_oof_svm3, prob_svm3)

    print("[5/5] Comparando kernels morfológicos (amostra completa n=569)...")
    kernels_res = {}
    for label, morf_op, ks, rf_flag in [
        ("Otsu puro (sem morf.)", "Nenhuma", 1, False),
        ("Fechamento 5x5 + Fill", "Fechamento", 5, True),
        ("Fechamento 9x9 + Fill", "Fechamento", 9, True),
        ("Fechamento 11x11 + Fill", "Fechamento", 11, True),
        ("Fechamento 15x15 + Fill", "Fechamento", 15, True),
    ]:
        cfg_k = _cfg_oficial(morf_ksize=ks, region_filling=rf_flag, morfologia=morf_op)
        ds_k = extrair_dataset_pipeline(cfg_pipeline=cfg_k, extratores=("solidez",), roi_cache=roi_cache, n_aug=0)
        ious_k = np.array(ds_k["ious"], dtype=float)
        iou_all = float(np.mean(ious_k))
        iou_g = float(np.mean(ious_k[ds_k["y"] == 0]))
        iou_b = float(np.mean(ious_k[ds_k["y"] == 1]))
        kernels_res[label] = {
            "iou_all": round(iou_all, 4),
            "iou_garrafa": round(iou_g, 4),
            "iou_banana": round(iou_b, 4),
        }

    out = {
        "n_imagens": int(len(y)),
        "bifurcacao_segmentacao": {
            "sem_segmentacao_textura_14d": m_sem_seg,
            "com_mascara_so_textura_14d": m_tex_mask,
            "bifurcacao_completa_13d_sem_aug": m_svm_noaug,
        },
        "classificadores_13d": {
            "svm_sem_aug": m_svm_noaug,
            "svm_com_aug": m_svm_aug,
            "rf_sem_aug": m_rf_noaug,
            "rf_com_aug": m_rf_aug,
        },
        "kernels_morfologia_512px": kernels_res,
        "tempo_total_s": round(time.perf_counter() - t_start, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
