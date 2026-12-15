"""
Matriz de Testes Unificada (E1..E6) + Geração de Todas as Figuras Finais (300 DPI)
para a defesa de PDI (Bananas X Garrafas — UFMA).

Executa com roi_cache compartilhado para alta velocidade (~60-90s).
Saída numérica: resultados/matriz_testes_final.json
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
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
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
    aplicar_watershed,
    corrigir_orientacao_mascara,
    executar_pipeline_unificado,
)
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import _cfg_canal_v

OUT_JSON = RAIZ / "resultados" / "matriz_testes_final.json"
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
# Sequência completa de 15 degraus da escadinha (13 escolhidas + 2 de saturação)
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
    "axes.titlesize": 12.5,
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


def _cfg(filtro: str = "Mediana", morf_ksize: int = 11, region_filling: bool = True, morfologia: str = "Fechamento") -> dict:
    c = _cfg_canal_v(filtro=filtro, gamma=2.0, resize_max_lado=512, morf_ksize=morf_ksize)
    c["modo_roi"] = "YOLO + Fallback PDI"
    c["morfologia"] = morfologia
    c["region_filling"] = region_filling
    c["resize_pos"] = "antes_seg"
    return c


def _square_replicate(img: np.ndarray, size: int = 320) -> np.ndarray:
    """Enquadra imagem em 1:1 estendendo a cor real da borda (zero barras pretas artificiais)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top = (size - nh) // 2
    bottom = size - nh - top
    left = (size - nw) // 2
    right = size - nw - left
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REPLICATE)


def _avaliar_svm(
    X: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    filtro_iou: float = 0.25,
) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, precs, rec_g, rec_b = [], [], [], []
    y_oof = np.zeros_like(y)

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

        clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))])
        clf.fit(X_tr, y_tr)
        p = clf.predict(X[va])
        y_oof[va] = p
        accs.append(accuracy_score(y[va], p) * 100.0)
        precs.append(precision_score(y[va], p, average="macro") * 100.0)
        rec_g.append(recall_score(y[va], p, pos_label=0) * 100.0)
        rec_b.append(recall_score(y[va], p, pos_label=1) * 100.0)

    erros = int(np.sum(y_oof != y))
    cm = confusion_matrix(y, y_oof, labels=[0, 1]).tolist()
    return {
        "acc_mean": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "precision_macro": round(float(np.mean(precs)), 2),
        "recall_garrafa": round(float(np.mean(rec_g)), 2),
        "recall_banana": round(float(np.mean(rec_b)), 2),
        "erros": erros,
        "erros_pct": round(100.0 * erros / len(y), 2),
        "matriz_confusao": cm,
    }


def _plot_hist_truncado(ax, vals: np.ndarray, color: str, title: str, otsu_thr: int | None = None, xlabel: str = "") -> None:
    """Plota histograma com eixo Y limitado para o pico de fundo em 0 não esmagar os tons médios."""
    counts, edges = np.histogram(vals.ravel(), bins=64, range=(0, 256))
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Calcula altura de referência ignorando os 6 primeiros bins (fundo escuro, inclusive pós-gama)
    non_bg_max = float(np.max(counts[6:])) if len(counts) > 6 and np.max(counts[6:]) > 0 else float(np.max(counts))
    y_cap = max(non_bg_max * 1.45, 50.0)

    ax.bar(centers, np.minimum(counts, y_cap), width=3.6, color=color, alpha=0.82, edgecolor="none")
    bg_peak_idx = int(np.argmax(counts[:6]))
    if counts[bg_peak_idx] > y_cap:
        ax.annotate(
            f"Fundo: {int(counts[:6].sum()):,} px ↑",
            xy=(centers[bg_peak_idx] + 4, y_cap * 0.96),
            xytext=(centers[bg_peak_idx] + 22, y_cap * 0.86),
            fontsize=8.5,
            fontweight="bold",
            color=MUTED,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0),
        )
    if otsu_thr is not None:
        ax.axvline(otsu_thr, color=RED_ACC, linestyle="--", linewidth=1.8, label=f"Limiar Otsu = {otsu_thr}")
        ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax.set_ylim(0, y_cap * 1.04)
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=11.5, color=color, pad=5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Pixels (escala ampliada)", fontsize=9.5)
    ax.grid(alpha=0.25)


# ============================================================================
# FIGURAS REFINADAS (SEM PADDING PRETO, EIXOS NORMALIZADOS, MAIORES)
# ============================================================================
def gerar_dataset_sem_padding() -> None:
    rec_files = sorted((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))
    org_files = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))
    # 4 garrafas e 4 bananas bem orientadas (evitando a última banana rotacionada)
    sel_r = [rec_files[i] for i in [10, len(rec_files) // 3, (2 * len(rec_files)) // 3, len(rec_files) - 15]]
    sel_o = [org_files[i] for i in [10, len(org_files) // 3, (2 * len(org_files)) // 3, len(org_files) - 35]]

    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.2), dpi=300)
    for col, p in enumerate(sel_r):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[0, col].imshow(_square_replicate(im, 320))
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        for sp in axes[0, col].spines.values():
            sp.set_edgecolor(PET_BLUE)
            sp.set_linewidth(1.8)

    for col, p in enumerate(sel_o):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[1, col].imshow(_square_replicate(im, 320))
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        for sp in axes[1, col].spines.values():
            sp.set_edgecolor(BANANA_AMBER)
            sp.set_linewidth(1.8)

    # Títulos horizontais com folga vertical generosa entre fileiras
    fig.text(0.02, 0.965, "Garrafas PET  (n = 288  ·  50,6%)", fontsize=13.5, fontweight="bold", color=PET_BLUE)
    fig.text(0.02, 0.465, "Bananas  (n = 281  ·  49,4%)", fontsize=13.5, fontweight="bold", color=BANANA_AMBER)

    plt.subplots_adjust(left=0.02, right=0.99, top=0.915, bottom=0.02, hspace=0.28, wspace=0.06)
    fig.savefig(GRAF_DIR / "slide_dataset_exemplos.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_roi_evidente(metadados: list[dict], roi_cache: dict) -> None:
    """Escolhe 1 garrafa e 1 banana onde a caixa ROI realmente recorta bastante fundo (<50% da área)."""
    cfg = _cfg()
    best_g, best_b = None, None
    best_ratio_g, best_ratio_b = 1.0, 1.0

    # Amostra 50 imagens espaçadas para ser instantâneo (~3s)
    step = max(1, len(metadados) // 50)
    for m in metadados[::step]:
        p = Path(m["caminho"])
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = executar_pipeline_unificado(img, cfg)
        x, y, rw, rh = res["rect_roi"]
        ratio = (rw * rh) / float(max(h * w, 1))
        if 0.12 <= ratio <= 0.55:
            if m["classe_id"] == 0 and ratio < best_ratio_g:
                best_ratio_g, best_g = ratio, (img, res)
            elif m["classe_id"] == 1 and ratio < best_ratio_b:
                best_ratio_b, best_b = ratio, (img, res)

    if best_g is None:
        img = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "000608.jpg"))
        best_g = (img, executar_pipeline_unificado(img, cfg))
    if best_b is None:
        p = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))[25]
        img = cv2.imread(str(p))
        best_b = (img, executar_pipeline_unificado(img, cfg))

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), dpi=300)
    col_titles = ["1. Imagem Original", "2. Caixa Detectada (ROI)", "3. Recorte Isolado"]
    for r_idx, ((img, res), col) in enumerate([(best_g, PET_BLUE), (best_b, BANANA_AMBER)]):
        orig_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        box_rgb = orig_rgb.copy()
        x, y, rw, rh = res["rect_roi"]
        thick = max(6, int(min(box_rgb.shape[:2]) * 0.018))
        cv2.rectangle(box_rgb, (x, y), (x + rw, y + rh), (46, 111, 94), thick)
        crop_rgb = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB)

        for c_idx, im in enumerate([orig_rgb, box_rgb, crop_rgb]):
            ax = axes[r_idx, c_idx]
            ax.imshow(_square_replicate(im, 320))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=12.5, color=INK, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(EMERALD if c_idx == 1 else col)
                sp.set_linewidth(2.0 if c_idx == 1 else 1.4)

    plt.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(GRAF_DIR / "slide_roi_exemplo.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_gray_vs_V_normalizado() -> None:
    cfg = _cfg()
    img = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "001502.jpg"))
    res = executar_pipeline_unificado(img, cfg)
    roi_bgr = res["roi_bgr_feat"]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    ch_s = _extrair_canal(roi_bgr, "S")
    ch_v = _extrair_canal(roi_bgr, "V")

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.7]})
    axes[0, 0].imshow(_square_replicate(roi_rgb, 320))
    axes[0, 0].set_title("ROI Original (RGB)", fontsize=12, color=INK)
    axes[0, 1].imshow(_square_replicate(gray, 320), cmap="gray")
    axes[0, 1].set_title("Tons de Cinza (Gray)", fontsize=12, color=RED_ACC)
    _plot_hist_truncado(axes[0, 2], gray, RED_ACC, "Histograma — Gray (tons médios comprimidos à esq.)")

    axes[1, 0].imshow(_square_replicate(ch_s, 320), cmap="gray")
    axes[1, 0].set_title("HSV — Canal S (apaga branco/PET)", fontsize=11.5, color=MUTED)
    axes[1, 1].imshow(_square_replicate(ch_v, 320), cmap="gray")
    axes[1, 1].set_title("HSV — Canal V (Escolhido)", fontsize=12, color=EMERALD)
    _plot_hist_truncado(axes[1, 2], ch_v, EMERALD, "Histograma — Canal V (mais espalhado à direita)", xlabel="Intensidade (0 – 255)")

    for r in range(2):
        for c in range(2):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout(h_pad=0.9, w_pad=0.7)
    fig.savefig(GRAF_DIR / "slide_gray_vs_V_hist.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_gama_normalizado() -> None:
    cfg = _cfg()
    img = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "001502.jpg"))
    res = executar_pipeline_unificado(img, cfg)
    roi_bgr = res["roi_bgr_feat"]
    ch_v = _aplicar_prefiltro(_extrair_canal(roi_bgr, "V"), "Mediana", 5)
    ch_g = aplicar_correcao_gama(ch_v, 2.0)

    thr1, m1 = cv2.threshold(ch_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m1 = aplicar_morfologia(corrigir_orientacao_mascara(m1, "Auto (Bordas)")[0], "Fechamento", 11, True)
    thr2, m2 = cv2.threshold(ch_g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m2 = aplicar_morfologia(corrigir_orientacao_mascara(m2, "Auto (Bordas)")[0], "Fechamento", 11, True)

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.0), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.85, 0.95]})
    axes[0, 0].imshow(_square_replicate(ch_v, 300), cmap="gray")
    axes[0, 0].set_title("Sem Gama (γ = 1,0)", fontsize=11.5, color=MUTED)
    _plot_hist_truncado(axes[0, 1], ch_v, MUTED, "Histograma Sem Gama (objeto colado no escuro)", otsu_thr=int(thr1))
    axes[0, 2].imshow(_square_replicate(m1, 300), cmap="gray")
    axes[0, 2].set_title("Máscara (IoU = 0,656)", fontsize=11.5, color=RED_ACC)

    axes[1, 0].imshow(_square_replicate(ch_g, 300), cmap="gray")
    axes[1, 0].set_title("Com Gama (γ = 2,0)", fontsize=11.5, color=EMERALD)
    _plot_hist_truncado(axes[1, 1], ch_g, PET_BLUE, "Histograma Com Gama (vale bimodal aberto)", otsu_thr=int(thr2), xlabel="Intensidade (0 – 255)")
    axes[1, 2].imshow(_square_replicate(m2, 300), cmap="gray")
    axes[1, 2].set_title("Máscara (IoU = 0,986)", fontsize=11.5, color=EMERALD)

    for r in range(2):
        for c in (0, 2):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout(h_pad=0.9, w_pad=0.7)
    fig.savefig(GRAF_DIR / "slide_gama_hist_norm.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_filtros_comparativo() -> None:
    cfg = _cfg()
    img = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "000608.jpg"))
    res = executar_pipeline_unificado(img, cfg)
    ch_v = _extrair_canal(res["roi_bgr_feat"], "V")
    # Zoom no corpo da garrafa (onde há reflexos/estrias)
    h, w = ch_v.shape
    crop = ch_v[int(h * 0.25) : int(h * 0.72), int(w * 0.22) : int(w * 0.78)]

    f_med = _aplicar_prefiltro(crop, "Mediana", 5)
    f_gau = _aplicar_prefiltro(crop, "Gaussiano", 5)
    f_bil = _aplicar_prefiltro(crop, "Bilateral", 5)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), dpi=300)
    panels = [
        (crop, "Canal V Bruto\n(Ruído e reflexos)", INK),
        (f_med, "Mediana 5×5 (Escolhido)\nPreserva bordas, limpa picos", EMERALD),
        (f_gau, "Gaussiano 5×5\nSuaviza, mas borra bordas", PET_BLUE),
        (f_bil, "Bilateral 5×5\nPreserva borda, mais lento", BANANA_AMBER),
    ]
    for ax, (im, title, col) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=11.0, color=col, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col if col == EMERALD else "#D8D2C5")
            sp.set_linewidth(2.0 if col == EMERALD else 1.0)

    plt.tight_layout(w_pad=0.7)
    fig.savefig(GRAF_DIR / "slide_filtros_comparativo.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_4_segmentadores_justo() -> str:
    """Seleciona uma garrafa/banana onde GrabCut pega detalhes e Watershed mostra comportamento típico."""
    cfg = _cfg()
    # Candidatas reais com fundo mais texturizado/variado onde GrabCut e Watershed se diferenciam bem
    cands = [
        RAIZ / "dataset" / "reciclavel" / "001502.jpg",
        RAIZ / "dataset" / "reciclavel" / "000608.jpg",
    ]
    # Adiciona 6 imagens de bancada (com fundo cinza/tecido)
    for p in sorted((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))[80:160:15]:
        cands.append(p)

    best_p = cands[0]
    best_score = -1.0
    best_pack = None

    for p in cands:
        img = cv2.imread(str(p))
        if img is None:
            continue
        res = executar_pipeline_unificado(img, cfg)
        roi_bgr = res["roi_bgr_feat"]
        ch_v = aplicar_correcao_gama(_aplicar_prefiltro(_extrair_canal(roi_bgr, "V"), "Mediana", 5), 2.0)

        t0 = time.perf_counter()
        _, m_otsu = cv2.threshold(ch_v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m_otsu = corrigir_orientacao_mascara(m_otsu, "Auto (Bordas)")[0]
        t_otsu = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_adap = cv2.adaptiveThreshold(ch_v, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
        m_adap = corrigir_orientacao_mascara(m_adap, "Auto (Bordas)")[0]
        t_adap = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_wat = aplicar_watershed(roi_bgr, m_otsu)
        t_wat = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        m_grab = aplicar_grabcut(roi_bgr, iter_count=3)
        t_grab = (time.perf_counter() - t0) * 1000.0

        # Queremos GrabCut com boa cobertura (15-65%) e Otsu bom (15-65%)
        cov_g = float((m_grab > 0).mean())
        cov_o = float((m_otsu > 0).mean())
        if 0.15 <= cov_g <= 0.65 and 0.15 <= cov_o <= 0.65:
            # Pontua pela qualidade do GrabCut (semelhante ao Otsu, mostrando que GrabCut funciona bem mas é lento!)
            inter = np.logical_and(m_grab > 0, m_otsu > 0).sum()
            union = np.logical_or(m_grab > 0, m_otsu > 0).sum()
            sim = inter / max(union, 1)
            if sim > best_score:
                best_score = sim
                best_p = p
                best_pack = (roi_bgr, m_otsu, t_otsu, m_adap, t_adap, m_wat, t_wat, m_grab, t_grab)

    roi_bgr, m_otsu, t_otsu, m_adap, t_adap, m_wat, t_wat, m_grab, t_grab = best_pack
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.6), dpi=300)
    panels = [
        (_square_replicate(roi_rgb, 300), f"ROI Original\n({best_p.name})", None, INK),
        (_square_replicate(m_otsu, 300), f"1. Otsu (Escolhido)\n~{t_otsu:.1f} ms — rápido e limpo", "gray", EMERALD),
        (_square_replicate(m_adap, 300), f"2. Adaptativa\n~{t_adap:.1f} ms — fragmentada", "gray", RED_ACC),
        (_square_replicate(m_wat, 300), f"3. Watershed\n~{t_wat:.1f} ms — vaza / super-seg.", "gray", BANANA_AMBER),
        (_square_replicate(m_grab, 300), f"4. GrabCut\n~{t_grab:.0f} ms — detalhado, lento", "gray", PET_BLUE),
    ]
    for ax, (im, title, cm, col) in zip(axes, panels):
        ax.imshow(im, cmap=cm)
        ax.set_title(title, fontsize=10.8, color=col, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col if col == EMERALD else "#D8D2C5")
            sp.set_linewidth(2.2 if col == EMERALD else 1.0)

    plt.tight_layout(w_pad=0.65)
    fig.savefig(GRAF_DIR / "slide_4_segmentadores.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)
    return best_p.name


def gerar_compacidade_2x2() -> None:
    """Grade 2x2 grande: Círculo (4π), Garrafa lisa, Retângulo fino (Banana reta) e Arco (Banana curva)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2), dpi=300)

    def _draw_shape(ax, mask: np.ndarray, title: str, color_hex: str):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        comp = (perim ** 2) / max(area, 1.0)
        # Render limpo em fundo branco com contorno colorido
        rgb = np.full((*mask.shape, 3), 255, dtype=np.uint8)
        hex_c = color_hex.lstrip("#")
        col_rgb = tuple(int(hex_c[i : i + 2], 16) for i in (0, 2, 4))
        soft_rgb = tuple(int(255 - (255 - v) * 0.28) for v in col_rgb)
        rgb[mask > 0] = soft_rgb
        cv2.drawContours(rgb, [c], -1, col_rgb, 3)
        ax.imshow(rgb)
        ax.set_title(f"{title}\nP² / A = {comp:.1f}   (Área ≈ {int(area):,} px²)", fontsize=12.5, color=color_hex, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(color_hex)
            sp.set_linewidth(1.8)

    # 1. Círculo (Área ~ 10.000 px², r = 56)
    m1 = np.zeros((220, 320), dtype=np.uint8)
    cv2.circle(m1, (160, 110), 56, 255, -1)
    _draw_shape(axes[0, 0], m1, "1. Círculo Perfeito (Mínimo Teórico ≈ 12,6)", EMERALD)

    # 2. Garrafa lisa (mesma área ~ 10.000 px²)
    m2 = np.zeros((220, 320), dtype=np.uint8)
    cv2.rectangle(m2, (124, 58), (196, 185), 255, -1)
    cv2.rectangle(m2, (144, 34), (176, 62), 255, -1)
    _draw_shape(axes[0, 1], m2, "2. Silhueta de Garrafa (Compacta)", PET_BLUE)

    # 3. Retângulo fino (Banana reta — mesma área ~ 10.000 px²)
    m3 = np.zeros((220, 320), dtype=np.uint8)
    cv2.rectangle(m3, (50, 88), (270, 133), 255, -1)
    _draw_shape(axes[1, 0], m3, "3. Forma Alongada (Banana Reta)", BANANA_AMBER)

    # 4. Arco curvo (Banana curva)
    m4 = np.zeros((220, 320), dtype=np.uint8)
    cv2.ellipse(m4, (160, 170), (110, 100), 0, 205, 335, 255, 34)
    _draw_shape(axes[1, 1], m4, "4. Arco Curvo com Pontas (Banana Curva)", RED_ACC)

    plt.tight_layout(h_pad=1.0, w_pad=0.9)
    fig.savefig(GRAF_DIR / "slide_compacidade_2x2.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_chain_pratico_limpo(metadados: list[dict], ious: np.ndarray, y: np.ndarray) -> None:
    """Usa 1 garrafa e 1 banana com IoU altíssimo (máscara 100% certinha) + todos os 8 ângulos no eixo X."""
    cfg = _cfg()
    idx_g = np.where(y == 0)[0]
    idx_b = np.where(y == 1)[0]
    best_g = idx_g[np.argmax(ious[idx_g])]
    best_b = idx_b[np.argmax(ious[idx_b])]

    img_g = cv2.imread(str(metadados[best_g]["caminho"]))
    img_b = cv2.imread(str(metadados[best_b]["caminho"]))
    res_g = executar_pipeline_unificado(img_g, cfg)
    res_b = executar_pipeline_unificado(img_b, cfg)

    vec_g = extrair_vetor_caracteristicas(res_g["roi_bgr_feat"], res_g["mask_feat"], extratores=("chain_inv",)) * 100.0
    vec_b = extrair_vetor_caracteristicas(res_b["roi_bgr_feat"], res_b["mask_feat"], extratores=("chain_inv",)) * 100.0

    def _draw_clean_contour(res, color_rgb):
        vis = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB).copy()
        cnts, _ = cv2.findContours(res["mask_feat"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            cv2.drawContours(vis, [c], -1, color_rgb, 5)
        return _square_replicate(vis, 320)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 2.0]})
    axes[0].imshow(_draw_clean_contour(res_g, (30, 78, 121)))
    axes[0].set_title(f"Garrafa PET (Contorno Limpo)\nPassos retos (0°): {vec_g[0]:.1f}%", fontsize=11.5, color=PET_BLUE, pad=6)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(_draw_clean_contour(res_b, (201, 138, 26)))
    axes[1].set_title(f"Banana Curva (Contorno Limpo)\nGiros (±45°): {vec_b[1] + vec_b[7]:.1f}%", fontsize=11.5, color=BANANA_AMBER, pad=6)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    bins = np.arange(8)
    w = 0.38
    axes[2].bar(bins - w / 2, vec_g, width=w, label="Garrafa PET", color=PET_BLUE, alpha=0.92)
    axes[2].bar(bins + w / 2, vec_b, width=w, label="Banana", color=BANANA_AMBER, alpha=0.92)
    axes[2].set_xticks(bins)
    axes[2].set_xticklabels(
        ["0\n(0°\nReto)", "1\n(+45°)", "2\n(+90°)", "3\n(+135°)", "4\n(180°)", "5\n(-135°)", "6\n(-90°)", "7\n(-45°)"],
        fontsize=9.2,
    )
    axes[2].set_ylabel("Frequência no contorno (%)", fontsize=10.5)
    axes[2].set_title("Passos da 'Formiguinha' na Borda (8 Ângulos de Giro)", fontsize=11.8, color=INK, pad=6)
    axes[2].legend(frameon=True, fontsize=10)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=0.9)
    fig.savefig(GRAF_DIR / "slide_chain_pratico.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_hu_exemplo_real(metadados: list[dict], ious: np.ndarray, y: np.ndarray) -> None:
    """Slide 17B: Exemplo prático de 1 Garrafa vs. 1 Banana com valores geométricos de Hu_1, Hu_4, Hu_5."""
    cfg = _cfg()
    idx_g = np.where(y == 0)[0]
    idx_b = np.where(y == 1)[0]
    best_g = idx_g[np.argmax(ious[idx_g])]
    best_b = idx_b[np.argmax(ious[idx_b])]

    res_g = executar_pipeline_unificado(cv2.imread(str(metadados[best_g]["caminho"])), cfg)
    res_b = executar_pipeline_unificado(cv2.imread(str(metadados[best_b]["caminho"])), cfg)

    hu_g = extrair_vetor_caracteristicas(res_g["roi_bgr_feat"], res_g["mask_feat"], extratores=("hu",))
    hu_b = extrair_vetor_caracteristicas(res_b["roi_bgr_feat"], res_b["mask_feat"], extratores=("hu",))

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.85]})
    axes[0].imshow(_square_replicate(res_g["mask_feat"], 320), cmap="gray")
    axes[0].set_title("Garrafa PET (Simétrica)\nMassa concentrada no eixo", fontsize=11.5, color=PET_BLUE, pad=6)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(_square_replicate(res_b["mask_feat"], 320), cmap="gray")
    axes[1].set_title("Banana (Assimétrica)\nCurvatura desloca a massa", fontsize=11.5, color=BANANA_AMBER, pad=6)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    # Mostra os 3 momentos mantidos (Hu_1, Hu_4, Hu_5) lado a lado
    sel = [0, 3, 4]
    labels = ["Hu 1\n(Espalhamento\nglobal)", "Hu 4\n(Assimetria\nde massa)", "Hu 5\n(Assimetria\ncom sinal)"]
    vals_g = [hu_g[i] for i in sel]
    vals_b = [hu_b[i] for i in sel]
    x = np.arange(3)
    w = 0.36
    axes[2].bar(x - w / 2, vals_g, width=w, label="Garrafa PET", color=PET_BLUE)
    axes[2].bar(x + w / 2, vals_b, width=w, label="Banana", color=BANANA_AMBER)
    axes[2].axhline(0, color=MUTED, linewidth=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=10)
    axes[2].set_ylabel("Valor logarítmico preservando sinal", fontsize=10)
    axes[2].set_title("Momentos Escolhidos: Garrafa vs. Banana", fontsize=11.8, color=INK, pad=6)
    axes[2].legend(frameon=True, fontsize=10)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=0.9)
    fig.savefig(GRAF_DIR / "slide_hu_exemplo_real.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_textura_glcm_e_lbp(metadados: list[dict], ious: np.ndarray, y: np.ndarray) -> None:
    """Gera 2 figuras separadas: slide_glcm_explicacao.png (4 propriedades) e slide_lbp_explicacao.png."""
    cfg = _cfg()
    idx_g = np.where(y == 0)[0]
    idx_b = np.where(y == 1)[0]
    best_g = idx_g[np.argmax(ious[idx_g])]
    best_b = idx_b[np.argmax(ious[idx_b])]

    res_g = executar_pipeline_unificado(cv2.imread(str(metadados[best_g]["caminho"])), cfg)
    res_b = executar_pipeline_unificado(cv2.imread(str(metadados[best_b]["caminho"])), cfg)

    har_g = extrair_vetor_caracteristicas(res_g["roi_bgr_feat"], res_g["mask_feat"], extratores=("haralick",))
    har_b = extrair_vetor_caracteristicas(res_b["roi_bgr_feat"], res_b["mask_feat"], extratores=("haralick",))
    lbp_g = extrair_vetor_caracteristicas(res_g["roi_bgr_feat"], res_g["mask_feat"], extratores=("lbp_roi",))
    lbp_b = extrair_vetor_caracteristicas(res_b["roi_bgr_feat"], res_b["mask_feat"], extratores=("lbp_roi",))

    # --- Figura 18A: GLCM (Garrafa + Banana + 4 propriedades normalizadas) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.9]})
    gray_g = np.where(res_g["mask_feat"] > 0, _extrair_canal(res_g["roi_bgr_feat"], "V"), 0)
    gray_b = np.where(res_b["mask_feat"] > 0, _extrair_canal(res_b["roi_bgr_feat"], "V"), 0)

    axes[0].imshow(_square_replicate(gray_g, 300), cmap="gray")
    axes[0].set_title("Garrafa PET (ROI Mascarada)\nReflexos e transições bruscas", fontsize=11, color=PET_BLUE)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(_square_replicate(gray_b, 300), cmap="gray")
    axes[1].set_title("Banana (ROI Mascarada)\nCasca orgânica e manchas", fontsize=11, color=BANANA_AMBER)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    # Normaliza cada propriedade pelo máximo entre as duas para comparação visual clara
    prop_names = ["Contraste", "Homogeneidade", "Energia\n(Uniform.)", "Correlação"]
    vals_g = np.array(har_g[:4], dtype=float)
    vals_b = np.array(har_b[:4], dtype=float)
    denom = np.maximum(np.maximum(np.abs(vals_g), np.abs(vals_b)), 1e-6)
    x = np.arange(4)
    w = 0.36
    axes[2].bar(x - w / 2, vals_g / denom, width=w, label="Garrafa PET", color=PET_BLUE)
    axes[2].bar(x + w / 2, vals_b / denom, width=w, label="Banana", color=BANANA_AMBER)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(prop_names, fontsize=10)
    axes[2].set_ylabel("Intensidade relativa (normalizada)", fontsize=9.8)
    axes[2].set_title("As 4 Propriedades da GLCM (Exemplo Real)", fontsize=11.5, color=INK)
    axes[2].legend(frameon=True, fontsize=9.8)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=0.85)
    fig.savefig(GRAF_DIR / "slide_glcm_explicacao.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)

    # --- Figura 18B: LBP Uniforme (Mapas LBP + Histograma comparativo) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.9]})
    mg_v = _extrair_canal(res_g["roi_bgr_feat"], "V")
    mb_v = _extrair_canal(res_b["roi_bgr_feat"], "V")
    map_g = np.where(res_g["mask_feat"] > 0, local_binary_pattern(mg_v, 8, 1, method="uniform"), np.nan)
    map_b = np.where(res_b["mask_feat"] > 0, local_binary_pattern(mb_v, 8, 1, method="uniform"), np.nan)

    axes[0].imshow(map_g, cmap="viridis")
    axes[0].set_title("Mapa LBP — Garrafa PET", fontsize=11.5, color=PET_BLUE)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(map_b, cmap="viridis")
    axes[1].set_title("Mapa LBP — Banana", fontsize=11.5, color=BANANA_AMBER)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    bins = np.arange(len(lbp_g))
    w = 0.38
    axes[2].bar(bins - w / 2, lbp_g * 100.0, width=w, label="Garrafa PET", color=PET_BLUE)
    axes[2].bar(bins + w / 2, lbp_b * 100.0, width=w, label="Banana", color=BANANA_AMBER)
    axes[2].set_xticks(bins)
    axes[2].set_xticklabels([f"P{i}" for i in bins], fontsize=9.5)
    axes[2].set_ylabel("Frequência na máscara (%)", fontsize=10)
    axes[2].set_title("Histograma dos Padrões Locais (LBP Uniforme)", fontsize=11.5, color=INK)
    axes[2].legend(frameon=True, fontsize=9.8)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=0.85)
    fig.savefig(GRAF_DIR / "slide_lbp_explicacao.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


def gerar_escadinha_acuracia(X_full: np.ndarray, y: np.ndarray, ious: np.ndarray, nomes_all: list[str]) -> list[dict]:
    """Regenera a Escadinha em Acurácia (%) com rótulos legíveis em português e fontes grandes."""
    degraus = []
    acc_means, acc_stds = [], []

    for k in range(1, len(ESCADINHA_15) + 1):
        cols = [nomes_all.index(f) for f in ESCADINHA_15[:k]]
        res = _avaliar_svm(X_full[:, cols], y, ious, filtro_iou=0.25)
        degraus.append({"k": k, "feature": ESCADINHA_15[k - 1], "acc_mean": res["acc_mean"], "acc_std": res["acc_std"], "erros": res["erros"]})
        acc_means.append(res["acc_mean"])
        acc_stds.append(res["acc_std"])

    fig, ax = plt.subplots(figsize=(14.4, 5.4), dpi=300)
    xs = np.arange(1, len(ESCADINHA_15) + 1)
    ax.errorbar(xs, acc_means, yerr=acc_stds, fmt="-o", color=PET_BLUE, ecolor=PET_BLUE, elinewidth=1.4, capsize=4, linewidth=2.4, markersize=7, alpha=0.9, label="Acurácia Média ± DP (5-Fold SVM)")

    # Destaca degrau 6 (menor DP) e degrau 13 (escolhido)
    ax.scatter([6], [acc_means[5]], color=BANANA_AMBER, s=135, zorder=5, label=f"6 features: menor variação ({acc_means[5]:.1f}% ± {acc_stds[5]:.1f}%)")
    ax.scatter([13], [acc_means[12]], color=EMERALD, s=165, zorder=6, label=f"13 features (Escolhido): {acc_means[12]:.2f}% ± {acc_stds[12]:.2f}%")

    for x_i, m_i in zip(xs, acc_means):
        ax.text(x_i, m_i + 0.55, f"{m_i:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=EMERALD if x_i == 13 else INK)

    ax.set_xticks(xs)
    ax.set_xticklabels(ESCADINHA_LABELS_PT, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Acurácia — 5-Fold CV (%)", fontsize=11.5, fontweight="bold")
    ax.set_title("Seleção Enxuta: Evolução da Acurácia a Cada Atributo Adicionado (n = 569)", fontsize=13.5, color=INK, pad=10)
    ax.set_ylim(min(acc_means) - 3.5, max(acc_means) + 4.5)
    ax.grid(alpha=0.28)
    ax.legend(loc="lower right", fontsize=10.2, frameon=True)

    plt.tight_layout()
    fig.savefig(GRAF_DIR / "slide_escadinha_acuracia.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)
    return degraus


def main() -> None:
    t0 = time.perf_counter()
    roi_cache: dict = {}

    print("[1/6] Extraindo base oficial (Mediana 5x5, 11x11 + Fill, todos extratores)...")
    ds_base = extrair_dataset_pipeline(cfg_pipeline=_cfg("Mediana", 11, True), extratores=EXTRATORES_FULL, roi_cache=roi_cache, n_aug=3)
    nomes_all = nomes_features(EXTRATORES_FULL)
    idx_13 = [nomes_all.index(f) for f in FEATURES_13D]
    idx_forma = [i for i, n in enumerate(nomes_all) if n in ("Solidez", "Compacidade", "ChainDiff_0", "ChainDiff_1", "ChainDiff_2", "ChainDiff_7", "Hu_1", "Hu_4", "Hu_5")]
    idx_tex = [i for i, n in enumerate(nomes_all) if n.startswith("Har_") or n.startswith("LBP_")]

    X_full = ds_base["X_pipe"]
    X_full_aug = ds_base["X_pipe_aug"]
    y = ds_base["y"]
    ious = np.array(ds_base["ious"], dtype=float)
    y_aug = ds_base["y_aug"]
    orig_idx = ds_base["orig_idx_aug"]
    metadados = ds_base["metadados"]

    print("[2/6] E1 — Filtros (Mediana vs. Gaussiano vs. Bilateral)...")
    e1_filtros = {}
    for flt in ("Mediana", "Gaussiano", "Bilateral"):
        if flt == "Mediana":
            ds_f = ds_base
        else:
            ds_f = extrair_dataset_pipeline(cfg_pipeline=_cfg(flt, 11, True), extratores=EXTRATORES_FULL, roi_cache=roi_cache, n_aug=0)
        ious_f = np.array(ds_f["ious"], dtype=float)
        m_f = _avaliar_svm(ds_f["X_pipe"][:, idx_13], ds_f["y"], ious_f)
        m_f["iou_all"] = round(float(np.mean(ious_f)), 4)
        m_f["tempo_pipe_ms"] = round(float(np.mean(ds_f["tempos_ms"])), 1)
        e1_filtros[flt] = m_f

    print("[3/6] E2 — Varredura de Kernels (Otsu puro, 5x5..19x19 + Fill) com IoU + Classificação...")
    e2_kernels = {}
    for lbl, op, ks, rf in [
        ("Otsu puro", "Nenhuma", 1, False),
        ("5x5 + Fill", "Fechamento", 5, True),
        ("11x11 + Fill", "Fechamento", 11, True),
        ("15x15 + Fill", "Fechamento", 15, True),
        ("19x19 + Fill", "Fechamento", 19, True),
    ]:
        if lbl == "11x11 + Fill":
            ds_k = ds_base
        else:
            ds_k = extrair_dataset_pipeline(cfg_pipeline=_cfg("Mediana", ks, rf, op), extratores=EXTRATORES_FULL, roi_cache=roi_cache, n_aug=0)
        ious_k = np.array(ds_k["ious"], dtype=float)
        m_k = _avaliar_svm(ds_k["X_pipe"][:, idx_13], ds_k["y"], ious_k)
        m_k["iou_all"] = round(float(np.mean(ious_k)), 4)
        m_k["iou_garrafa"] = round(float(np.mean(ious_k[ds_k["y"] == 0])), 4)
        m_k["iou_banana"] = round(float(np.mean(ious_k[ds_k["y"] == 1])), 4)
        e2_kernels[lbl] = m_k

    print("[4/6] E3 (Bifurcação), E4 (Poda) e E5 (Ablação ChainDiff_7)...")
    e3_bifurcacao = {
        "so_forma_com_mascara": _avaliar_svm(X_full[:, idx_forma], y, ious),
        "so_textura_com_mascara": _avaliar_svm(X_full[:, idx_tex], y, ious),
        "bifurcacao_13d": _avaliar_svm(X_full[:, idx_13], y, ious),
    }

    idx_exc = nomes_all.index("Excentricidade")
    idx_ar = nomes_all.index("AspectRatio_MinRect")
    idx_cd_zero = [nomes_all.index(f) for f in ("ChainDiff_3", "ChainDiff_4", "ChainDiff_5")]
    e4_poda = {
        "base_13d": _avaliar_svm(X_full[:, idx_13], y, ious),
        "13d_mais_excentricidade": _avaliar_svm(X_full[:, idx_13 + [idx_exc]], y, ious),
        "13d_mais_aspect_ratio": _avaliar_svm(X_full[:, idx_13 + [idx_ar]], y, ious),
        "13d_mais_bins_zerados_chain": _avaliar_svm(X_full[:, idx_13 + idx_cd_zero], y, ious),
    }

    idx_sem_cd7 = [nomes_all.index(f) for f in FEATURES_13D if f != "ChainDiff_7"]
    e5_ablacao_cd7 = {
        "13d_com_cd7_sem_aug": _avaliar_svm(X_full[:, idx_13], y, ious),
        "12d_sem_cd7_sem_aug": _avaliar_svm(X_full[:, idx_sem_cd7], y, ious),
        "13d_com_cd7_com_aug": _avaliar_svm(X_full[:, idx_13], y, ious, X_full_aug[:, idx_13], y_aug, orig_idx),
        "12d_sem_cd7_com_aug": _avaliar_svm(X_full[:, idx_sem_cd7], y, ious, X_full_aug[:, idx_sem_cd7], y_aug, orig_idx),
    }

    # Salva imediatamente os experimentos E1..E5 antes de gerar figuras!
    partial_out = {
        "n_imagens": int(len(y)),
        "e1_filtros": e1_filtros,
        "e2_kernels": e2_kernels,
        "e3_bifurcacao": e3_bifurcacao,
        "e4_poda": e4_poda,
        "e5_ablacao_cd7": e5_ablacao_cd7,
    }
    OUT_JSON.write_text(json.dumps(partial_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[5/6] Gerando todas as figuras refinadas (300 DPI)...")
    gerar_dataset_sem_padding()
    gerar_roi_evidente(metadados, roi_cache)
    gerar_gray_vs_V_normalizado()
    gerar_gama_normalizado()
    gerar_filtros_comparativo()
    img_seg_escolhida = gerar_4_segmentadores_justo()
    gerar_compacidade_2x2()
    gerar_chain_pratico_limpo(metadados, ious, y)
    gerar_hu_exemplo_real(metadados, ious, y)
    gerar_textura_glcm_e_lbp(metadados, ious, y)

    print("[6/6] Regenerando Escadinha em Acurácia (%)...")
    degraus = gerar_escadinha_acuracia(X_full, y, ious, nomes_all)

    out = {
        "n_imagens": int(len(y)),
        "e1_filtros": e1_filtros,
        "e2_kernels": e2_kernels,
        "e3_bifurcacao": e3_bifurcacao,
        "e4_poda": e4_poda,
        "e5_ablacao_cd7": e5_ablacao_cd7,
        "e6_img_4_segmentadores": img_seg_escolhida,
        "escadinha_acuracia": degraus,
        "tempo_total_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
