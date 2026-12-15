"""
Gera as 5 figuras refinadas para projeção (Rodada 2):
  1. slide_dataset_exemplos.png   — 8 fotos padronizadas (1:1) + legendas horizontais
  2. slide_roi_exemplo.png        — exemplo visual prático: Original -> Caixa ROI -> Recorte
  3. slide_gray_vs_V_hist.png     — Tons de Cinza (Gray) + Hist vs. HSV Canal V + Hist
  4. slide_bifurcacao_exemplos.png — Original + Ramo Forma + Ramo Textura (Garrafa e Banana)
  5. slide_chain_pratico.png      — Contorno real (Garrafa + Banana) + perfil ChainDiff
"""

from __future__ import annotations

import os
import sys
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

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.segmentacao import _extrair_canal, executar_pipeline_unificado
from src.esteira.presets import _cfg_canal_v

GRAF_DIR = RAIZ / "resultados" / "graficos"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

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


def _cfg_oficial() -> dict:
    cfg = _cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=512, morf_ksize=11)
    cfg["modo_roi"] = "YOLO + Fallback PDI"
    cfg["region_filling"] = True
    cfg["resize_pos"] = "antes_seg"
    return cfg


def _square_letterbox(img_rgb: np.ndarray, size: int = 320, bg=(24, 26, 30)) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), bg, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _square_gray(img_gray: np.ndarray, size: int = 320, bg: int = 0) -> np.ndarray:
    h, w = img_gray.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), bg, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


# 1. Dataset: 8 fotos 1:1 uniformes + títulos horizontais por fileira
def gerar_dataset_uniforme() -> None:
    rec_files = sorted((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))
    org_files = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))
    idx_r = [10, len(rec_files) // 3, (2 * len(rec_files)) // 3, len(rec_files) - 15]
    idx_o = [10, len(org_files) // 3, (2 * len(org_files)) // 3, len(org_files) - 15]
    sel_r = [rec_files[i] for i in idx_r]
    sel_o = [org_files[i] for i in idx_o]

    fig, axes = plt.subplots(2, 4, figsize=(11.6, 6.0), dpi=300)
    for col, p in enumerate(sel_r):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[0, col].imshow(_square_letterbox(im, 320))
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        for sp in axes[0, col].spines.values():
            sp.set_edgecolor(PET_BLUE)
            sp.set_linewidth(1.8)

    for col, p in enumerate(sel_o):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        axes[1, col].imshow(_square_letterbox(im, 320))
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        for sp in axes[1, col].spines.values():
            sp.set_edgecolor(BANANA_AMBER)
            sp.set_linewidth(1.8)

    # Títulos horizontais limpos acima de cada fileira
    fig.text(0.02, 0.96, "Garrafas PET  (n = 288  ·  50,6%)", fontsize=13.5, fontweight="bold", color=PET_BLUE)
    fig.text(0.02, 0.48, "Bananas  (n = 281  ·  49,4%)", fontsize=13.5, fontweight="bold", color=BANANA_AMBER)

    plt.subplots_adjust(left=0.02, right=0.99, top=0.91, bottom=0.02, hspace=0.22, wspace=0.06)
    fig.savefig(GRAF_DIR / "slide_dataset_exemplos.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# 2. ROI visual: Original -> Caixa ROI -> Recorte Limpo (Garrafa + Banana)
def gerar_roi_exemplo() -> None:
    cfg = _cfg_oficial()
    img_g = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "000608.jpg"))
    org_p = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))[25]
    img_b = cv2.imread(str(org_p))

    res_g = executar_pipeline_unificado(img_g, cfg)
    res_b = executar_pipeline_unificado(img_b, cfg)

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2), dpi=300)
    rows = [
        (img_g, res_g, "Garrafa PET", PET_BLUE),
        (img_b, res_b, "Banana", BANANA_AMBER),
    ]
    col_titles = ["1. Imagem Original", "2. Detecção da Caixa (ROI)", "3. Recorte Isolado"]

    for r_idx, (img, res, lbl, col) in enumerate(rows):
        orig_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        box_rgb = orig_rgb.copy()
        x, y, rw, rh = res["rect_roi"]
        thick = max(4, int(min(box_rgb.shape[:2]) * 0.012))
        cv2.rectangle(box_rgb, (x, y), (x + rw, y + rh), (46, 111, 94), thick)
        crop_rgb = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB)

        for c_idx, im in enumerate([orig_rgb, box_rgb, crop_rgb]):
            ax = axes[r_idx, c_idx]
            ax.imshow(_square_letterbox(im, 320))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=12.5, color=INK, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(EMERALD if c_idx == 1 else col)
                sp.set_linewidth(2.0 if c_idx == 1 else 1.3)

    plt.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(GRAF_DIR / "slide_roi_exemplo.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# 3. Gray vs. HSV Canal V + Histogramas lado a lado
def gerar_gray_vs_V_hist() -> None:
    cfg = _cfg_oficial()
    img = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "001502.jpg"))
    res = executar_pipeline_unificado(img, cfg)
    roi_bgr = res["roi_bgr_feat"]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    ch_v = _extrair_canal(roi_bgr, "V")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.55]})

    # Linha 1: Original | Gray | Histograma Gray
    axes[0, 0].imshow(_square_letterbox(roi_rgb, 320))
    axes[0, 0].set_title("ROI Original (RGB)", fontsize=12, color=INK)
    axes[0, 1].imshow(_square_gray(gray, 320), cmap="gray")
    axes[0, 1].set_title("Tons de Cinza (Gray)", fontsize=12, color="#A33B2E")
    axes[0, 2].hist(gray.ravel(), bins=64, range=(0, 255), color="#A33B2E", alpha=0.75)
    axes[0, 2].set_title("Histograma — Gray (tons médios comprimidos)", fontsize=11.5, color="#A33B2E")
    axes[0, 2].set_xlim(0, 255)
    axes[0, 2].set_ylabel("Pixels")
    axes[0, 2].grid(alpha=0.25)

    # Linha 2: Canal S (alerta) | Canal V (escolhido) | Histograma Canal V
    ch_s = _extrair_canal(roi_bgr, "S")
    axes[1, 0].imshow(_square_gray(ch_s, 320), cmap="gray")
    axes[1, 0].set_title("HSV — Canal S (apaga branco/PET)", fontsize=11.5, color=MUTED)
    axes[1, 1].imshow(_square_gray(ch_v, 320), cmap="gray")
    axes[1, 1].set_title("HSV — Canal V (Escolhido)", fontsize=12, color=EMERALD)
    axes[1, 2].hist(ch_v.ravel(), bins=64, range=(0, 255), color=EMERALD, alpha=0.80)
    axes[1, 2].set_title("Histograma — Canal V (maior separação fundo/objeto)", fontsize=11.5, color=EMERALD)
    axes[1, 2].set_xlim(0, 255)
    axes[1, 2].set_xlabel("Intensidade (0 – 255)")
    axes[1, 2].set_ylabel("Pixels")
    axes[1, 2].grid(alpha=0.25)

    for r in range(2):
        for c in range(2):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout(h_pad=0.9, w_pad=0.7)
    fig.savefig(GRAF_DIR / "slide_gray_vs_V_hist.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# 4. Bifurcação: Original + Ramo Forma + Ramo Textura (Garrafa e Banana)
def gerar_bifurcacao_com_original() -> None:
    cfg = _cfg_oficial()
    img_g = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "000608.jpg"))
    org_p = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))[25]
    img_b = cv2.imread(str(org_p))

    res_g = executar_pipeline_unificado(img_g, cfg)
    res_b = executar_pipeline_unificado(img_b, cfg)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2), dpi=300)
    rows = [
        (res_g, "Garrafa PET", PET_BLUE),
        (res_b, "Banana", BANANA_AMBER),
    ]
    col_titles = ["1. ROI Original", "2. Ramo Forma (Máscara Binária)", "3. Ramo Textura (Cinza Mascarada)"]

    for r_idx, (res, lbl, col) in enumerate(rows):
        roi_rgb = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB)
        gray = _extrair_canal(res["roi_bgr_feat"], "V")
        mask = res["mask_feat"]
        tex = np.where(mask > 0, gray, 0)

        axes[r_idx, 0].imshow(_square_letterbox(roi_rgb, 320))
        axes[r_idx, 1].imshow(_square_gray(mask, 320), cmap="gray")
        axes[r_idx, 2].imshow(_square_gray(tex, 320), cmap="gray")

        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=12.5, color=[INK, PET_BLUE, BANANA_AMBER][c_idx], pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor([INK, PET_BLUE, BANANA_AMBER][c_idx])
                sp.set_linewidth(1.8)

    plt.tight_layout(h_pad=0.7, w_pad=0.7)
    fig.savefig(GRAF_DIR / "slide_bifurcacao_exemplos.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


# 5. Chain Code Diferencial prático aplicado ao projeto (Garrafa + Banana + barras)
def gerar_chain_pratico() -> None:
    cfg = _cfg_oficial()
    img_g = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "000608.jpg"))
    org_p = sorted((RAIZ / "dataset" / "organico").glob("*.jpg"))[25]
    img_b = cv2.imread(str(org_p))

    res_g = executar_pipeline_unificado(img_g, cfg)
    res_b = executar_pipeline_unificado(img_b, cfg)

    vec_g = extrair_vetor_caracteristicas(res_g["roi_bgr_feat"], res_g["mask_feat"], extratores=("chain_inv",)) * 100.0
    vec_b = extrair_vetor_caracteristicas(res_b["roi_bgr_feat"], res_b["mask_feat"], extratores=("chain_inv",)) * 100.0

    def _draw_contour(res, color_rgb):
        vis = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB).copy()
        cnts, _ = cv2.findContours(res["mask_feat"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            cv2.drawContours(vis, [c], -1, color_rgb, 4)
        return _square_letterbox(vis, 320)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.85]})

    axes[0].imshow(_draw_contour(res_g, (30, 78, 121)))
    axes[0].set_title(f"Garrafa PET\nTrechos retos (Bin 0): {vec_g[0]:.1f}%", fontsize=11.5, color=PET_BLUE, pad=6)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(_draw_contour(res_b, (201, 138, 26)))
    axes[1].set_title(f"Banana Curva\nGiros (Bins 1+7): {vec_b[1] + vec_b[7]:.1f}%", fontsize=11.5, color=BANANA_AMBER, pad=6)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    bins = np.arange(8)
    w = 0.38
    axes[2].bar(bins - w / 2, vec_g, width=w, label="Garrafa PET", color=PET_BLUE, alpha=0.9)
    axes[2].bar(bins + w / 2, vec_b, width=w, label="Banana", color=BANANA_AMBER, alpha=0.9)
    axes[2].set_xticks(bins)
    axes[2].set_xticklabels(["0\n(Reto)", "1\n(+45°)", "2\n(+90°)", "3", "4", "5", "6\n(-90°)", "7\n(-45°)"], fontsize=9.5)
    axes[2].set_ylabel("Frequência no contorno (%)")
    axes[2].set_title("Histograma da 1ª Diferença de Freeman (Exemplo Real)", fontsize=11.5, color=INK, pad=6)
    axes[2].legend(frameon=True, fontsize=10)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout(w_pad=0.9)
    fig.savefig(GRAF_DIR / "slide_chain_pratico.png", dpi=300, bbox_inches="tight", facecolor="#FAF8F2")
    plt.close(fig)


if __name__ == "__main__":
    gerar_dataset_uniforme()
    gerar_roi_exemplo()
    gerar_gray_vs_V_hist()
    gerar_bifurcacao_com_original()
    gerar_chain_pratico()
    print("OK — 5 figuras refinadas geradas com sucesso!")
