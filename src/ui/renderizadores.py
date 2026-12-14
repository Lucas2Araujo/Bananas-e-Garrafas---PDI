"""Renderizadores Matplotlib para inspeção de Momentos de Hu, vetor final e exportação 300 DPI."""

from pathlib import Path
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def classificar_grupo_feature(nome: str) -> str:
    n = nome.lower()
    if any(k in n for k in ("lbp", "glcm", "haralick", "contraste", "homogeneidade", "energia", "correlacao", "gabor")):
        return "Textura"
    return "Forma"


def renderizar_figura_hu(hu_log: list[float], titulo_img: str = "") -> np.ndarray:
    """Gera imagem BGR de alta nitidez com barras dos 7 Momentos de Hu (escala log)."""
    labels = ["φ1", "φ2", "φ3", "φ4", "φ5", "φ6", "φ7"]
    cores = ["#2563eb", "#0891b2", "#7c3aed", "#7c3aed", "#7c3aed", "#7c3aed", "#dc2626"]
    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=160)
    x = np.arange(7)
    bars = ax.bar(x, hu_log, color=cores, edgecolor="white", width=0.62)
    ax.axhline(0, color="#64748b", linewidth=0.9)
    for bar, val in zip(bars, hu_log):
        y_pos = val + (0.25 if val >= 0 else -0.25)
        va = "bottom" if val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:.2f}",
            ha="center",
            va=va,
            fontsize=8,
            fontweight="bold",
            color="#0f172a",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("-sign(h)·log10(|h|)", fontsize=9, fontweight="bold")
    suf = f" — {titulo_img}" if titulo_img else ""
    ax.set_title(f"7 Momentos Invariantes de Hu (Escala Log){suf}", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.margins(y=0.18)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return bgr


def renderizar_figura_vetor(nomes: list[str], valores: np.ndarray, titulo_img: str = "") -> np.ndarray:
    """Renderiza visualização horizontal compacta do vetor final concatenado (Forma + Textura)."""
    n = len(nomes)
    fig_h = max(3.6, min(10.0, 0.28 * n + 1.4))
    fig, ax = plt.subplots(figsize=(7.2, fig_h), dpi=180)
    y = np.arange(n)
    cores = ["#2563eb" if classificar_grupo_feature(nm) == "Forma" else "#9333ea" for nm in nomes]
    ax.barh(y, valores, color=cores, edgecolor="white", height=0.72)
    ax.axvline(0, color="#64748b", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(nomes, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Valor da Feature (Vetor de Entrada do Classificador)", fontsize=8.5, fontweight="bold")
    suf = f" — {titulo_img}" if titulo_img else ""
    ax.set_title(f"Vetor Final Concatenado ({n} dims: Azul=Forma | Roxo=Textura){suf}", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return bgr


def exportar_imagem_300dpi(img_bgr: np.ndarray, out_dir: Path, stem: str, modo: str, titulo: str = "") -> Path:
    """Salva uma imagem BGR em PNG 300 DPI para uso em slides."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{stem}_{modo}_{ts}.png"

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    fig_w = max(8.0, w / 100.0)
    fig_h = max(4.5, fig_w * (h / max(w, 1)))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.imshow(img_rgb)
    ax.axis("off")
    if titulo:
        ax.set_title(titulo, fontsize=11, fontweight="bold", pad=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
