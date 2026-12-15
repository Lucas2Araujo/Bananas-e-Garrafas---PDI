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


def construir_dados_pca_svm(
    X: np.ndarray,
    y: np.ndarray,
    features_selecionadas: tuple[str, ...] | None = None,
    nomes_todos: list[str] | None = None,
) -> dict:
    """Projeta features padronizadas em PCA 2D e pré-calcula grade da fronteira SVM (kernel RBF)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)

    sel_idxs: list[int] | None = None
    if features_selecionadas and nomes_todos:
        idx_map = {n: i for i, n in enumerate(nomes_todos)}
        sel_idxs = [idx_map[f] for f in features_selecionadas if f in idx_map]
        if sel_idxs:
            X_sel = X_arr[:, sel_idxs]
        else:
            sel_idxs = None
            X_sel = X_arr
    else:
        X_sel = X_arr

    sc = StandardScaler()
    X_std = sc.fit_transform(X_sel)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_std)
    var1, var2 = (pca.explained_variance_ratio_ * 100.0).tolist()

    svm2d = SVC(kernel="rbf", C=1.5, gamma="scale", random_state=42)
    svm2d.fit(Z, y_arr)

    x_min, x_max = float(Z[:, 0].min() - 0.8), float(Z[:, 0].max() + 0.8)
    y_min, y_max = float(Z[:, 1].min() - 0.8), float(Z[:, 1].max() + 0.8)
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 140), np.linspace(y_min, y_max, 110))
    dec = svm2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    return {
        "Z": Z.astype(np.float32),
        "y": y_arr.astype(np.int8),
        "var1": float(var1),
        "var2": float(var2),
        "scaler_mean": sc.mean_.astype(np.float64),
        "scaler_scale": np.where(sc.scale_ == 0, 1.0, sc.scale_).astype(np.float64),
        "pca_mean": pca.mean_.astype(np.float64),
        "pca_components": pca.components_.astype(np.float64),
        "sel_idxs": sel_idxs,
        "xx": xx.astype(np.float32),
        "yy": yy.astype(np.float32),
        "dec": dec.astype(np.float32),
        "n_dims": int(X_sel.shape[1]),
    }


def renderizar_figura_pca_svm(
    pca_data: dict,
    x_atual: np.ndarray | None = None,
    pred_atual: int | None = None,
    conf_atual: float | None = None,
    titulo_extra: str = "",
) -> np.ndarray:
    """Renderiza imagem BGR da nuvem PCA 2D + fronteira curva SVM RBF (com estrela na amostra atual)."""
    Z = np.asarray(pca_data["Z"], dtype=np.float64)
    y = np.asarray(pca_data["y"], dtype=np.int64)
    xx = np.asarray(pca_data["xx"], dtype=np.float64)
    yy = np.asarray(pca_data["yy"], dtype=np.float64)
    dec = np.asarray(pca_data["dec"], dtype=np.float64)
    var1 = float(pca_data["var1"])
    var2 = float(pca_data["var2"])
    n_dims = int(pca_data.get("n_dims", len(pca_data["scaler_mean"])))

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=150)
    fig.patch.set_facecolor("#FAF8F2")
    ax.set_facecolor("#FFFFFF")

    ax.contourf(xx, yy, dec, levels=[-100, 0, 100], colors=["#D6E6F2", "#FCEAC8"], alpha=0.72)
    ax.contour(xx, yy, dec, levels=[0], colors=["#1E242B"], linewidths=2.0, linestyles="-")
    ax.contour(xx, yy, dec, levels=[-1, 1], colors=["#5A6572"], linewidths=0.9, linestyles="--", alpha=0.65)

    ax.scatter(
        Z[y == 0, 0], Z[y == 0, 1],
        c="#1E4E79", s=18, alpha=0.78, edgecolors="#FFFFFF", linewidths=0.35,
        label=f"Garrafas PET (n={int((y == 0).sum())})",
    )
    ax.scatter(
        Z[y == 1, 0], Z[y == 1, 1],
        c="#C98A1A", s=18, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.35,
        label=f"Bananas (n={int((y == 1).sum())})",
    )

    if x_atual is not None:
        vec = np.asarray(x_atual, dtype=np.float64).ravel()
        sel_idxs = pca_data.get("sel_idxs")
        if sel_idxs and len(vec) >= max(sel_idxs) + 1 and len(vec) != n_dims:
            vec = vec[sel_idxs]
        if len(vec) == len(pca_data["scaler_mean"]):
            x_std = (vec - pca_data["scaler_mean"]) / pca_data["scaler_scale"]
            x_centered = x_std - pca_data["pca_mean"]
            proj = x_centered @ pca_data["pca_components"].T
            px, py = float(proj[0]), float(proj[1])

            cor_star = "#C98A1A" if pred_atual == 1 else "#1E4E79"
            lbl_cls = "Banana" if pred_atual == 1 else "PET"
            conf_txt = f" {conf_atual:.1f}%" if conf_atual is not None else ""
            ax.scatter([px], [py], c=cor_star, s=260, marker="*", edgecolors="#FFFFFF", linewidths=1.3, zorder=6)
            dx = -1.2 if px > 0 else 0.9
            dy = 1.0 if py < float(yy.max()) - 1.5 else -1.1
            ax.annotate(
                f"Atual: {lbl_cls}{conf_txt}",
                xy=(px, py),
                xytext=(px + dx, py + dy),
                fontsize=8.5,
                fontweight="bold",
                color=cor_star,
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=cor_star, lw=1.2),
                arrowprops=dict(arrowstyle="->", color=cor_star, lw=1.3),
                zorder=7,
            )

    suf = f" — {titulo_extra}" if titulo_extra else ""
    ax.set_title(f"Nuvem PCA 2D ({n_dims}d → {var1 + var2:.1f}% var.) + Fronteira SVM RBF{suf}", fontsize=9.8, fontweight="bold", color="#1E242B", pad=7)
    ax.set_xlabel(f"PC1 ({var1:.1f}%)", fontsize=8.8, fontweight="bold", color="#1E242B")
    ax.set_ylabel(f"PC2 ({var2:.1f}%)", fontsize=8.8, fontweight="bold", color="#1E242B")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    bgr = cv2.cvtColor(buf[:, :, :3], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return bgr
