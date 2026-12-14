"""
Seleção fina de atributos, duelo Hu_Inv vs FormaInv, remoção de colinearidade (|r|>0.92),
importância por permutação, grid leve de SVM/RF, re-teste de subclasses CLIP no Canal V (HSV)
e geração do gráfico didático das features antes/depois do classificador.

Salva:
  - resultados/selecao_fina_canal_v.json
  - resultados/graficos/07_features_antes_depois_classificador.png
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
RES_DIR = RAIZ / "resultados"
GRAF_DIR = RES_DIR / "graficos"

CFG_CANAL_V = {
    "modo_roi": "YOLO + Fallback PDI",
    "padding_roi": 10,
    "canal": "V",
    "gamma": 1.5,
    "filtro": "Gaussiano",
    "filtro_ksize": 5,
    "ordem_preproc": "filtro_gamma",
    "metodo_seg": "Otsu",
    "orientacao": "Auto (Bordas)",
    "morfologia": "Fechamento",
    "morf_ksize": 5,
    "region_filling": True,
    "resize_max_lado": 256,
    "resize_pos": "antes_seg",
}

EXTRATORES_BASE = (
    "forma_inv",      # 11 (ChainDiff_0..7, Compacidade, Solidez, AspectRatio)
    "excentricidade", # 1
    "fourier",        # 12
    "lbp_roi",        # 10
    "hu",             # 7
    "haralick",       # 4
    "gabor",          # 16
    "hog",            # 324
)


def _avaliar_cv_generico(
    X: np.ndarray,
    y: np.ndarray,
    clf_builder,
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    subclasses: np.ndarray | None = None,
    n_splits: int = 5,
) -> dict:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y)
    accs, f1s = [], []

    for tr, te in cv.split(X, y):
        X_tr, y_tr = X[tr], y[tr]
        sub_tr = subclasses[tr] if subclasses is not None else None
        if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
            m = np.isin(orig_idx_aug, tr)
            if np.any(m):
                X_tr = np.vstack([X_tr, X_aug[m]])
                y_tr = np.concatenate([y_tr, y_aug[m]])
                if sub_tr is not None:
                    sub_tr = np.concatenate([sub_tr, subclasses[orig_idx_aug[m]]])

        clf = clf_builder(len(X_tr))
        if sub_tr is not None and len(np.unique(sub_tr)) > 2:
            uniq = sorted(set(sub_tr.tolist()))
            s2i = {s: i for i, s in enumerate(uniq)}
            i2b = {s2i[s]: int(y_tr[sub_tr == s][0]) for s in uniq}
            y_sub = np.array([s2i[s] for s in sub_tr], dtype=np.int64)
            clf.fit(X_tr, y_sub)
            p_sub = clf.predict(X[te])
            p = np.array([i2b[int(k)] for k in p_sub], dtype=np.int64)
        else:
            clf.fit(X_tr, y_tr)
            p = clf.predict(X[te])

        y_pred[te] = p
        accs.append(float(accuracy_score(y[te], p)))
        f1s.append(float(f1_score(y[te], p, average="macro", zero_division=0)))

    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    return {
        "acc_mean": round(float(np.mean(accs) * 100), 2),
        "acc_std": round(float(np.std(accs) * 100), 2),
        "f1_mean": round(float(np.mean(f1s) * 100), 2),
        "f1_std": round(float(np.std(f1s) * 100), 2),
        "erros": int(np.sum(y_pred != y)),
        "cm": cm.tolist(),
        "y_pred": y_pred,
    }


def _podar_colineares(X: np.ndarray, nomes: list[str], limiar: float = 0.92) -> tuple[list[int], list[tuple[str, str, float]]]:
    """Remove features com |correlação de Pearson| > limiar, mantendo a primeira de cada par."""
    corr = np.abs(np.corrcoef(X, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    removidas = set()
    pares_removidos = []
    n = X.shape[1]
    for i in range(n):
        if i in removidas:
            continue
        for j in range(i + 1, n):
            if j in removidas:
                continue
            if corr[i, j] > limiar:
                removidas.add(j)
                pares_removidos.append((nomes[i], nomes[j], round(float(corr[i, j]), 3)))
    mantidas = [i for i in range(n) if i not in removidas]
    return mantidas, pares_removidos


def _gerar_grafico_features_antes_depois(
    X_sel: np.ndarray,
    y: np.ndarray,
    nomes_sel: list[str],
    top_idxs: list[int],
    best_C: float,
    best_gamma,
    out_path: Path,
) -> None:
    """
    Gera figura didática com 3 painéis para slides:
      A) Distribuição normalizada (z-score) das Top-10 features antes do classificador (Garrafa vs Banana)
      B) Nuvem de pontos em PCA 2D ANTES da separação
      C) Fronteira de decisão do SVM RBF sobre o mesmo espaço PCA 2D
    """
    scaler = StandardScaler()
    X_z = scaler.fit_transform(X_sel)

    fig = plt.figure(figsize=(16.5, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.28)

    # --- Painel A: Distribuição das Top-10 features (z-score) ---
    ax0 = fig.add_subplot(gs[0, 0])
    k_show = min(10, len(top_idxs))
    show_idxs = top_idxs[:k_show]
    show_nomes = [nomes_sel[i] for i in show_idxs]
    pos = np.arange(k_show)

    gar_vals = [X_z[y == 0, i] for i in show_idxs]
    ban_vals = [X_z[y == 1, i] for i in show_idxs]

    bp_g = ax0.boxplot(
        gar_vals, positions=pos - 0.18, widths=0.30, vert=False, patch_artist=True,
        showfliers=False, medianprops=dict(color="white", lw=1.6),
    )
    bp_b = ax0.boxplot(
        ban_vals, positions=pos + 0.18, widths=0.30, vert=False, patch_artist=True,
        showfliers=False, medianprops=dict(color="#1e293b", lw=1.6),
    )
    for patch in bp_g["boxes"]:
        patch.set_facecolor("#2563eb")
        patch.set_alpha(0.82)
    for patch in bp_b["boxes"]:
        patch.set_facecolor("#f59e0b")
        patch.set_alpha(0.88)

    ax0.axvline(0, color="#64748b", linestyle=":", lw=1.0)
    ax0.set_yticks(pos)
    ax0.set_yticklabels(show_nomes, fontsize=8.5, fontweight="bold")
    ax0.invert_yaxis()
    ax0.set_xlabel("Valor Padronizado (z-score após StandardScaler)", fontweight="bold")
    ax0.set_title("A) Top-10 Features Antes do Classificador\n(Azul = Garrafa | Amarelo = Banana)", fontweight="bold", fontsize=10)
    ax0.grid(axis="x", linestyle="--", alpha=0.3)

    # --- PCA 2D para Painéis B e C ---
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_z)
    var1, var2 = pca.explained_variance_ratio_[0] * 100, pca.explained_variance_ratio_[1] * 100

    # Painel B: Nuvem pura antes da separação (zoom limpo nos percentis 1%-99% para outliers não achatarem a nuvem)
    x_lo, x_hi = np.percentile(X_2d[:, 0], [1, 99])
    y_lo, y_hi = np.percentile(X_2d[:, 1], [1, 99])
    mx, my = (x_hi - x_lo) * 0.12, (y_hi - y_lo) * 0.12

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1], c="#2563eb", alpha=0.72, s=26, edgecolors="white", lw=0.4, label="Garrafa (0)")
    ax1.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1], c="#f59e0b", alpha=0.80, s=26, edgecolors="#78350f", lw=0.4, label="Banana (1)")
    ax1.set_xlim(x_lo - mx, x_hi + mx)
    ax1.set_ylim(y_lo - my, y_hi + my)
    ax1.set_xlabel(f"PC1 ({var1:.1f}% var.)", fontweight="bold")
    ax1.set_ylabel(f"PC2 ({var2:.1f}% var.)", fontweight="bold")
    ax1.set_title("B) Espaço de Features (PCA 2D)\nAntes da Separação", fontweight="bold", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    # Painel C: Fronteira de decisão SVM RBF no mesmo espaço PCA 2D
    ax2 = fig.add_subplot(gs[0, 2])
    clf_2d = SVC(kernel="rbf", C=best_C, gamma=best_gamma, class_weight="balanced", random_state=42)
    clf_2d.fit(X_2d, y)
    xx, yy = np.meshgrid(np.linspace(x_lo - mx, x_hi + mx, 220), np.linspace(y_lo - my, y_hi + my, 220))
    Z = clf_2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    ax2.contourf(xx, yy, Z, levels=20, cmap="RdYlBu_r", alpha=0.28)
    ax2.contour(xx, yy, Z, levels=[0], colors=["#0f172a"], linewidths=2.0)
    ax2.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1], c="#2563eb", alpha=0.75, s=26, edgecolors="white", lw=0.4, label="Garrafa (0)")
    ax2.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1], c="#f59e0b", alpha=0.82, s=26, edgecolors="#78350f", lw=0.4, label="Banana (1)")
    ax2.set_xlim(x_lo - mx, x_hi + mx)
    ax2.set_ylim(y_lo - my, y_hi + my)
    acc_2d = float((clf_2d.predict(X_2d) == y).mean() * 100)
    ax2.set_xlabel(f"PC1 ({var1:.1f}% var.)", fontweight="bold")
    ax2.set_ylabel(f"PC2 ({var2:.1f}% var.)", fontweight="bold")
    ax2.set_title(f"C) Separação SVM RBF (PCA 2D)\nAcurácia na projeção 2D: {acc_2d:.1f}%", fontweight="bold", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.35)

    fig.suptitle(
        f"Anatomia das Features Extraídas — Canal V (HSV) + Otsu (γ=1.5) | {len(nomes_sel)} Features ({len(y)} imagens)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gráfico salvo: {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    print("[*] Extraindo todas as features (385 dims) + Augmentation fotométrico (n_aug=3) no Canal V (HSV) ...")
    dados = extrair_dataset_pipeline(CFG_CANAL_V, extratores=EXTRATORES_BASE, n_aug=3, aug_seed=42)
    X_all = dados["X_pipe"]
    y = dados["y"]
    X_aug_all = dados["X_pipe_aug"]
    y_aug = dados["y_aug"]
    orig_idx_aug = dados["orig_idx_aug"]
    nomes_all = nomes_features(EXTRATORES_BASE)
    subs = np.array([m["subclasse"] for m in dados["metadados"]])

    # Mapa nome -> índice
    n2i = {n: i for i, n in enumerate(nomes_all)}
    idx_forma_inv = [n2i[n] for n in nomes_features(("forma_inv",))]
    idx_geom = [n2i["Compacidade"], n2i["Solidez"], n2i["AspectRatio_MinRect"], n2i["Excentricidade"]]
    idx_hu = [n2i[f"Hu_{k}"] for k in range(1, 8)]
    idx_hu4 = [n2i[f"Hu_{k}"] for k in range(1, 5)]
    idx_hu_inv = idx_hu + idx_geom
    idx_hu4_inv = idx_hu4 + idx_geom
    idx_har = [n2i[n] for n in nomes_features(("haralick",))]
    idx_gab = [n2i[n] for n in nomes_features(("gabor",))]
    idx_lbp = [n2i[n] for n in nomes_features(("lbp_roi",))]
    idx_fou = [n2i[n] for n in nomes_features(("fourier",))]
    idx_hog = [n2i[n] for n in nomes_features(("hog",))]
    idx_interp = idx_forma_inv + [n2i["Excentricidade"]] + idx_fou + idx_lbp + idx_hu + idx_har + idx_gab  # 61d

    svm_padrao = lambda _n: Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42))])
    rf_padrao = lambda _n: RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2, class_weight="balanced", random_state=42)

    # ------------------------------------------------------------------
    # ETAPA 1: Duelo Hu vs Hu_Inv vs Hu4_Inv vs FormaInv (com Aug n=3)
    # ------------------------------------------------------------------
    print("\n=== ETAPA 1: DUELO JUSTO Hu vs Hu_Inv vs FormaInv (Canal V, Aug n=3) ===")
    duelo = [
        ("Hu puro (7d)",                           idx_hu),
        ("Hu_Inv = Hu + 4 Geom (11d)",             idx_hu_inv),
        ("Hu_1..4 + 4 Geom (8d)",                  idx_hu4_inv),
        ("FormaInv = ChainDiff + 3 Geom (11d)",    idx_forma_inv),
        ("Hu + Haralick + Gabor (27d)",            idx_hu + idx_har + idx_gab),
        ("Hu_Inv + Haralick + Gabor (31d)",        idx_hu_inv + idx_har + idx_gab),
        ("Hu_1..4_Inv + Haralick + Gabor (28d)",   idx_hu4_inv + idx_har + idx_gab),
        ("FormaInv + Haralick + Gabor (31d)",      idx_forma_inv + idx_har + idx_gab),
    ]
    res_duelo = []
    for nome, idxs in duelo:
        rs = _avaliar_cv_generico(X_all[:, idxs], y, svm_padrao, X_aug_all[:, idxs], y_aug, orig_idx_aug)
        rr = _avaliar_cv_generico(X_all[:, idxs], y, rf_padrao, X_aug_all[:, idxs], y_aug, orig_idx_aug)
        res_duelo.append({"nome": nome, "dims": len(idxs), "svm": {k: v for k, v in rs.items() if k != "y_pred"}, "rf": {k: v for k, v in rr.items() if k != "y_pred"}})
        print(f"  {nome:40s} | SVM F1: {rs['f1_mean']:5.2f}±{rs['f1_std']:4.2f}% ({rs['erros']:2d}e) | RF F1: {rr['f1_mean']:5.2f}±{rr['f1_std']:4.2f}% ({rr['erros']:2d}e)")

    # ------------------------------------------------------------------
    # ETAPA 2: Remoção de Colinearidade (|r|>0.92) + Importância por Permutação
    # ------------------------------------------------------------------
    print("\n=== ETAPA 2: PODA DE COLINEARIDADE (|r| > 0.92) + IMPORTÂNCIA POR PERMUTAÇÃO ===")
    X_interp = X_all[:, idx_interp]
    X_interp_aug = X_aug_all[:, idx_interp]
    nomes_interp = [nomes_all[i] for i in idx_interp]

    mantidas_rel, pares_rem = _podar_colineares(X_interp, nomes_interp, limiar=0.92)
    nomes_podados = [nomes_interp[i] for i in mantidas_rel]
    X_pod = X_interp[:, mantidas_rel]
    X_pod_aug = X_interp_aug[:, mantidas_rel]
    print(f"  Features interpretáveis: {len(nomes_interp)} -> {len(nomes_podados)} após poda (removidas {len(pares_rem)} colineares):")
    for a, b, rval in pares_rem[:10]:
        print(f"    - removida '{b}' (corr={rval} com '{a}')")

    # Calcula permutation_importance média nos 5 folds (usando SVM RBF)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    imps_folds = []
    for tr, te in cv.split(X_pod, y):
        m_aug = np.isin(orig_idx_aug, tr)
        X_tr = np.vstack([X_pod[tr], X_pod_aug[m_aug]])
        y_tr = np.concatenate([y[tr], y_aug[m_aug]])
        clf_i = svm_padrao(len(X_tr))
        clf_i.fit(X_tr, y_tr)
        pi = permutation_importance(clf_i, X_pod[te], y[te], scoring="f1_macro", n_repeats=8, random_state=42)
        imps_folds.append(pi.importances_mean)
    imp_media = np.mean(imps_folds, axis=0)
    ordem_imp = np.argsort(imp_media)[::-1].tolist()

    print("\n  Top-15 Features mais importantes (Permutation Importance no SVM):")
    top15_log = []
    for rank, idx_r in enumerate(ordem_imp[:15], 1):
        top15_log.append({"rank": rank, "feature": nomes_podados[idx_r], "imp": round(float(imp_media[idx_r]), 5)})
        print(f"    {rank:2d}. {nomes_podados[idx_r]:22s} | delta_F1 = {imp_media[idx_r]:+.4f}")

    # Testa subconjuntos Top-K (sem e com HOG_PCA16)
    print("\n  Avaliação dos Subconjuntos Top-K (SVM e RF, Aug n=3):")
    res_topk = []
    for k in (10, 15, 20, 25, 30, len(nomes_podados)):
        sel = ordem_imp[:k]
        rs = _avaliar_cv_generico(X_pod[:, sel], y, svm_padrao, X_pod_aug[:, sel], y_aug, orig_idx_aug)
        rr = _avaliar_cv_generico(X_pod[:, sel], y, rf_padrao, X_pod_aug[:, sel], y_aug, orig_idx_aug)
        res_topk.append({"k": k, "svm": {x: v for x, v in rs.items() if x != "y_pred"}, "rf": {x: v for x, v in rr.items() if x != "y_pred"}})
        print(f"    Top-{k:2d} (sem HOG) | SVM F1: {rs['f1_mean']:5.2f}±{rs['f1_std']:4.2f}% ({rs['erros']:2d}e) | RF F1: {rr['f1_mean']:5.2f}±{rr['f1_std']:4.2f}% ({rr['erros']:2d}e)")

    # ------------------------------------------------------------------
    # ETAPA 3: Grid Leve de Hiperparâmetros nos Top Candidatos (com Aug n=3)
    # ------------------------------------------------------------------
    print("\n=== ETAPA 3: GRID LEVE DE HIPERPARÂMETROS (SVM RBF e RF, Canal V + Aug n=3) ===")
    candidatos_grid = [
        ("FormaInv + Haralick + Gabor (31d)",           idx_forma_inv + idx_har + idx_gab, False),
        ("Hu_Inv + Haralick + Gabor (31d)",             idx_hu_inv + idx_har + idx_gab, False),
        ("Top-20 Selecionadas (20d)",                   [idx_interp[mantidas_rel[i]] for i in ordem_imp[:20]], False),
        ("Top-25 Selecionadas (25d)",                   [idx_interp[mantidas_rel[i]] for i in ordem_imp[:25]], False),
        ("Top-20 + HOG_PCA16 (36d)",                    [idx_interp[mantidas_rel[i]] for i in ordem_imp[:20]] + idx_hog, True),
        ("FormaInv+Haralick+Gabor + HOG_PCA16 (47d)",   idx_forma_inv + idx_har + idx_gab + idx_hog, True),
    ]

    melhor_svm = None
    melhor_rf = None
    res_grid = []

    for nome_c, idxs_c, tem_hog in candidatos_grid:
        Xc = X_all[:, idxs_c]
        Xc_aug = X_aug_all[:, idxs_c]
        n_c = Xc.shape[1]
        outros = list(range(n_c - 324)) if tem_hog else list(range(n_c))
        hog_rel = list(range(n_c - 324, n_c)) if tem_hog else []

        def _make_prep(n_tr):
            if tem_hog:
                return ColumnTransformer([
                    ("outros", StandardScaler(), outros),
                    ("hog_pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=16, random_state=42))]), hog_rel),
                ])
            return StandardScaler()

        for C in (0.5, 1.0, 2.0, 5.0):
            for gam in ("scale", 0.02, 0.05):
                r = _avaliar_cv_generico(
                    Xc, y,
                    lambda n_tr, C=C, gam=gam: Pipeline([("prep", _make_prep(n_tr)), ("svm", SVC(kernel="rbf", C=C, gamma=gam, class_weight="balanced", random_state=42))]),
                    Xc_aug, y_aug, orig_idx_aug,
                )
                entry = {"candidato": nome_c, "modelo": "SVM", "params": {"C": C, "gamma": gam}, "idxs": idxs_c, "tem_hog": tem_hog, **{k: v for k, v in r.items() if k != "y_pred"}}
                if melhor_svm is None or (entry["f1_mean"], -entry["f1_std"]) > (melhor_svm["f1_mean"], -melhor_svm["f1_std"]):
                    melhor_svm = entry

        for md in (5, 8, None):
            for msl in (1, 2, 4):
                r = _avaliar_cv_generico(
                    Xc, y,
                    lambda n_tr, md=md, msl=msl: Pipeline([("prep", _make_prep(n_tr)), ("rf", RandomForestClassifier(n_estimators=200, max_depth=md, min_samples_leaf=msl, class_weight="balanced", random_state=42))]) if tem_hog else RandomForestClassifier(n_estimators=200, max_depth=md, min_samples_leaf=msl, class_weight="balanced", random_state=42),
                    Xc_aug, y_aug, orig_idx_aug,
                )
                entry = {"candidato": nome_c, "modelo": "RF", "params": {"max_depth": md, "min_samples_leaf": msl}, "idxs": idxs_c, "tem_hog": tem_hog, **{k: v for k, v in r.items() if k != "y_pred"}}
                if melhor_rf is None or (entry["f1_mean"], -entry["f1_std"]) > (melhor_rf["f1_mean"], -melhor_rf["f1_std"]):
                    melhor_rf = entry

        res_grid.append({"candidato": nome_c})

    print(f"  🏆 Melhor SVM: {melhor_svm['candidato']} | params={melhor_svm['params']} | F1={melhor_svm['f1_mean']:.2f}±{melhor_svm['f1_std']:.2f}% | Acc={melhor_svm['acc_mean']:.2f}% | Erros={melhor_svm['erros']}/334 | CM={melhor_svm['cm']}")
    print(f"  🌲 Melhor RF : {melhor_rf['candidato']} | params={melhor_rf['params']} | F1={melhor_rf['f1_mean']:.2f}±{melhor_rf['f1_std']:.2f}% | Acc={melhor_rf['acc_mean']:.2f}% | Erros={melhor_rf['erros']}/334 | CM={melhor_rf['cm']}")

    # ------------------------------------------------------------------
    # ETAPA 4: Re-teste de Subclasses CLIP (4 -> 2) no Canal V com o Melhor SVM
    # ------------------------------------------------------------------
    print("\n=== ETAPA 4: RE-TESTE DE SUBCLASSES CLIP (4 -> 2) NO CANAL V ===")
    idxs_best = melhor_svm["idxs"]
    tem_hog_best = melhor_svm["tem_hog"]
    Xb = X_all[:, idxs_best]
    Xb_aug = X_aug_all[:, idxs_best]
    outros_b = list(range(Xb.shape[1] - 324)) if tem_hog_best else list(range(Xb.shape[1]))
    hog_b = list(range(Xb.shape[1] - 324, Xb.shape[1])) if tem_hog_best else []

    def _builder_best(_n):
        prep = (
            ColumnTransformer([
                ("outros", StandardScaler(), outros_b),
                ("hog_pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=16, random_state=42))]), hog_b),
            ])
            if tem_hog_best
            else StandardScaler()
        )
        return Pipeline([
            ("prep", prep),
            ("svm", SVC(kernel="rbf", C=melhor_svm["params"]["C"], gamma=melhor_svm["params"]["gamma"], class_weight="balanced", random_state=42)),
        ])

    r_sub = _avaliar_cv_generico(Xb, y, _builder_best, Xb_aug, y_aug, orig_idx_aug, subclasses=subs)
    print(f"  Binário direto   : F1={melhor_svm['f1_mean']:.2f}±{melhor_svm['f1_std']:.2f}% ({melhor_svm['erros']} erros)")
    print(f"  Subclasses 4 -> 2: F1={r_sub['f1_mean']:.2f}±{r_sub['f1_std']:.2f}% ({r_sub['erros']} erros) | CM={r_sub['cm']}")

    # ------------------------------------------------------------------
    # ETAPA 5: Gráfico didático das features antes/depois do classificador
    # ------------------------------------------------------------------
    _gerar_grafico_features_antes_depois(
        X_pod, y, nomes_podados, ordem_imp,
        best_C=melhor_svm["params"]["C"],
        best_gamma=melhor_svm["params"]["gamma"],
        out_path=GRAF_DIR / "07_features_antes_depois_classificador.png",
    )

    # ------------------------------------------------------------------
    # ETAPA 6: Promoção condicional do modelo final (se superar 97.31% F1)
    # ------------------------------------------------------------------
    promovido = False
    if melhor_svm["f1_mean"] > 97.31 and not tem_hog_best and melhor_svm["candidato"].startswith("FormaInv + Haralick + Gabor"):
        X_final = np.vstack([Xb, Xb_aug])
        y_final = np.concatenate([y, y_aug])
        clf_cal = CalibratedClassifierCV(_builder_best(len(X_final)), cv=5)
        clf_cal.fit(X_final, y_final)
        modelo_path = RAIZ / "dataset" / "modelo_pdi.pkl"
        if modelo_path.exists():
            shutil.copy2(modelo_path, RAIZ / "dataset" / "modelo_pdi_anterior.pkl")
        pacote = {
            "modelo": clf_cal,
            "extratores": ("forma_inv", "haralick", "gabor"),
            "cfg_pipeline": CFG_CANAL_V,
            "f1_cv": melhor_svm["f1_mean"],
            "params": melhor_svm["params"],
        }
        with open(modelo_path, "wb") as f:
            pickle.dump(pacote, f)
        promovido = True
        print(f"\n🚀 Novo modelo campeão promovido e salvo em {modelo_path} (F1={melhor_svm['f1_mean']:.2f}%)!")

    out_json = RES_DIR / "selecao_fina_canal_v.json"
    out_json.write_text(
        json.dumps(
            {
                "n_imagens": int(len(y)),
                "tempo_s": round(time.perf_counter() - t0, 1),
                "duelo_hu_vs_formainv": res_duelo,
                "pares_colineares_removidos": pares_rem,
                "top15_permutation_importance": top15_log,
                "avaliacao_topk": res_topk,
                "melhor_svm": {k: v for k, v in melhor_svm.items() if k != "idxs"},
                "melhor_rf": {k: v for k, v in melhor_rf.items() if k != "idxs"},
                "reteste_subclasses_4_para_2": {k: v for k, v in r_sub.items() if k != "y_pred"},
                "modelo_promovido": promovido,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ Resultados completos salvos em {out_json} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
