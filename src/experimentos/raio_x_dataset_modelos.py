"""
Raio-X completo do Dataset e do Aprendizado dos Classificadores (Canal V HSV + Otsu γ=1.5):
  - Distribuição atual por classe, subclasse CLIP e origem (propria vs. web)
  - Acurácia por subclasse para indicar exatamente o que falta coletar
  - Curva de aprendizado (Learning Curve) de SVM RBF vs. Random Forest
  - Quais fotos mais ajudam o SVM (Vetores de Suporte de margem) e quais são mais desafiadoras
  - Top features para SVM (Permutation Importance) vs. RF (Gini)
  - Gráficos:
      * resultados/graficos/08_distribuicao_features_valores_reais.png
      * resultados/graficos/09_curva_aprendizado_e_importancias.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
RES_DIR = RAIZ / "resultados"
GRAF_DIR = RES_DIR / "graficos"

CFG_PADRAO_V = {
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

EXTRATORES_RAIOX = ("forma_inv", "haralick", "gabor", "lbp_roi", "hu")  # 48 dims interpretáveis


def _melhor_corte_1d(vals: np.ndarray, y: np.ndarray) -> tuple[float, float, str]:
    """Encontra o melhor limiar de 1 corte (stump) para uma feature e retorna (limiar, acc_pct, regra)."""
    stump = DecisionTreeClassifier(max_depth=1, class_weight="balanced", random_state=42)
    stump.fit(vals.reshape(-1, 1), y)
    acc = float(accuracy_score(y, stump.predict(vals.reshape(-1, 1))) * 100.0)
    thresh = float(stump.tree_.threshold[0])
    # Verifica qual lado prediz Banana (1)
    pred_dir = int(stump.predict(np.array([[thresh + 1e-4]]))[0])
    regra = f"> {thresh:.3f} → Banana" if pred_dir == 1 else f"≤ {thresh:.3f} → Banana"
    return thresh, acc, regra


def _gerar_grafico_distribuicoes_reais(
    X: np.ndarray,
    y: np.ndarray,
    nomes: list[str],
    top6_idxs: list[int],
    out_path: Path,
) -> list[dict]:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=300)
    axes_flat = axes.ravel()
    regras_out = []

    for ax, idx in zip(axes_flat, top6_idxs):
        nome = nomes[idx]
        vals = X[:, idx]
        vg = vals[y == 0]
        vb = vals[y == 1]

        # Limita eixo X aos percentis 1%-99% para outliers não achatarem o histograma
        lo, hi = np.percentile(vals, [1, 99])
        if hi <= lo:
            lo, hi = float(vals.min()), float(vals.max() + 1e-6)
        bins = np.linspace(lo, hi, 24)

        ax.hist(vg, bins=bins, density=True, alpha=0.62, color="#2563eb", edgecolor="white", label=f"Garrafa (med={np.median(vg):.3f})")
        ax.hist(vb, bins=bins, density=True, alpha=0.65, color="#f59e0b", edgecolor="#92400e", label=f"Banana (med={np.median(vb):.3f})")

        thresh, acc1d, regra = _melhor_corte_1d(vals, y)
        if lo <= thresh <= hi:
            ax.axvline(thresh, color="#0f172a", linestyle="--", lw=1.8, label=f"Corte: {thresh:.3f} ({acc1d:.1f}%)")

        regras_out.append({
            "feature": nome,
            "mediana_garrafa": round(float(np.median(vg)), 4),
            "mediana_banana": round(float(np.median(vb)), 4),
            "limiar_1d": round(thresh, 4),
            "acc_1d_pct": round(acc1d, 1),
            "regra": regra,
        })

        ax.set_title(f"{nome}\n({regra} | Acc 1D: {acc1d:.1f}%)", fontweight="bold", fontsize=9.8)
        ax.set_xlabel("Valor real da feature", fontsize=8.5)
        ax.set_ylabel("Densidade", fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.legend(fontsize=7.6, frameon=True, facecolor="white", loc="best")

    fig.suptitle(
        f"Distribuição Real das 6 Features Mais Discriminativas — Canal V (HSV) + Otsu ({len(y)} imagens)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gráfico salvo: {out_path}")
    return regras_out


def _gerar_grafico_learning_e_importancias(
    X: np.ndarray,
    y: np.ndarray,
    nomes: list[str],
    svm_imp: np.ndarray,
    rf_imp: np.ndarray,
    out_path: Path,
) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tamanhos = np.linspace(0.20, 1.0, 6)

    svm_pipe = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42))])
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)

    tr_sizes, tr_svm, val_svm = learning_curve(
        svm_pipe, X, y, cv=cv, train_sizes=tamanhos, scoring="f1_macro", shuffle=True, random_state=42, n_jobs=-1
    )
    _, tr_rf, val_rf = learning_curve(
        rf_clf, X, y, cv=cv, train_sizes=tamanhos, scoring="f1_macro", shuffle=True, random_state=42, n_jobs=-1
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Painel 1: Curva de Aprendizado
    svm_m, svm_s = val_svm.mean(axis=1) * 100, val_svm.std(axis=1) * 100
    rf_m, rf_s = val_rf.mean(axis=1) * 100, val_rf.std(axis=1) * 100

    ax1.plot(tr_sizes, svm_m, "o-", color="#7c3aed", lw=2.2, label=f"SVM RBF (Validação: {svm_m[-1]:.1f}%)")
    ax1.fill_between(tr_sizes, svm_m - svm_s, svm_m + svm_s, color="#7c3aed", alpha=0.14)
    ax1.plot(tr_sizes, tr_svm.mean(axis=1) * 100, "--", color="#7c3aed", lw=1.2, alpha=0.6, label="SVM RBF (Treino)")

    ax1.plot(tr_sizes, rf_m, "s-", color="#2563eb", lw=2.2, label=f"Random Forest (Validação: {rf_m[-1]:.1f}%)")
    ax1.fill_between(tr_sizes, rf_m - rf_s, rf_m + rf_s, color="#2563eb", alpha=0.14)
    ax1.plot(tr_sizes, tr_rf.mean(axis=1) * 100, "--", color="#2563eb", lw=1.2, alpha=0.6, label="Random Forest (Treino)")

    ax1.set_title("Curva de Aprendizado (Learning Curve)\nF1-Macro em 5-Fold CV vs. Tamanho do Treino", fontweight="bold", fontsize=10.5)
    ax1.set_xlabel("Nº de imagens no conjunto de treino", fontweight="bold")
    ax1.set_ylabel("F1-Macro (%)", fontweight="bold")
    ax1.set_ylim(75, 102)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    # Painel 2: Top-12 Importâncias (SVM Permutação vs RF Gini normalizadas para [0, 1])
    svm_n = np.maximum(0, svm_imp)
    svm_n = svm_n / (svm_n.max() + 1e-8)
    rf_n = rf_imp / (rf_imp.max() + 1e-8)
    score_comb = 0.5 * svm_n + 0.5 * rf_n
    top12 = np.argsort(score_comb)[::-1][:12]

    y_pos = np.arange(len(top12))
    h = 0.36
    ax2.barh(y_pos - h / 2, svm_n[top12] * 100, h, color="#7c3aed", label="SVM (Permutation Imp. rel.)")
    ax2.barh(y_pos + h / 2, rf_n[top12] * 100, h, color="#2563eb", label="Random Forest (Gini Imp. rel.)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([nomes[i] for i in top12], fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Importância Relativa (% do máximo de cada modelo)", fontweight="bold")
    ax2.set_title("Quais Features Mais Pesam na Decisão?\n(SVM RBF vs. Random Forest)", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gráfico salvo: {out_path}")

    return {
        "train_sizes": [int(x) for x in tr_sizes],
        "svm_val_f1": [round(float(v), 2) for v in svm_m],
        "rf_val_f1": [round(float(v), 2) for v in rf_m],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[*] Extraindo features (48 dims interpretáveis) no Canal V (HSV) ...")
    dados = extrair_dataset_pipeline(CFG_PADRAO_V, extratores=EXTRATORES_RAIOX)
    X = dados["X_pipe"]
    y = dados["y"]
    metas = dados["metadados"]
    nomes = nomes_features(EXTRATORES_RAIOX)
    subs = np.array([m.get("subclasse") or "sem_subclasse" for m in metas])
    origens = np.array(["propria" if m["nome"].startswith("2026") else "web" for m in metas])

    print(f"[*] Total: {len(y)} imagens pareadas (Garrafas={(y == 0).sum()}, Bananas={(y == 1).sum()}) | IoU={np.mean(dados['ious']):.4f}")

    # 1. CV 5-Fold com margens de decisão e permutation importance
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_svm = np.zeros_like(y)
    margens_svm = np.zeros(len(y), dtype=np.float64)
    svm_imps, rf_imps = [], []

    for tr, te in cv.split(X, y):
        svm = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42))])
        svm.fit(X[tr], y[tr])
        y_pred_svm[te] = svm.predict(X[te])
        margens_svm[te] = svm.decision_function(X[te])
        pi = permutation_importance(svm, X[te], y[te], scoring="f1_macro", n_repeats=8, random_state=42)
        svm_imps.append(pi.importances_mean)

        rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)
        rf.fit(X[tr], y[tr])
        rf_imps.append(rf.feature_importances_)

    svm_imp_m = np.mean(svm_imps, axis=0)
    rf_imp_m = np.mean(rf_imps, axis=0)

    # 2. Suporte Vectors no modelo treinado completo (fotos que definem a fronteira!)
    svm_full = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42))])
    svm_full.fit(X, y)
    sv_indices = svm_full.named_steps["svm"].support_
    sv_margens = np.abs(svm_full.decision_function(X[sv_indices]))

    # Fotos que mais ajudam = Support Vectors corretos no CV com margem próxima da fronteira (|d| <= 1.05)
    ajuda_lista = []
    for idx_sv, mg in zip(sv_indices.tolist(), sv_margens.tolist()):
        if y_pred_svm[idx_sv] == y[idx_sv]:
            m = metas[idx_sv]
            ajuda_lista.append({
                "filepath": f"{m['classe_pasta']}/{m['nome']}",
                "subclasse": str(subs[idx_sv]),
                "origem": str(origens[idx_sv]),
                "margem_abs": round(float(mg), 4),
                "iou": round(float(m["iou"]), 4),
            })
    ajuda_lista.sort(key=lambda d: abs(d["margem_abs"] - 1.0))

    # Fotos mais desafiadoras = erros no CV + menor margem absoluta
    nomes_cls = {0: "Garrafa", 1: "Banana"}
    desafiadoras = []
    for i, m in enumerate(metas):
        errou = int(y_pred_svm[i] != y[i])
        desafiadoras.append({
            "filepath": f"{m['classe_pasta']}/{m['nome']}",
            "real": nomes_cls[int(y[i])],
            "predito": nomes_cls[int(y_pred_svm[i])],
            "errou": bool(errou),
            "subclasse": str(subs[i]),
            "origem": str(origens[i]),
            "margem_abs": round(float(abs(margens_svm[i])), 4),
            "iou": round(float(m["iou"]), 4),
        })
    desafiadoras.sort(key=lambda d: (not d["errou"], d["margem_abs"]))

    # Acurácia por subclasse e origem
    por_sub = {}
    for s in sorted(set(subs.tolist())):
        msk = subs == s
        por_sub[s] = {
            "n": int(msk.sum()),
            "erros": int(np.sum(y_pred_svm[msk] != y[msk])),
            "acc": round(float(np.mean(y_pred_svm[msk] == y[msk]) * 100), 1),
            "n_support_vectors": int(np.sum(np.isin(sv_indices, np.where(msk)[0]))),
        }
    por_orig = {}
    for o in ("propria", "web"):
        msk = origens == o
        por_orig[o] = {
            "n": int(msk.sum()),
            "erros": int(np.sum(y_pred_svm[msk] != y[msk])),
            "acc": round(float(np.mean(y_pred_svm[msk] == y[msk]) * 100), 1),
        }

    # Seleciona Top-6 features combinadas (SVM + RF) para o gráfico de valores reais
    svm_n = np.maximum(0, svm_imp_m) / (np.max(np.maximum(0, svm_imp_m)) + 1e-8)
    rf_n = rf_imp_m / (np.max(rf_imp_m) + 1e-8)
    ordem_comb = np.argsort(0.5 * svm_n + 0.5 * rf_n)[::-1].tolist()
    top6 = ordem_comb[:6]

    regras_1d = _gerar_grafico_distribuicoes_reais(
        X, y, nomes, top6, GRAF_DIR / "08_distribuicao_features_valores_reais.png"
    )
    lc_info = _gerar_grafico_learning_e_importancias(
        X, y, nomes, svm_imp_m, rf_imp_m, GRAF_DIR / "09_curva_aprendizado_e_importancias.png"
    )

    f1_global = float(f1_score(y, y_pred_svm, average="macro") * 100)
    acc_global = float(accuracy_score(y, y_pred_svm) * 100)
    print(f"\n=== RESUMO RAIO-X ({len(y)} imagens | SVM F1={f1_global:.2f}%, Acc={acc_global:.2f}%) ===")
    print("Por subclasse CLIP:")
    for s, v in por_sub.items():
        print(f"  - {s:18s}: n={v['n']:3d} | Acc={v['acc']:5.1f}% ({v['erros']:2d} err) | Vetores de Suporte={v['n_support_vectors']} ({v['n_support_vectors']/v['n']*100:.0f}%)")
    print("Por origem:", por_orig)
    print("Curva de Aprendizado (tamanhos treino -> SVM F1 / RF F1):")
    for sz, sf, rfv in zip(lc_info["train_sizes"], lc_info["svm_val_f1"], lc_info["rf_val_f1"]):
        print(f"  - {sz:3d} imgs: SVM={sf:5.2f}% | RF={rfv:5.2f}%")

    print("\nTop-6 Regras Manuais (para classificar 'no olho'):")
    for r in regras_1d:
        print(f"  - {r['feature']:20s}: Garrafa med={r['mediana_garrafa']:.3f} vs Banana med={r['mediana_banana']:.3f} | {r['regra']} (Acc 1D={r['acc_1d_pct']}%)")

    print("\nTop-8 Fotos Mais Desafiadoras (erros / menor margem):")
    for d in desafiadoras[:8]:
        st = "ERRO" if d["errou"] else "LIMITE"
        print(f"  - [{st:6s}] {d['filepath']:32s} | {d['real']:7s}->{d['predito']:7s} | sub={d['subclasse']:16s} | IoU={d['iou']:.3f} | |d|={d['margem_abs']:.3f}")

    print("\nTop-8 Fotos que Mais Ajudam (Vetores de Suporte na fronteira corretos):")
    for a in ajuda_lista[:8]:
        print(f"  - {a['filepath']:32s} | sub={a['subclasse']:16s} | {a['origem']:7s} | IoU={a['iou']:.3f} | |d|={a['margem_abs']:.3f}")

    out_json = RES_DIR / "raio_x_dataset_modelos.json"
    out_json.write_text(
        json.dumps(
            {
                "n_imagens": int(len(y)),
                "n_garrafas": int((y == 0).sum()),
                "n_bananas": int((y == 1).sum()),
                "n_support_vectors_total": int(len(sv_indices)),
                "svm_f1_global": round(f1_global, 2),
                "por_subclasse": por_sub,
                "por_origem": por_orig,
                "learning_curve": lc_info,
                "regras_1d_top6": regras_1d,
                "top12_desafiadoras": desafiadoras[:12],
                "top12_mais_ajudam_sv": ajuda_lista[:12],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ Raio-X salvo em {out_json} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
