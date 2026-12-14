"""
Ablação Atômica dos Descritores de Forma (Canal V HSV + Otsu γ=1.5):
  Quebra os blocos compostos (forma_inv, hu_inv) em descritores individuais independentes:
    - chain_inv (8d: somente 1ª diferença normalizada do Chain Code)
    - solidez (1d)
    - compacidade (1d)
    - aspect_ratio (1d)
    - excentricidade (1d)
    - hu (7d)
    - fourier (12d)

  Avalia em Stratified 5-Fold CV (SVM RBF + StandardScaler e Random Forest):
    1. Cada descritor de forma ISOLADO.
    2. Cada descritor de forma SOMADO à base de textura (haralick + gabor) para medir ganho marginal real.
    3. Construção incremental passo a passo a partir da textura.

Salva:
  - resultados/ablacao_forma_atomica.json
  - resultados/graficos/10_ablacao_forma_atomica.png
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
from sklearn.metrics import accuracy_score, f1_score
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

EXTRATORES_ATOMICOS = (
    "chain_inv",       # 8
    "compacidade",     # 1
    "solidez",         # 1
    "aspect_ratio",    # 1
    "excentricidade",  # 1
    "hu",              # 7
    "fourier",         # 12
    "haralick",        # 4
    "gabor",           # 16
    "lbp_roi",         # 10
)


def _avaliar(X: np.ndarray, y: np.ndarray, tipo: str) -> tuple[float, float, int]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1s = []
    erros = 0
    for tr, te in cv.split(X, y):
        if tipo == "svm":
            clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42))])
        else:
            clf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        f1s.append(float(f1_score(y[te], p, average="macro", zero_division=0)))
        erros += int(np.sum(p != y[te]))
    return round(float(np.mean(f1s) * 100), 2), round(float(np.std(f1s) * 100), 2), erros


def _gerar_grafico(isolados: list[dict], com_textura: list[dict], base_tex_svm: float, base_tex_rf: float, n_imgs: int, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

    # Painel A: Cada descritor de forma SOZINHO
    labels_a = [r["label"] for r in isolados]
    svm_a = [r["svm_f1"] for r in isolados]
    svm_sa = [r["svm_std"] for r in isolados]
    rf_a = [r["rf_f1"] for r in isolados]
    rf_sa = [r["rf_std"] for r in isolados]
    ya = np.arange(len(labels_a))
    h = 0.36

    ax1.barh(ya - h / 2, rf_a, h, xerr=rf_sa, capsize=3, color="#2563eb", label="Random Forest (F1 ± DP)")
    ax1.barh(ya + h / 2, svm_a, h, xerr=svm_sa, capsize=3, color="#9333ea", label="SVM RBF (F1 ± DP)")
    for i, (rv, rs, sv, ss) in enumerate(zip(rf_a, rf_sa, svm_a, svm_sa)):
        ax1.text(rv + rs + 0.8, i - h / 2, f"{rv:.1f}%", va="center", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax1.text(sv + ss + 0.8, i + h / 2, f"{sv:.1f}%", va="center", fontsize=8, fontweight="bold", color="#581c87")
    ax1.set_yticks(ya)
    ax1.set_yticklabels(labels_a, fontsize=9, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(40, 102)
    ax1.set_xlabel("F1-Macro (%) — 5-Fold CV", fontweight="bold")
    ax1.set_title("A) Poder Individual de Cada Descritor de Forma\n(Usado SOZINHO, sem textura)", fontweight="bold", fontsize=10.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    # Painel B: Ganho Marginal ao somar cada descritor à Textura (Haralick + Gabor)
    labels_b = [r["label"] for r in com_textura]
    svm_b = [r["svm_f1"] for r in com_textura]
    svm_sb = [r["svm_std"] for r in com_textura]
    rf_b = [r["rf_f1"] for r in com_textura]
    rf_sb = [r["rf_std"] for r in com_textura]
    yb = np.arange(len(labels_b))

    ax2.barh(yb - h / 2, rf_b, h, xerr=rf_sb, capsize=3, color="#2563eb", label="Random Forest (F1 ± DP)")
    ax2.barh(yb + h / 2, svm_b, h, xerr=svm_sb, capsize=3, color="#9333ea", label="SVM RBF (F1 ± DP)")
    ax2.axvline(base_tex_svm, color="#9333ea", linestyle=":", lw=1.4, alpha=0.75, label=f"Base Só Textura SVM ({base_tex_svm:.1f}%)")
    ax2.axvline(base_tex_rf, color="#2563eb", linestyle=":", lw=1.4, alpha=0.75, label=f"Base Só Textura RF ({base_tex_rf:.1f}%)")
    for i, (rv, rs, sv, ss) in enumerate(zip(rf_b, rf_sb, svm_b, svm_sb)):
        ax2.text(rv + rs + 0.5, i - h / 2, f"{rv:.1f}%", va="center", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax2.text(sv + ss + 0.5, i + h / 2, f"{sv:.1f}%", va="center", fontsize=8, fontweight="bold", color="#581c87")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontsize=9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(80, 102)
    ax2.set_xlabel("F1-Macro (%) — 5-Fold CV", fontweight="bold")
    ax2.set_title("B) Ganho Marginal com Textura (Haralick + Gabor)\n(Base Textura + 1 Descritor de Forma por vez)", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(
        f"Ablação Atômica dos Descritores de Forma — Canal V (HSV) + Otsu γ=1.5 ({n_imgs} imagens)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gráfico salvo: {out_path}")


def main() -> None:
    t0 = time.perf_counter()
    print("[*] Extraindo descritores atômicos no Canal V (HSV) ...")
    dados = extrair_dataset_pipeline(CFG_PADRAO_V, extratores=EXTRATORES_ATOMICOS)
    X_all = dados["X_pipe"]
    y = dados["y"]
    nomes_all = nomes_features(EXTRATORES_ATOMICOS)

    # Mapa de índices por extrator atômico
    offsets = {}
    pos = 0
    for ext in EXTRATORES_ATOMICOS:
        n_e = len(nomes_features((ext,)))
        offsets[ext] = list(range(pos, pos + n_e))
        pos += n_e

    def _cols(exts: tuple[str, ...]) -> list[int]:
        out = []
        for e in exts:
            out.extend(offsets[e])
        return out

    atomicos_forma = [
        ("solidez",        "Solidez (1d)"),
        ("hu",             "Momentos de Hu (7d)"),
        ("chain_inv",      "Chain Code Inv. (8d)"),
        ("fourier",        "Fourier (12d)"),
        ("aspect_ratio",   "Aspect Ratio (1d)"),
        ("compacidade",    "Compacidade (1d)"),
        ("excentricidade", "Excentricidade (1d)"),
    ]

    print(f"\n=== 1. CADA DESCRITOR DE FORMA SOZINHO ({len(y)} imagens) ===")
    res_isolados = []
    for key, label in atomicos_forma:
        X = X_all[:, _cols((key,))]
        sm, ss, se = _avaliar(X, y, "svm")
        rm, rs, re = _avaliar(X, y, "rf")
        res_isolados.append({"key": key, "label": label, "svm_f1": sm, "svm_std": ss, "svm_err": se, "rf_f1": rm, "rf_std": rs, "rf_err": re})
        print(f"  {label:24s} | SVM F1: {sm:5.2f}±{ss:4.2f}% ({se:3d}e) | RF F1: {rm:5.2f}±{rs:4.2f}% ({re:3d}e)")
    res_isolados.sort(key=lambda r: r["svm_f1"], reverse=True)

    # Base só textura (Haralick + Gabor)
    base_tex = ("haralick", "gabor")
    bt_sm, bt_ss, bt_se = _avaliar(X_all[:, _cols(base_tex)], y, "svm")
    bt_rm, bt_rs, bt_re = _avaliar(X_all[:, _cols(base_tex)], y, "rf")
    print(f"\n=== 2. GANHO MARGINAL SOBRE TEXTURA (Base Haralick+Gabor: SVM={bt_sm:.2f}%, RF={bt_rm:.2f}%) ===")
    res_com_tex = []
    for key, label in atomicos_forma:
        X = X_all[:, _cols(base_tex + (key,))]
        sm, ss, se = _avaliar(X, y, "svm")
        rm, rs, re = _avaliar(X, y, "rf")
        res_com_tex.append({
            "key": key,
            "label": f"+ {label}",
            "svm_f1": sm, "svm_std": ss, "svm_delta": round(sm - bt_sm, 2),
            "rf_f1": rm, "rf_std": rs, "rf_delta": round(rm - bt_rm, 2),
        })
        print(
            f"  Textura + {label:22s} | SVM: {sm:5.2f}±{ss:4.2f}% ({sm-bt_sm:+5.2f} pp) "
            f"| RF: {rm:5.2f}±{rs:4.2f}% ({rm-bt_rm:+5.2f} pp)"
        )
    res_com_tex.sort(key=lambda r: r["svm_f1"], reverse=True)

    # 3. Construção incremental limpa
    print("\n=== 3. CONSTRUÇÃO INCREMENTAL (Textura -> adicionando 1 bloco de forma por vez) ===")
    passos = [
        ("Base: Haralick + Gabor (20d)",                           ("haralick", "gabor")),
        ("+ Solidez (21d)",                                        ("haralick", "gabor", "solidez")),
        ("+ Solidez + ChainInv (29d)",                             ("haralick", "gabor", "solidez", "chain_inv")),
        ("+ Solidez + ChainInv + Compacidade (30d)",               ("haralick", "gabor", "solidez", "chain_inv", "compacidade")),
        ("+ Solidez + ChainInv + Comp + AspectRatio (31d)",        ("haralick", "gabor", "solidez", "chain_inv", "compacidade", "aspect_ratio")),
        ("+ ... + Excentricidade (32d)",                           ("haralick", "gabor", "solidez", "chain_inv", "compacidade", "aspect_ratio", "excentricidade")),
        ("+ ... + Hu (39d)",                                       ("haralick", "gabor", "solidez", "chain_inv", "compacidade", "aspect_ratio", "excentricidade", "hu")),
        ("+ ... + LBP_ROI (49d)",                                  ("haralick", "gabor", "solidez", "chain_inv", "compacidade", "aspect_ratio", "excentricidade", "hu", "lbp_roi")),
    ]
    res_inc = []
    for label, exts in passos:
        X = X_all[:, _cols(exts)]
        sm, ss, se = _avaliar(X, y, "svm")
        rm, rs, re = _avaliar(X, y, "rf")
        res_inc.append({"label": label, "svm_f1": sm, "svm_std": ss, "svm_err": se, "rf_f1": rm, "rf_std": rs, "rf_err": re})
        print(f"  {label:50s} | SVM: {sm:5.2f}±{ss:4.2f}% ({se:2d}e) | RF: {rm:5.2f}±{rs:4.2f}% ({re:2d}e)")

    _gerar_grafico(res_isolados, res_com_tex, bt_sm, bt_rm, len(y), GRAF_DIR / "10_ablacao_forma_atomica.png")

    out_json = RES_DIR / "ablacao_forma_atomica.json"
    out_json.write_text(
        json.dumps(
            {
                "n_imagens": int(len(y)),
                "tempo_s": round(time.perf_counter() - t0, 1),
                "base_textura": {"svm_f1": bt_sm, "rf_f1": bt_rm},
                "isolados": res_isolados,
                "ganho_marginal_com_textura": res_com_tex,
                "incremental": res_inc,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ Salvo em {out_json} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
