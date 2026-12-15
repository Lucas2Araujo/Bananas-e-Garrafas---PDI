"""
Escadinha Enxuta & Busca Exaustiva de Blocos (512px + Fechamento 11x11 + Region Filling, n=569):
  1. Busca exaustiva das 127 combinações (2^7 - 1) dos 7 blocos interpretáveis:
     [Solidez, Compacidade, Chain(0,1,7), GLCM(4), LBP(2,6,7,8), Hu(1..4), Hu(5..7)]
  2. Escadinha feature-a-feature (Sequential Forward Selection: 1 -> 15 features) sobre o pool união (20 features)
  3. Gráfico pronto para slide: resultados/graficos/16_escadinha_selecao_enxuta.png
"""

from __future__ import annotations

import itertools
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import _cfg_canal_v
from src.experimentos.benchmark_apresentacao_enxuto import EXTS_CLASSICOS

OUT_JSON = RAIZ / "resultados" / "escadinha_enxuta_512.json"
OUT_GRAF = RAIZ / "resultados" / "graficos" / "16_escadinha_selecao_enxuta.png"


def _cv_rapido(X: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, float, int]:
    f1s, recs = [], []
    erros = 0
    for tr, va in folds:
        clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))])
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[va])
        f1s.append(f1_score(y[va], p, average="macro") * 100.0)
        recs.append(recall_score(y[va], p, average="macro") * 100.0)
        erros += int(np.sum(p != y[va]))
    return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(recs)), erros


def main():
    t0 = time.perf_counter()
    print("=== ESCADINHA ENXUTA & BUSCA EXAUSTIVA (512px + Fechamento 11x11 + Fill) ===")
    cfg = _cfg_canal_v("Mediana", 2.0)
    cfg["resize_max_lado"] = 512
    cfg["resize_pos"] = "antes_seg"
    cfg["morf_ksize"] = 11
    cfg["region_filling"] = True

    ds = extrair_dataset_pipeline(cfg, extratores=EXTS_CLASSICOS, n_aug=0)
    X_all = ds["X_pipe"]
    y = ds["y"]
    ious = np.array(ds["ious"], dtype=np.float32)
    nomes = nomes_features(EXTS_CLASSICOS)
    mapa = {n: i for i, n in enumerate(nomes)}
    print(f"Extraído: n={len(y)} | IoU médio={ious.mean():.4f} (Gar={ious[y==0].mean():.4f}, Ban={ious[y==1].mean():.4f})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for tr, va in skf.split(X_all, y):
        tr_ok = tr[ious[tr] >= 0.25]
        folds.append((tr_ok if len(tr_ok) >= 20 else tr, va))

    # 1) Busca EXAUSTIVA das 127 combinações dos 7 blocos semânticos
    blocos = {
        "Solidez": ["Solidez"],
        "Compacidade": ["Compacidade"],
        "Chain(0,1,7)": ["ChainDiff_0", "ChainDiff_1", "ChainDiff_7"],
        "GLCM(4)": ["Har_Contraste", "Har_Homog", "Har_Energia", "Har_Correl"],
        "LBP(2,6,7,8)": ["LBP_2", "LBP_6", "LBP_7", "LBP_8"],
        "Hu(1..4)": ["Hu_1", "Hu_2", "Hu_3", "Hu_4"],
        "Hu(5..7)": ["Hu_5", "Hu_6", "Hu_7"],
    }
    chaves = list(blocos.keys())
    exaustivo = []
    for r in range(1, len(chaves) + 1):
        for comb in itertools.combinations(chaves, r):
            feats = [f for b in comb for f in blocos[b]]
            idxs = [mapa[f] for f in feats]
            f1_m, f1_s, rec_m, err = _cv_rapido(X_all[:, idxs], y, folds)
            exaustivo.append(
                {
                    "blocos": list(comb),
                    "n_features": len(feats),
                    "f1_mean": round(f1_m, 2),
                    "f1_std": round(f1_s, 2),
                    "recall_macro": round(rec_m, 2),
                    "erros": err,
                }
            )
    exaustivo.sort(key=lambda d: (-d["f1_mean"], d["f1_std"], d["n_features"]))
    print("\n=== TOP 10 COMBINAÇÕES NA BUSCA EXAUSTIVA (127 subconjuntos) ===")
    for it in exaustivo[:10]:
        print(f"  {it['n_features']:2d}d | F1={it['f1_mean']:.2f}% ± {it['f1_std']:.2f} | Err={it['erros']:2d} | {' + '.join(it['blocos'])}")

    # Melhor para cada faixa de dimensão (<=8d, <=10d, <=12d, <=15d)
    print("\n=== MELHOR POR ORÇAMENTO DE DIMENSÃO ===")
    for lim in (6, 8, 10, 12, 15, 20):
        cands = [e for e in exaustivo if e["n_features"] <= lim]
        if cands:
            b = cands[0]
            print(f"  <= {lim:2d}d: {b['n_features']:2d}d | F1={b['f1_mean']:.2f}% ± {b['f1_std']:.2f} | Err={b['erros']:2d} | {' + '.join(b['blocos'])}")

    # 2) Escadinha feature-a-feature (Sequential Forward Selection: 1 -> 15 features)
    pool = [
        "Solidez", "Compacidade",
        "ChainDiff_0", "ChainDiff_1", "ChainDiff_2", "ChainDiff_7",
        "Har_Contraste", "Har_Homog", "Har_Energia", "Har_Correl",
        "LBP_2", "LBP_6", "LBP_7", "LBP_8",
        "Hu_1", "Hu_2", "Hu_3", "Hu_4", "Hu_5", "Hu_6", "Hu_7",
    ]
    escolhidas: list[str] = []
    restantes = list(pool)
    escadinha = []
    print("\n=== ESCADINHA FEATURE-A-FEATURE (Sequential Forward Selection: 1 -> 15) ===")
    for passo in range(1, 16):
        melhor_f = None
        melhor_res = (-1.0, 999.0, 0.0, 999)
        for cand in restantes:
            atual = escolhidas + [cand]
            idxs = [mapa[f] for f in atual]
            res = _cv_rapido(X_all[:, idxs], y, folds)
            # Desempate: maior F1, menor desvio padrão
            if (res[0] > melhor_res[0] + 1e-4) or (abs(res[0] - melhor_res[0]) <= 1e-4 and res[1] < melhor_res[1]):
                melhor_res = res
                melhor_f = cand
        escolhidas.append(melhor_f)
        restantes.remove(melhor_f)
        delta = melhor_res[0] - (escadinha[-1]["f1_mean"] if escadinha else 0.0)
        item = {
            "passo": passo,
            "feature_adicionada": melhor_f,
            "features_ate_aqui": list(escolhidas),
            "f1_mean": round(melhor_res[0], 2),
            "f1_std": round(melhor_res[1], 2),
            "recall_macro": round(melhor_res[2], 2),
            "erros": melhor_res[3],
            "delta_f1": round(delta, 2) if passo > 1 else None,
        }
        escadinha.append(item)
        d_txt = f"({delta:+.2f} pp)" if passo > 1 else "(base)"
        print(f"  Passo {passo:2d} | + {melhor_f:14s} -> F1={item['f1_mean']:.2f}% ± {item['f1_std']:.2f} {d_txt:11s} | Err={item['erros']:2d}")

    # 3) Gerar gráfico 16: Escadinha de Seleção Enxuta
    fig, ax = plt.subplots(figsize=(13.5, 5.4), dpi=220)
    plt.subplots_adjust(top=0.84, bottom=0.22, left=0.07, right=0.98)
    xs = [e["passo"] for e in escadinha]
    ys = [e["f1_mean"] for e in escadinha]
    stds = [e["f1_std"] for e in escadinha]
    lbls = [f"+{e['feature_adicionada']}" for e in escadinha]

    ax.errorbar(xs, ys, yerr=stds, fmt="o-", color="#2563eb", ecolor="#93c5fd", elinewidth=2, capsize=4, lw=2.5, ms=7, label="F1-Macro ± DP (5-Fold SVM)")
    best_i = int(np.argmax(ys))
    ax.plot(xs[best_i], ys[best_i], "o", color="#16a34a", ms=11, zorder=5, label=f"Pico Enxuto: {xs[best_i]} features ({ys[best_i]:.2f}% ± {stds[best_i]:.2f}%)")
    for x_, y_ in zip(xs, ys):
        ax.annotate(f"{y_:.1f}%", (x_, y_), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.3, fontweight="bold", color="#1e3a8a")

    ax.set_xticks(xs)
    ax.set_xticklabels(lbls, rotation=32, ha="right", fontsize=8.8)
    ax.set_ylabel("F1-Macro (%)", fontsize=10.5)
    ax.set_xlabel("Feature Adicionada em Cada Degrau (Sequential Forward Selection)", fontsize=10)
    ax.set_ylim(min(ys) - 5, max(ys) + 4.5)
    ax.set_title("Escadinha de Seleção Enxuta (512 px + Fechamento 11×11 + Region Filling, n=569)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(fontsize=9.5, loc="lower right")
    ax.grid(alpha=0.25)
    plt.savefig(OUT_GRAF, dpi=220)
    plt.close(fig)

    payload = {
        "n_imagens": int(len(y)),
        "iou_mean": round(float(ious.mean()), 4),
        "tempo_s": round(time.perf_counter() - t0, 1),
        "top15_exaustivo_blocos": exaustivo[:15],
        "escadinha_forward": escadinha,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nConcluído em {payload['tempo_s']}s! Salvo em {OUT_JSON} e {OUT_GRAF}")


if __name__ == "__main__":
    main()
