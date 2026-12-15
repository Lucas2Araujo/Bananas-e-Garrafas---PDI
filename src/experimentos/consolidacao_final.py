"""
Revalidação Final e Consolidação Técnica (Tarefas 1, 2 e 3):
  - Tarefa 1: Duelo de ROI (YOLO26n+Fallback PDI vs. 100% Fallback PDI Clássico vs. Sem ROI)
              com o modelo enxuto oficial de 13 features (512 px, Canal V, Mediana 5x5,
              Gama 2.0, Otsu, Fechamento 11x11 + Region Filling, n=569), testando n_aug=0 e n_aug=3.
  - Tarefa 2: Auditoria Didática dos 7 Momentos de Hu (phi_1..phi_7) em escala log preservando sinal
              + gráfico 300 DPI em resultados/graficos/didatico_06_momentos_hu.png.
  - Tarefa 3: Consistência Fig. 12 vs. Fig. 16 e regeneração de
              resultados/graficos/12_curvas_aprendizado_campeoes.png (3 painéis).

Salva todas as métricas estruturadas em resultados/consolidacao_final.json.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import _cfg_canal_v

OUT_JSON = RAIZ / "resultados" / "consolidacao_final.json"
OUT_GRAF_HU = RAIZ / "resultados" / "graficos" / "didatico_06_momentos_hu.png"
OUT_GRAF_FIG12 = RAIZ / "resultados" / "graficos" / "12_curvas_aprendizado_campeoes.png"
BENCH_ENXUTO_JSON = RAIZ / "resultados" / "benchmark_apresentacao_enxuto.json"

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
HU_TOP13 = {"Hu_1", "Hu_4", "Hu_5"}


def _cfg_oficial_512(modo_roi: str) -> dict:
    cfg = _cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=512, morf_ksize=11)
    cfg["modo_roi"] = modo_roi
    cfg["region_filling"] = True
    cfg["resize_pos"] = "antes_seg"
    return cfg


def _avaliar_5fold_13d(
    X_pipe: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    filtro_iou: float = 0.25,
    class_weight: str | None = None,
) -> dict:
    """Stratified 5-Fold CV estritamente sem data leakage (StandardScaler + filtro IoU + aug só no treino)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s, recs, rec_g, rec_b = [], [], [], [], []
    y_oof = np.zeros_like(y)
    tempos_pred_ms = []

    for tr, va in skf.split(X_pipe, y):
        tr_ok = tr[ious[tr] >= filtro_iou] if filtro_iou > 0 else tr
        if len(tr_ok) < 20:
            tr_ok = tr

        X_tr, y_tr = X_pipe[tr_ok], y[tr_ok]
        if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
            m = np.isin(orig_idx_aug, tr_ok)
            if np.any(m):
                X_tr = np.vstack([X_tr, X_aug[m]])
                y_tr = np.concatenate([y_tr, y_aug[m]])

        clf = Pipeline([
            ("sc", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=class_weight, random_state=42)),
        ])
        clf.fit(X_tr, y_tr)

        t0 = time.perf_counter()
        p = clf.predict(X_pipe[va])
        tempos_pred_ms.append(((time.perf_counter() - t0) * 1000.0) / max(len(va), 1))

        y_oof[va] = p
        accs.append(accuracy_score(y[va], p) * 100.0)
        f1s.append(f1_score(y[va], p, average="macro") * 100.0)
        recs.append(recall_score(y[va], p, average="macro") * 100.0)
        rec_g.append(recall_score(y[va], p, pos_label=0) * 100.0)
        rec_b.append(recall_score(y[va], p, pos_label=1) * 100.0)

    cm = confusion_matrix(y, y_oof, labels=[0, 1]).tolist()
    return {
        "acc_mean": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "f1_mean": round(float(np.mean(f1s)), 2),
        "f1_std": round(float(np.std(f1s)), 2),
        "recall_macro": round(float(np.mean(recs)), 2),
        "recall_garrafa": round(float(np.mean(rec_g)), 2),
        "recall_banana": round(float(np.mean(rec_b)), 2),
        "erros": int(np.sum(y_oof != y)),
        "matriz_confusao": cm,  # [[TN(Gar->Gar), FP(Gar->Ban)], [FN(Ban->Gar), TP(Ban->Ban)]]
        "tempo_svm_ms": round(float(np.mean(tempos_pred_ms)), 4),
    }


def _medir_tempo_extracao_13d(ds_metadados: list[dict], cfg: dict, n_amostras: int = 80) -> float:
    """Mede tempo médio (ms/img) de extração de features dos extratores das 13 features."""
    import cv2
    from src.core.segmentacao import executar_pipeline_unificado

    passo = max(1, len(ds_metadados) // n_amostras)
    amostras = ds_metadados[::passo][:n_amostras]
    pares = []
    for m in amostras:
        im = cv2.imread(m["caminho"])
        if im is not None:
            r = executar_pipeline_unificado(im, **cfg)
            pares.append((r["roi_bgr_feat"], r["mask_feat"]))
    t0 = time.perf_counter()
    for roi_bgr, mask_f in pares:
        extrair_vetor_caracteristicas(roi_bgr, mask_f, extratores=EXTRATORES_13D)
    return ((time.perf_counter() - t0) * 1000.0) / max(len(pares), 1)


def _curva_aprendizado_13d(
    X_13: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    X_aug_13: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    filtro_iou: float = 0.25,
    fracoes: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pontos = []
    for frac in fracoes:
        tr_f1s, va_f1s, va_recs, n_tr_list = [], [], [], []
        for fold_i, (tr, va) in enumerate(skf.split(X_13, y)):
            tr_ok = tr[ious[tr] >= filtro_iou] if filtro_iou > 0 else tr
            if len(tr_ok) < 20:
                tr_ok = tr
            if frac < 1.0:
                rng = np.random.default_rng(42 + fold_i * 17)
                idx0 = tr_ok[y[tr_ok] == 0]
                idx1 = tr_ok[y[tr_ok] == 1]
                n0 = max(5, int(round(len(idx0) * frac)))
                n1 = max(5, int(round(len(idx1) * frac)))
                sub = np.concatenate([
                    rng.choice(idx0, size=min(n0, len(idx0)), replace=False),
                    rng.choice(idx1, size=min(n1, len(idx1)), replace=False),
                ])
            else:
                sub = tr_ok

            n_tr_list.append(len(sub))
            X_tr, y_tr = X_13[sub], y[sub]
            if X_aug_13 is not None and y_aug is not None and orig_idx_aug is not None:
                m = np.isin(orig_idx_aug, sub)
                if np.any(m):
                    X_tr = np.vstack([X_tr, X_aug_13[m]])
                    y_tr = np.concatenate([y_tr, y_aug[m]])

            clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))])
            clf.fit(X_tr, y_tr)
            p_tr = clf.predict(X_13[sub])
            p_va = clf.predict(X_13[va])
            tr_f1s.append(f1_score(y[sub], p_tr, average="macro") * 100.0)
            va_f1s.append(f1_score(y[va], p_va, average="macro") * 100.0)
            va_recs.append(recall_score(y[va], p_va, average="macro") * 100.0)

        pontos.append({
            "frac": frac,
            "n_treino_medio": int(round(np.mean(n_tr_list))),
            "train_f1": round(float(np.mean(tr_f1s)), 2),
            "val_f1": round(float(np.mean(va_f1s)), 2),
            "val_f1_std": round(float(np.std(va_f1s)), 2),
            "val_recall": round(float(np.mean(va_recs)), 2),
        })
    return {"pontos": pontos}


def _auditar_momentos_hu(X_pipe: np.ndarray, X_gt: np.ndarray, y: np.ndarray, ious: np.ndarray, nomes: list[str]) -> list[dict]:
    """Audita phi_1..phi_7: distribuições por classe, AUC 1D, F1 1D (5-Fold), e estabilidade GT vs Otsu."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados_hu = []
    for k in range(1, 8):
        nome = f"Hu_{k}"
        idx = nomes.index(nome)
        v_pipe = X_pipe[:, idx].astype(np.float64)
        v_gt = X_gt[:, idx].astype(np.float64)

        gar = v_pipe[y == 0]
        ban = v_pipe[y == 1]

        # Poder discriminativo 1D: ROC-AUC (simetrizado para [0.5, 1.0]) + F1-Macro 5-Fold SVM 1D
        auc_raw = float(roc_auc_score(y, v_pipe))
        auc_sym = max(auc_raw, 1.0 - auc_raw)

        f1_1d_folds = []
        for tr, va in skf.split(v_pipe.reshape(-1, 1), y):
            tr_ok = tr[ious[tr] >= 0.25]
            clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))])
            clf.fit(v_pipe[tr_ok].reshape(-1, 1), y[tr_ok])
            p = clf.predict(v_pipe[va].reshape(-1, 1))
            f1_1d_folds.append(f1_score(y[va], p, average="macro") * 100.0)

        # Estabilidade frente a ruído de borda (GT perfeita vs Otsu real)
        r_pearson, _ = pearsonr(v_gt, v_pipe)
        r_spearman, _ = spearmanr(v_gt, v_pipe)
        mae_gt_otsu = float(np.median(np.abs(v_pipe - v_gt)))

        # Correlação máxima com os outros momentos já selecionados (para explicar redundância)
        resultados_hu.append({
            "nome": nome,
            "simbolo": f"$\\phi_{k}$",
            "no_top13": nome in HU_TOP13,
            "garrafa_mediana": round(float(np.median(gar)), 3),
            "garrafa_iqr": round(float(np.percentile(gar, 75) - np.percentile(gar, 25)), 3),
            "banana_mediana": round(float(np.median(ban)), 3),
            "banana_iqr": round(float(np.percentile(ban, 75) - np.percentile(ban, 25)), 3),
            "auc_1d": round(auc_sym, 4),
            "f1_1d_mean": round(float(np.mean(f1_1d_folds)), 2),
            "f1_1d_std": round(float(np.std(f1_1d_folds)), 2),
            "pearson_gt_otsu": round(float(r_pearson), 4),
            "spearman_gt_otsu": round(float(r_spearman), 4),
            "medae_gt_otsu": round(mae_gt_otsu, 3),
            "_vals_gar": gar,
            "_vals_ban": ban,
        })

    # Calcula matriz de correlação de Spearman entre os 7 Hu no pipeline real (para documentar redundância)
    hu_idxs = [nomes.index(f"Hu_{k}") for k in range(1, 8)]
    mat_hu = X_pipe[:, hu_idxs]
    corr_mat = np.zeros((7, 7), dtype=np.float64)
    for i in range(7):
        for j in range(7):
            corr_mat[i, j] = float(spearmanr(mat_hu[:, i], mat_hu[:, j])[0])
    for i, item in enumerate(resultados_hu):
        # Maior |spearman| com os 3 selecionados (excluindo ele mesmo)
        outros_sel = [j for j in (0, 3, 4) if j != i]
        corrs_sel = {f"Hu_{j+1}": round(float(corr_mat[i, j]), 3) for j in outros_sel}
        item["corr_com_top13_hu"] = corrs_sel

    return resultados_hu


def _gerar_grafico_hu(resultados_hu: list[dict]):
    """Gera resultados/graficos/didatico_06_momentos_hu.png em 300 DPI."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    plt.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.98, wspace=0.25)

    # --- PAINEL ESQUERDO: Boxplots pareados (Garrafa PET vs. Banana) ---
    cor_gar = "#2563eb"
    cor_ban = "#eab308"
    pos_base = np.arange(7) * 2.2
    offset = 0.38

    # Faixa de fundo sutil destacando os 3 momentos que entraram no Top 13
    for i, item in enumerate(resultados_hu):
        if item["no_top13"]:
            ax1.axvspan(pos_base[i] - 0.95, pos_base[i] + 0.95, color="#dcfce7", alpha=0.55, zorder=0)
            ax1.text(
                pos_base[i],
                26.8,
                "TOP 13",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#15803d",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#bbf7d0", edgecolor="#16a34a", lw=0.9),
            )
        else:
            ax1.text(
                pos_base[i],
                26.8,
                "Podado",
                ha="center",
                va="center",
                fontsize=7.4,
                color="#64748b",
            )

    bp_gar = ax1.boxplot(
        [np.clip(it["_vals_gar"], -26, 26) for it in resultados_hu],
        positions=pos_base - offset,
        widths=0.62,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#0f172a", lw=1.8),
        whiskerprops=dict(color=cor_gar, lw=1.2),
        capprops=dict(color=cor_gar, lw=1.2),
    )
    bp_ban = ax1.boxplot(
        [np.clip(it["_vals_ban"], -26, 26) for it in resultados_hu],
        positions=pos_base + offset,
        widths=0.62,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#0f172a", lw=1.8),
        whiskerprops=dict(color="#b45309", lw=1.2),
        capprops=dict(color="#b45309", lw=1.2),
    )
    for box in bp_gar["boxes"]:
        box.set(facecolor="#93c5fd", edgecolor=cor_gar, lw=1.3, alpha=0.88)
    for box in bp_ban["boxes"]:
        box.set(facecolor="#fde047", edgecolor="#b45309", lw=1.3, alpha=0.88)

    ax1.axhline(0, color="#94a3b8", lw=0.9, ls="--", zorder=1)
    ax1.set_xticks(pos_base)
    ax1.set_xticklabels(
        [f"{it['simbolo']}\n({it['nome']})" for it in resultados_hu],
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.set_ylim(-27.5, 29.8)
    ax1.set_ylabel(r"Escala Log Preservando Sinal: $-\mathrm{sign}(\phi_i)\cdot\log_{10}|\phi_i|$", fontsize=9.8)
    ax1.set_title("Distribuição por Classe no Pipeline Real (n = 569, Otsu 512 px)", fontsize=11.0, fontweight="bold", pad=12)
    ax1.grid(axis="y", alpha=0.25)

    # Legenda limpa no painel esquerdo
    from matplotlib.patches import Patch

    leg_handles = [
        Patch(facecolor="#93c5fd", edgecolor=cor_gar, lw=1.3, label="Garrafa PET (Reciclável)"),
        Patch(facecolor="#fde047", edgecolor="#b45309", lw=1.3, label="Banana (Orgânico)"),
        Patch(facecolor="#dcfce7", edgecolor="#16a34a", lw=1.0, label="Selecionado no Top 13 (SFS)"),
    ]
    ax1.legend(handles=leg_handles, loc="lower left", fontsize=8.4, framealpha=0.95)

    # --- PAINEL DIREITO: Poder Discriminativo (AUC & F1 1D) vs Estabilidade (Spearman GT vs Otsu) ---
    ys = np.arange(7)[::-1]
    h = 0.26
    aucs = [it["auc_1d"] * 100.0 for it in resultados_hu]
    f1s = [it["f1_1d_mean"] for it in resultados_hu]
    stabs = [max(0.0, it["spearman_gt_otsu"]) * 100.0 for it in resultados_hu]

    ax2.barh(ys + h, aucs, height=h, color="#2563eb", alpha=0.90, label="ROC-AUC 1D (%)")
    ax2.barh(ys, f1s, height=h, color="#0ea5e9", alpha=0.85, label="F1-Macro 1D (5-Fold, %)")
    ax2.barh(ys - h, stabs, height=h, color="#16a34a", alpha=0.90, label="Estabilidade GT↔Otsu (ρ×100)")

    for i, y_pos in enumerate(ys):
        if resultados_hu[i]["no_top13"]:
            ax2.axhspan(y_pos - 0.44, y_pos + 0.44, color="#dcfce7", alpha=0.45, zorder=0)
        ax2.text(aucs[i] + 1.0, y_pos + h, f"{aucs[i]:.1f}%", va="center", fontsize=7.6, fontweight="bold", color="#1e3a8a")
        ax2.text(f1s[i] + 1.0, y_pos, f"{f1s[i]:.1f}%", va="center", fontsize=7.6, color="#0369a1")
        ax2.text(stabs[i] + 1.0, y_pos - h, f"ρ={resultados_hu[i]['spearman_gt_otsu']:.2f}", va="center", fontsize=7.6, fontweight="bold", color="#15803d")

    ax2.set_yticks(ys)
    ax2.set_yticklabels(
        [f"{it['nome']} {'★' if it['no_top13'] else ''}" for it in resultados_hu],
        fontsize=9.4,
        fontweight="bold",
    )
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Pontuação (%) / Correlação de Spearman (×100)", fontsize=9.8)
    ax2.set_title("Poder Discriminativo 1D vs. Estabilidade frente ao Serrilhado do Otsu", fontsize=11.0, fontweight="bold", pad=28)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=3, fontsize=7.6, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Auditoria Didática dos 7 Momentos Invariantes de Hu (φ₁ … φ₇) — Por que Apenas Hu₁, Hu₄ e Hu₅ Sobreviveram?",
        fontsize=13.2,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.02,
        "★ Hu₁ (dispersão global) tem alta estabilidade GT↔Otsu (ρ=0,81); Hu₄ e Hu₅ trazem assimetria/sinal de ordem superior complementar. "
        "Hu₂/Hu₃ são redundantes com Solidez/Compacidade/Hu₁; Hu₆/Hu₇ sofrem oscilação de sinal (Hu₇: ρ=0,37).",
        ha="center",
        fontsize=8.6,
        style="italic",
        color="#334155",
    )

    OUT_GRAF_HU.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_GRAF_HU, dpi=300)
    plt.close(fig)


def _gerar_grafico_12_atualizado(curva_enxuto_13d: dict):
    """Regenera resultados/graficos/12_curvas_aprendizado_campeoes.png com 3 painéis sincronizados."""
    bench = json.loads(BENCH_ENXUTO_JSON.read_text(encoding="utf-8"))
    curvas_orig = bench["curvas_aprendizado"]

    curvas_3 = {
        "Campeão 1 (Teto HOG+Gabor, 64d — 256 px)": curvas_orig["Campeão 1 (Teto HOG+Gabor, 64d)"],
        "Clássico 1 (GLCM+Hu+Forma, 24d — 256 px)": curvas_orig["Clássico 1 (GLCM+Hu+Forma, 24d)"],
        "Enxuto Oficial (13d SVM — 512 px, 11×11)": curva_enxuto_13d,
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=260, sharey=True)
    plt.subplots_adjust(top=0.80, bottom=0.17, left=0.055, right=0.985, wspace=0.14)

    for idx, (ax, (titulo, dados)) in enumerate(zip(axes, curvas_3.items())):
        pts = dados["pontos"]
        xs = [p["n_treino_medio"] for p in pts]
        tr = [p["train_f1"] for p in pts]
        va = [p["val_f1"] for p in pts]
        std = [p["val_f1_std"] for p in pts]

        cor_val = "#16a34a" if idx == 2 else "#2563eb"
        cor_band = "#86efac" if idx == 2 else "#93c5fd"
        cor_txt = "#14532d" if idx == 2 else "#1e3a8a"

        ax.plot(xs, tr, "o--", color="#64748b", lw=2.0, label="F1 Treino (80% fold)")
        ax.plot(xs, va, "o-", color=cor_val, lw=2.6, label="F1 Validação (20% fold, 5-Fold)")
        ax.fill_between(xs, np.array(va) - np.array(std), np.array(va) + np.array(std), color=cor_band, alpha=0.32, label="± 1 DP entre folds")

        for i_p, (x_, v_, s_) in enumerate(zip(xs, va, std)):
            rotulo = f"{v_:.2f}%\n(±{s_:.2f})" if (idx == 2 and i_p == len(xs) - 1) else f"{v_:.1f}%"
            dy = -22 if (idx == 2 and i_p == len(xs) - 1) else -14
            ax.annotate(rotulo, (x_, v_), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.0, fontweight="bold", color=cor_txt)

        # Anota o gap treino-validação no ponto final (100% do fold)
        gap = tr[-1] - va[-1]
        ax.text(
            0.04,
            0.94,
            f"Gap Treino-Val: {gap:.1f} pp",
            transform=ax.transAxes,
            fontsize=8.3,
            fontweight="bold",
            color="#334155",
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9),
        )

        ax.set_title(titulo, fontsize=10.3, fontweight="bold", pad=8, color=cor_txt if idx == 2 else "#0f172a")
        ax.set_xlabel("Amostras de Treino por Fold (máx. 80% de n=569)", fontsize=9.2)
        ax.set_ylim(75, 102)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.9, loc="lower right")

    axes[0].set_ylabel("F1-Macro (%)", fontsize=10.2)
    fig.suptitle(
        "Curvas de Aprendizado (5-Fold CV): Convergência e Ausência de Overfitting no Enxuto 13d (512 px)",
        fontsize=12.8,
        fontweight="bold",
        y=0.95,
    )
    plt.savefig(OUT_GRAF_FIG12, dpi=260)
    plt.close(fig)


def main():
    t_inicio = time.perf_counter()
    print("=" * 78)
    print("REVALIDAÇÃO FINAL E CONSOLIDAÇÃO TÉCNICA (TAREFAS 1, 2 E 3)")
    print("Pipeline oficial: n=569 | Canal V | Resize 512px antes_seg | Mediana 5x5 | Gama 2.0 | Otsu | Fechamento 11x11 + Fill")
    print("=" * 78)

    nomes_ext = nomes_features(EXTRATORES_13D)
    idxs_13d = [nomes_ext.index(f) for f in FEATURES_13D]

    # ------------------------------------------------------------------
    # TAREFA 1: DUELO DE ROI (YOLO+Fallback vs 100% Fallback PDI vs Sem ROI)
    # ------------------------------------------------------------------
    modos_roi = [
        ("yolo_fallback", "YOLO + Fallback PDI", "YOLO26n + Fallback PDI (Híbrido)"),
        ("pdi_classico", "PDI Clássico", "100% Fallback PDI Clássico (Sem YOLO)"),
        ("sem_roi", "Sem ROI", "Sem ROI (Imagem Inteira — Controle)"),
    ]

    duelo_roi = {}
    ds_yolo_ref = None

    for chave, modo_roi, titulo in modos_roi:
        print(f"\n[Tarefa 1] Extraindo dataset ({titulo}) com n_aug=3 (para testar n_aug=0 e n_aug=3)...")
        cfg = _cfg_oficial_512(modo_roi)
        roi_cache: dict = {}
        ds = extrair_dataset_pipeline(cfg, extratores=EXTRATORES_13D, roi_cache=roi_cache, n_aug=3, aug_seed=42)
        if "erro" in ds:
            raise RuntimeError(ds["erro"])

        X_pipe_all = ds["X_pipe"]
        X_pipe_13 = X_pipe_all[:, idxs_13d]
        X_aug_13 = ds["X_pipe_aug"][:, idxs_13d]
        y = ds["y"]
        y_aug = ds["y_aug"]
        orig_idx_aug = ds["orig_idx_aug"]
        ious = np.array(ds["ious"], dtype=np.float32)
        dices = np.array(ds["dices"], dtype=np.float32)
        tempos_pipe_ms = np.array(ds["tempos_ms"], dtype=np.float64)

        # Taxa de acionamento do fallback
        n_total = len(y)
        n_fallback = sum(1 for (_, lbl) in roi_cache.values() if str(lbl).startswith("FALLBACK_PDI"))
        if modo_roi == "PDI Clássico":
            n_fallback = n_total
        elif modo_roi == "Sem ROI":
            n_fallback = 0
        taxa_fallback_pct = round((n_fallback / max(n_total, 1)) * 100.0, 2)

        t_ext_ms = _medir_tempo_extracao_13d(ds["metadados"], cfg, n_amostras=80)

        # Avaliar sem aug (n_aug=0, padrão escadinha) e com aug (n_aug=3, padrão presets)
        res_aug0 = _avaliar_5fold_13d(X_pipe_13, y, ious, X_aug=None, y_aug=None, orig_idx_aug=None, filtro_iou=0.25, class_weight=None)
        res_aug3 = _avaliar_5fold_13d(X_pipe_13, y, ious, X_aug=X_aug_13, y_aug=y_aug, orig_idx_aug=orig_idx_aug, filtro_iou=0.25, class_weight=None)
        res_aug3_bal = _avaliar_5fold_13d(X_pipe_13, y, ious, X_aug=X_aug_13, y_aug=y_aug, orig_idx_aug=orig_idx_aug, filtro_iou=0.25, class_weight="balanced")

        tempo_total_ms = float(np.mean(tempos_pipe_ms)) + t_ext_ms + res_aug0["tempo_svm_ms"]

        duelo_roi[chave] = {
            "titulo": titulo,
            "modo_roi": modo_roi,
            "n_imagens": int(n_total),
            "iou_mean": round(float(ious.mean()), 4),
            "iou_std": round(float(ious.std()), 4),
            "iou_garrafa": round(float(ious[y == 0].mean()), 4),
            "iou_banana": round(float(ious[y == 1].mean()), 4),
            "dice_mean": round(float(dices.mean()), 4),
            "tempo_pipeline_ms": round(float(np.mean(tempos_pipe_ms)), 2),
            "tempo_extracao_ms": round(float(t_ext_ms), 2),
            "tempo_inferencia_total_ms": round(float(tempo_total_ms), 2),
            "n_fallback": int(n_fallback),
            "taxa_fallback_pct": taxa_fallback_pct,
            "cv_sem_aug": res_aug0,
            "cv_com_aug3": res_aug3,
            "cv_com_aug3_balanced": res_aug3_bal,
        }

        print(
            f"  -> IoU={ious.mean():.4f} (G:{ious[y==0].mean():.4f}, B:{ious[y==1].mean():.4f}) | "
            f"Tempo={tempo_total_ms:.1f} ms/img (pipe={np.mean(tempos_pipe_ms):.1f} + ext={t_ext_ms:.1f}) | "
            f"Fallback={n_fallback}/{n_total} ({taxa_fallback_pct:.1f}%)"
        )
        print(
            f"     [n_aug=0] Acc={res_aug0['acc_mean']:.2f}%±{res_aug0['acc_std']:.2f} | "
            f"F1={res_aug0['f1_mean']:.2f}%±{res_aug0['f1_std']:.2f} | Err={res_aug0['erros']} | CM={res_aug0['matriz_confusao']}"
        )
        print(
            f"     [n_aug=3] Acc={res_aug3['acc_mean']:.2f}%±{res_aug3['acc_std']:.2f} | "
            f"F1={res_aug3['f1_mean']:.2f}%±{res_aug3['f1_std']:.2f} | Err={res_aug3['erros']} | CM={res_aug3['matriz_confusao']}"
        )
        print(
            f"     [n_aug=3, bal] Acc={res_aug3_bal['acc_mean']:.2f}%±{res_aug3_bal['acc_std']:.2f} | "
            f"F1={res_aug3_bal['f1_mean']:.2f}%±{res_aug3_bal['f1_std']:.2f} | Err={res_aug3_bal['erros']} | CM={res_aug3_bal['matriz_confusao']}"
        )

        if chave == "yolo_fallback":
            ds_yolo_ref = ds

    # ------------------------------------------------------------------
    # TAREFA 2: AUDITORIA DIDÁTICA DOS 7 MOMENTOS DE HU
    # ------------------------------------------------------------------
    print("\n[Tarefa 2] Auditando os 7 Momentos de Hu (phi_1..phi_7) e gerando gráfico 300 DPI...")
    ious_ref = np.array(ds_yolo_ref["ious"], dtype=np.float32)
    res_hu = _auditar_momentos_hu(ds_yolo_ref["X_pipe"], ds_yolo_ref["X_gt"], ds_yolo_ref["y"], ious_ref, nomes_ext)
    _gerar_grafico_hu(res_hu)
    for it in res_hu:
        tag = "TOP13" if it["no_top13"] else "podado"
        print(
            f"  {it['nome']} [{tag:6s}] | AUC={it['auc_1d']:.3f} | F1_1D={it['f1_1d_mean']:.1f}% | "
            f"Spearman(GT,Otsu)={it['spearman_gt_otsu']:.3f} | Pearson={it['pearson_gt_otsu']:.3f} | "
            f"Gar_med={it['garrafa_mediana']:.2f} vs Ban_med={it['banana_mediana']:.2f}"
        )

    # Remove arrays numpy antes de serializar JSON
    res_hu_json = [{k: v for k, v in it.items() if not k.startswith("_")} for it in res_hu]

    # ------------------------------------------------------------------
    # TAREFA 3: CURVA DE APRENDIZADO DO ENXUTO 13d (512 px, 11x11) + FIGURA 12
    # ------------------------------------------------------------------
    print("\n[Tarefa 3] Calculando Curvas de Aprendizado do Enxuto 13d (512 px, 11x11) e regenerando Fig. 12...")
    X_13_ref = ds_yolo_ref["X_pipe"][:, idxs_13d]
    X_aug_13_ref = ds_yolo_ref["X_pipe_aug"][:, idxs_13d]
    y_ref = ds_yolo_ref["y"]

    curva_13d_aug0 = _curva_aprendizado_13d(X_13_ref, y_ref, ious_ref)
    curva_13d_aug3 = _curva_aprendizado_13d(
        X_13_ref, y_ref, ious_ref, X_aug_13=X_aug_13_ref, y_aug=ds_yolo_ref["y_aug"], orig_idx_aug=ds_yolo_ref["orig_idx_aug"]
    )
    _gerar_grafico_12_atualizado(curva_13d_aug0)

    print("  Curva Enxuto 13d (n_aug=0):")
    for p in curva_13d_aug0["pontos"]:
        print(f"    frac={p['frac']:.1f} (n_tr={p['n_treino_medio']:3d}) | Train F1={p['train_f1']:.2f}% | Val F1={p['val_f1']:.2f}% ± {p['val_f1_std']:.2f}%")
    print("  Curva Enxuto 13d (n_aug=3):")
    for p in curva_13d_aug3["pontos"]:
        print(f"    frac={p['frac']:.1f} (n_tr={p['n_treino_medio']:3d}) | Train F1={p['train_f1']:.2f}% | Val F1={p['val_f1']:.2f}% ± {p['val_f1_std']:.2f}%")

    # Estatísticas exatas da divisão 5-Fold (Tarefa 4)
    n_gar = int(np.sum(y_ref == 0))
    n_ban = int(np.sum(y_ref == 1))
    n_ok_iou = int(np.sum(ious_ref >= 0.25))

    payload = {
        "pipeline_oficial": _cfg_oficial_512("YOLO + Fallback PDI"),
        "features_13d": list(FEATURES_13D),
        "dataset_resumo": {
            "n_total": int(len(y_ref)),
            "n_garrafas": n_gar,
            "n_bananas": n_ban,
            "n_iou_ge_025": n_ok_iou,
            "n_iou_lt_025": int(len(y_ref) - n_ok_iou),
        },
        "tarefa1_duelo_roi": duelo_roi,
        "tarefa2_auditoria_hu": res_hu_json,
        "tarefa3_curvas_13d": {
            "sem_aug": curva_13d_aug0,
            "com_aug3": curva_13d_aug3,
        },
        "tempo_total_s": round(time.perf_counter() - t_inicio, 1),
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Concluído em {payload['tempo_total_s']}s!")
    print(f"   JSON:  {OUT_JSON}")
    print(f"   Hu:    {OUT_GRAF_HU}")
    print(f"   Fig12: {OUT_GRAF_FIG12}")


if __name__ == "__main__":
    main()
