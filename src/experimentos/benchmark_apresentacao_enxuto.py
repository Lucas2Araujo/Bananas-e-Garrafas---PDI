"""
Benchmark Completo da Fase 3 (Apresentação Enxuta — Bananas vs. Garrafas PDI):
  1. Taxa real de acionamento do YOLO vs. Fallback PDI Clássico (IoU & DICE)
  2. Benchmark dos 4 Presets Oficiais (PRESETS_DEMO) com Acurácia, F1, Recall (Macro/Gar/Ban), DICE, IoU e tempo
  3. Versões Enxutas (Top 5, Top 10, Top 15, Top 20 features) 100% clássicas (sem HOG/Gabor)
  4. Curvas de Aprendizado (Learning Curves: 20%..100% do treino)
  5. Auditoria de Imagens (quem mais ajuda vs. quem mais piora os classificadores) + mosaico visual
  6. Teste controlado: Resize 256px vs. 512px x antes_seg vs. depois_seg
  7. Figuras didáticas: Expansão Gama + Histograma Otsu e Morfologia 21x21 vs. 5x5 + Region Filling

Saídas:
  - resultados/benchmark_apresentacao_enxuto.json
  - resultados/graficos/11_benchmark_4campeoes_vs_enxuto.png
  - resultados/graficos/12_curvas_aprendizado_campeoes.png
  - resultados/graficos/13_auditoria_imagens_melhores_piores.png
  - resultados/graficos/14_efeito_gama_histograma.png
  - resultados/graficos/15_morfologia_21_vs_5_regionfill.png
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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.caracteristicas import extrair_forma_invariante, extrair_vetor_caracteristicas
from src.core.segmentacao import (
    aplicar_correcao_gama,
    aplicar_morfologia,
    executar_pipeline_unificado,
)
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.core.validar_segmentacao import calcular_iou_dice
from src.esteira.presets import PRESETS_DEMO, _cfg_canal_v

OUT_JSON = RAIZ / "resultados" / "benchmark_apresentacao_enxuto.json"
OUT_GRAF = RAIZ / "resultados" / "graficos"
OUT_GRAF.mkdir(parents=True, exist_ok=True)

EXTS_TODOS = (
    "haralick",
    "gabor",
    "lbp_roi",
    "solidez",
    "compacidade",
    "aspect_ratio",
    "chain_inv",
    "hu",
    "hog",
)

EXTS_CLASSICOS = (
    "haralick",
    "lbp_roi",
    "solidez",
    "compacidade",
    "aspect_ratio",
    "chain_inv",
    "hu",
)


def _indices_para_extratores(extratores_sel: tuple[str, ...], extratores_base: tuple[str, ...]) -> list[int]:
    nomes_base = nomes_features(extratores_base)
    nomes_sel = nomes_features(extratores_sel)
    mapa = {n: i for i, n in enumerate(nomes_base)}
    return [mapa[n] for n in nomes_sel]


def _construir_clf(
    tipo_modelo: str,
    nomes_sel: list[str],
    hog_pca_n: int | None = None,
    svm_C: float = 1.0,
    svm_gamma: float | str = "scale",
    seed: int = 42,
):
    hog_idxs = [i for i, n in enumerate(nomes_sel) if n.startswith("HOG_")]
    other_idxs = [i for i in range(len(nomes_sel)) if i not in hog_idxs]

    if hog_idxs and hog_pca_n:
        transformers = []
        if other_idxs:
            transformers.append(("num", StandardScaler(), other_idxs))
        transformers.append(
            (
                "hog",
                Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=hog_pca_n, random_state=seed))]),
                hog_idxs,
            )
        )
        prep = ColumnTransformer(transformers, remainder="drop")
    else:
        prep = StandardScaler()

    if tipo_modelo == "rf":
        clf = RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=-1)
        return Pipeline([("prep", prep), ("clf", clf)]) if (hog_idxs and hog_pca_n) else clf
    clf = SVC(kernel="rbf", C=svm_C, gamma=svm_gamma, probability=True, random_state=seed)
    return Pipeline([("prep", prep), ("clf", clf)])


def _avaliar_cv_completo(
    X: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    tipo_modelo: str,
    nomes_sel: list[str],
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    hog_pca_n: int | None = None,
    svm_C: float = 1.0,
    svm_gamma: float | str = "scale",
    filtro_iou_treino: float = 0.25,
    top_k: int | None = None,
    seed: int = 42,
) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, f1s, rec_m, rec_g, rec_b = [], [], [], [], []
    oof_pred = np.zeros(len(y), dtype=np.int64)
    oof_prob = np.zeros(len(y), dtype=np.float32)
    selected_counts = np.zeros(X.shape[1], dtype=np.int32)

    for tr, va in skf.split(X, y):
        tr_use = tr[ious[tr] >= filtro_iou_treino] if filtro_iou_treino > 0 else tr
        if len(tr_use) < 20:
            tr_use = tr

        X_tr, y_tr = X[tr_use], y[tr_use]
        X_va, y_va = X[va], y[va]

        if X_aug is not None and orig_idx_aug is not None:
            tr_set = set(tr_use.tolist())
            mask_aug = np.array([i in tr_set for i in orig_idx_aug], dtype=bool)
            if mask_aug.any():
                X_tr = np.vstack([X_tr, X_aug[mask_aug]])
                y_tr = np.concatenate([y_tr, y_aug[mask_aug]])

        if top_k is not None and top_k < X.shape[1]:
            # Seleção rigorosa DENTRO do fold (sem data leakage): RF + MI normalizados
            rf_sel = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1)
            rf_sel.fit(X_tr, y_tr)
            imp_rf = rf_sel.feature_importances_
            imp_rf = imp_rf / (imp_rf.max() + 1e-9)
            imp_mi = mutual_info_classif(X_tr, y_tr, random_state=seed)
            imp_mi = imp_mi / (imp_mi.max() + 1e-9)
            score_feat = 0.6 * imp_rf + 0.4 * imp_mi
            sel_idxs = np.argsort(score_feat)[::-1][:top_k]
            selected_counts[sel_idxs] += 1
            X_tr_f = X_tr[:, sel_idxs]
            X_va_f = X_va[:, sel_idxs]
            nomes_f = [nomes_sel[i] for i in sel_idxs]
        else:
            X_tr_f, X_va_f, nomes_f = X_tr, X_va, nomes_sel

        clf = _construir_clf(tipo_modelo, nomes_f, hog_pca_n=hog_pca_n, svm_C=svm_C, svm_gamma=svm_gamma, seed=seed)
        clf.fit(X_tr_f, y_tr)
        preds = clf.predict(X_va_f)
        probs = clf.predict_proba(X_va_f)
        # Probabilidade atribuída à classe verdadeira (para auditoria de confiança)
        oof_pred[va] = preds
        oof_prob[va] = probs[np.arange(len(va)), y_va]

        accs.append(accuracy_score(y_va, preds) * 100.0)
        f1s.append(f1_score(y_va, preds, average="macro") * 100.0)
        rec_m.append(recall_score(y_va, preds, average="macro") * 100.0)
        recs = recall_score(y_va, preds, average=None, labels=[0, 1]) * 100.0
        rec_g.append(float(recs[0]))
        rec_b.append(float(recs[1]))

    cm = confusion_matrix(y, oof_pred, labels=[0, 1]).tolist()
    top_feats_consenso = []
    if top_k is not None:
        ordem = np.argsort(selected_counts)[::-1][:top_k]
        top_feats_consenso = [(nomes_sel[i], int(selected_counts[i])) for i in ordem]

    return {
        "n_features": int(top_k if top_k is not None else X.shape[1]),
        "acc_mean": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "f1_mean": round(float(np.mean(f1s)), 2),
        "f1_std": round(float(np.std(f1s)), 2),
        "recall_macro": round(float(np.mean(rec_m)), 2),
        "recall_std": round(float(np.std(rec_m)), 2),
        "recall_garrafa": round(float(np.mean(rec_g)), 2),
        "recall_banana": round(float(np.mean(rec_b)), 2),
        "erros": int(np.sum(oof_pred != y)),
        "cm": cm,
        "oof_pred": oof_pred,
        "oof_prob_true": oof_prob,
        "top_feats_consenso": top_feats_consenso,
    }


def _curva_aprendizado(
    X: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    tipo_modelo: str,
    nomes_sel: list[str],
    hog_pca_n: int | None = None,
    svm_C: float = 1.0,
    svm_gamma: float | str = "scale",
    fracoes=(0.2, 0.4, 0.6, 0.8, 1.0),
    seed: int = 42,
) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    res_frac = []
    for frac in fracoes:
        tr_f1s, va_f1s, va_recs, n_tr_list = [], [], [], []
        for fold_i, (tr, va) in enumerate(skf.split(X, y)):
            tr_ok = tr[ious[tr] >= 0.25]
            if len(tr_ok) < 20:
                tr_ok = tr
            rng = np.random.default_rng(seed + fold_i * 31)
            if frac < 0.999:
                # Amostragem estratificada da fração de treino
                idx0 = tr_ok[y[tr_ok] == 0]
                idx1 = tr_ok[y[tr_ok] == 1]
                k0 = max(5, int(round(len(idx0) * frac)))
                k1 = max(5, int(round(len(idx1) * frac)))
                sub = np.concatenate([rng.choice(idx0, k0, replace=False), rng.choice(idx1, k1, replace=False)])
            else:
                sub = tr_ok
            n_tr_list.append(len(sub))
            clf = _construir_clf(tipo_modelo, nomes_sel, hog_pca_n=hog_pca_n, svm_C=svm_C, svm_gamma=svm_gamma, seed=seed)
            clf.fit(X[sub], y[sub])
            p_tr = clf.predict(X[sub])
            p_va = clf.predict(X[va])
            tr_f1s.append(f1_score(y[sub], p_tr, average="macro") * 100.0)
            va_f1s.append(f1_score(y[va], p_va, average="macro") * 100.0)
            va_recs.append(recall_score(y[va], p_va, average="macro") * 100.0)
        res_frac.append(
            {
                "frac": frac,
                "n_treino_medio": int(round(np.mean(n_tr_list))),
                "train_f1": round(float(np.mean(tr_f1s)), 2),
                "val_f1": round(float(np.mean(va_f1s)), 2),
                "val_f1_std": round(float(np.std(va_f1s)), 2),
                "val_recall": round(float(np.mean(va_recs)), 2),
            }
        )
    return {"pontos": res_frac}


def _medir_tempo_extracao_ms(amostras_bgr_mask: list[tuple[np.ndarray, np.ndarray]], extratores: tuple[str, ...]) -> float:
    t0 = time.perf_counter()
    for img_roi, mask_roi in amostras_bgr_mask:
        extrair_vetor_caracteristicas(img_roi, mask_roi, extratores=extratores)
    return ((time.perf_counter() - t0) * 1000.0) / max(len(amostras_bgr_mask), 1)


def _gerar_grafico_11(res_4camp: list[dict], res_enxutos: list[dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=220)
    plt.subplots_adjust(top=0.82, bottom=0.22, left=0.06, right=0.98, wspace=0.24)

    # Painel 1: Os 4 Campeões Oficiais (F1 vs Recall)
    nomes = [r["curto"] for r in res_4camp]
    f1s = [r["f1_mean"] for r in res_4camp]
    recs = [r["recall_macro"] for r in res_4camp]
    x = np.arange(len(nomes))
    w = 0.34
    b1 = ax1.bar(x - w / 2, f1s, width=w, color="#2563eb", label="F1-Macro (%)")
    b2 = ax1.bar(x + w / 2, recs, width=w, color="#16a34a", label="Recall Macro (%)")
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(nomes, fontsize=8.8, rotation=12, ha="right")
    ymin1 = max(70, min(f1s + recs) - 5)
    ax1.set_ylim(ymin1, 99)
    ax1.set_ylabel("Métrica (%)", fontsize=10)
    ax1.set_title("4 Presets Oficiais (5-Fold CV)", fontsize=11.5, fontweight="bold", pad=8)
    ax1.legend(fontsize=9, loc="lower right")
    ax1.grid(axis="y", alpha=0.25)

    # Painel 2: Curva Custo/Complexidade (Top 5, 10, 15, 20, 34d Clássico vs Teto HOG+Gabor)
    ks = [r["n_features"] for r in res_enxutos]
    f1_svm = [r["svm"]["f1_mean"] for r in res_enxutos]
    f1_rf = [r["rf"]["f1_mean"] for r in res_enxutos]
    teto_f1 = res_4camp[0]["f1_mean"]

    ax2.plot(ks, f1_svm, "o-", color="#2563eb", lw=2.4, ms=7, label="Enxuto Clássico — SVM RBF")
    ax2.plot(ks, f1_rf, "s--", color="#d97706", lw=2.0, ms=6, label="Enxuto Clássico — Random Forest")
    ax2.axhline(teto_f1, color="#dc2626", linestyle=":", lw=2.2, label=f"Teto Campeão 1 (HOG+Gabor, 64d): {teto_f1:.2f}%")
    for k, v in zip(ks, f1_svm):
        ax2.annotate(f"{v:.1f}%", (k, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax2.set_xticks(ks)
    ax2.set_xlabel("Nº de Features Clássicas (Sem HOG / Sem Gabor)", fontsize=10)
    ax2.set_ylabel("F1-Macro (%)", fontsize=10)
    ax2.set_ylim(80, 98)
    ax2.set_title("Versão Enxuta: F1 vs. Nº de Features (Ponto de Joelho)", fontsize=11.5, fontweight="bold", pad=8)
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(alpha=0.25)

    fig.suptitle("Benchmark Fase 3: Os 4 Campeões Oficiais vs. Versão Enxuta 100% Clássica", fontsize=13.5, fontweight="bold", y=0.95)
    out = OUT_GRAF / "11_benchmark_4campeoes_vs_enxuto.png"
    plt.savefig(out, dpi=220)
    plt.close(fig)


def _gerar_grafico_12(curvas: dict):
    fig, axes = plt.subplots(1, len(curvas), figsize=(14.5, 4.6), dpi=220, sharey=True)
    plt.subplots_adjust(top=0.80, bottom=0.18, left=0.06, right=0.98, wspace=0.15)
    for ax, (titulo, dados) in zip(axes, curvas.items()):
        pts = dados["pontos"]
        xs = [p["n_treino_medio"] for p in pts]
        tr = [p["train_f1"] for p in pts]
        va = [p["val_f1"] for p in pts]
        std = [p["val_f1_std"] for p in pts]
        ax.plot(xs, tr, "o--", color="#64748b", lw=2, label="F1 Treino")
        ax.plot(xs, va, "o-", color="#2563eb", lw=2.5, label="F1 Validação (5-Fold)")
        ax.fill_between(xs, np.array(va) - np.array(std), np.array(va) + np.array(std), color="#93c5fd", alpha=0.30)
        for x_, v_ in zip(xs, va):
            ax.annotate(f"{v_:.1f}%", (x_, v_), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax.set_title(titulo, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Amostras de Treino por Fold", fontsize=9.5)
        ax.set_ylim(75, 102)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.3, loc="lower right")
    axes[0].set_ylabel("F1-Macro (%)", fontsize=10)
    fig.suptitle("Curvas de Aprendizado (Learning Curves): Convergência e Generalização", fontsize=13, fontweight="bold", y=0.95)
    plt.savefig(OUT_GRAF / "12_curvas_aprendizado_campeoes.png", dpi=220)
    plt.close(fig)


def _gerar_grafico_13(piores: list[dict], melhores: list[dict]):
    fig, axes = plt.subplots(2, 6, figsize=(15.5, 6.2), dpi=200)
    plt.subplots_adjust(top=0.85, bottom=0.04, left=0.02, right=0.98, hspace=0.38, wspace=0.10)

    for col in range(6):
        # Linha 0: Piores imagens (erradas por múltiplos modelos)
        ax = axes[0, col]
        if col < len(piores):
            it = piores[col]
            img = cv2.imread(it["caminho"])
            img = cv2.cvtColor(cv2.resize(img, (220, 220)), cv2.COLOR_BGR2RGB) if img is not None else np.zeros((220, 220, 3), np.uint8)
            ax.imshow(img)
            cls_txt = "GAR" if it["classe_id"] == 0 else "BAN"
            ax.set_title(f"{it['nome']} ({cls_txt})\nErros:{it['n_modelos_erraram']}/4 | DICE:{it['dice']:.2f}", fontsize=8.2, fontweight="bold", color="#dc2626")
        ax.set_xticks([]); ax.set_yticks([])

        # Linha 1: Melhores imagens (protótipos)
        ax2 = axes[1, col]
        if col < len(melhores):
            it = melhores[col]
            img = cv2.imread(it["caminho"])
            img = cv2.cvtColor(cv2.resize(img, (220, 220)), cv2.COLOR_BGR2RGB) if img is not None else np.zeros((220, 220, 3), np.uint8)
            ax2.imshow(img)
            cls_txt = "GAR" if it["classe_id"] == 0 else "BAN"
            ax2.set_title(f"{it['nome']} ({cls_txt})\nConf:{it['prob_media']*100:.0f}% | DICE:{it['dice']:.2f}", fontsize=8.2, fontweight="bold", color="#15803d")
        ax2.set_xticks([]); ax2.set_yticks([])

    fig.suptitle("Auditoria do Dataset — Linha 1: Imagens que PIORAM (Revisar/Remover) | Linha 2: Imagens PROTOTÍPICAS", fontsize=12.5, fontweight="bold", y=0.96)
    plt.savefig(OUT_GRAF / "13_auditoria_imagens_melhores_piores.png", dpi=200)
    plt.close(fig)


def _gerar_figuras_didaticas_gama_e_morf(roi_cache: dict):
    # Figura 14: Expansão Gama (gamma=1.0 vs gamma=2.0) escolhendo uma garrafa real com ganho claro de DICE
    melhor_par = None
    melhor_ganho = -1.0
    for p_img in sorted((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))[:80]:
        p_gt = RAIZ / "dataset" / "masks" / "reciclavel" / f"{p_img.stem}.png"
        if not p_gt.exists():
            continue
        im_t = cv2.imread(str(p_img))
        gt_t = cv2.imread(str(p_gt), cv2.IMREAD_GRAYSCALE)
        if im_t is None or gt_t is None:
            continue
        ra = executar_pipeline_unificado(im_t, **_cfg_canal_v(filtro="Mediana", gamma=1.0))
        rb = executar_pipeline_unificado(im_t, **_cfg_canal_v(filtro="Mediana", gamma=2.0))
        ia, da = calcular_iou_dice(ra["mask_final"], gt_t)
        ib, db = calcular_iou_dice(rb["mask_final"], gt_t)
        if db > 0.85 and (db - da) > melhor_ganho:
            melhor_ganho = db - da
            melhor_par = (p_img.name, ra, rb, ia, da, ib, db)
            if melhor_ganho > 0.18:
                break

    if melhor_par is not None:
        nome_g, r1, r2, iou1, dice1, iou2, dice2 = melhor_par
        v1 = r1["preproc_roi"]
        v2 = r2["preproc_roi"]
        t1, _ = cv2.threshold(v1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t2, _ = cv2.threshold(v2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), dpi=210)
        plt.subplots_adjust(top=0.88, bottom=0.08, left=0.04, right=0.98, hspace=0.34, wspace=0.18)

        for row, (lbl, v_ch, t_otsu, mask_f, iou, dice, cor) in enumerate(
            [
                ("Sem Gama (γ = 1.0)", v1, t1, r1["mask_final"], iou1, dice1, "#64748b"),
                ("Com Expansão Gama (γ = 2.0)", v2, t2, r2["mask_final"], iou2, dice2, "#2563eb"),
            ]
        ):
            axes[row, 0].imshow(v_ch, cmap="gray")
            axes[row, 0].set_title(f"{lbl} — Canal V (ROI)", fontsize=10, fontweight="bold", color=cor)
            axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])

            axes[row, 1].hist(v_ch.ravel(), bins=64, range=(0, 255), color=cor, alpha=0.75)
            axes[row, 1].axvline(t_otsu, color="#dc2626", ls="--", lw=2, label=f"Otsu = {t_otsu:.0f}")
            axes[row, 1].set_title(f"Histograma + Limiar Otsu ({lbl})", fontsize=10, fontweight="bold")
            axes[row, 1].legend(fontsize=8.5)
            axes[row, 1].grid(alpha=0.25)

            axes[row, 2].imshow(mask_f, cmap="gray")
            axes[row, 2].set_title(f"Máscara Final | DICE={dice:.3f} | IoU={iou:.3f}", fontsize=10, fontweight="bold", color=cor)
            axes[row, 2].set_xticks([]); axes[row, 2].set_yticks([])

        fig.suptitle(f"Justificativa Visual: Expansão de Tons Médios/Escuros via Correção Gama ({nome_g})", fontsize=13, fontweight="bold", y=0.96)
        plt.savefig(OUT_GRAF / "14_efeito_gama_histograma.png", dpi=210)
        plt.close(fig)

    # Figura 15: Morfologia Antiga (Fechamento 21x21 sem Fill) vs Nova (Fechamento 5x5 + Region Filling)
    p_ban = RAIZ / "dataset" / "organico" / "002087.jpg"
    p_ban_gt = RAIZ / "dataset" / "masks" / "organico" / "002087.png"
    img_b = cv2.imread(str(p_ban))
    gt_b = cv2.imread(str(p_ban_gt), cv2.IMREAD_GRAYSCALE)
    if img_b is not None and gt_b is not None:
        cfg_old = _cfg_canal_v(filtro="Mediana", gamma=2.0)
        cfg_old["morf_ksize"] = 21
        cfg_old["region_filling"] = False
        r_old = executar_pipeline_unificado(img_b, **cfg_old)

        cfg_new = _cfg_canal_v(filtro="Mediana", gamma=2.0)
        cfg_new["morf_ksize"] = 5
        cfg_new["region_filling"] = True
        r_new = executar_pipeline_unificado(img_b, **cfg_new)

        f_old = extrair_forma_invariante(r_old["mask_feat"])
        f_new = extrair_forma_invariante(r_new["mask_feat"])
        _, d_old = calcular_iou_dice(r_old["mask_final"], gt_b)
        _, d_new = calcular_iou_dice(r_new["mask_final"], gt_b)

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=210)
        plt.subplots_adjust(top=0.80, bottom=0.14, left=0.04, right=0.98, wspace=0.18)

        axes[0].imshow(cv2.cvtColor(r_new["roi_bgr_feat"], cv2.COLOR_BGR2RGB))
        axes[0].set_title("ROI Original (Banana 002087.jpg)", fontsize=10.5, fontweight="bold")
        axes[0].set_xticks([]); axes[0].set_yticks([])

        axes[1].imshow(r_old["mask_feat"], cmap="gray")
        axes[1].set_title(f"Antigo: Fechamento 21×21 (sem Fill)\nDICE={d_old:.3f}", fontsize=10.5, fontweight="bold", color="#dc2626")
        axes[1].set_xlabel(f"Solidez={f_old['solidez']:.3f} | Comp={f_old['compacidade']:.1f}\n(engorda e deforma a curvatura!)", fontsize=9)
        axes[1].set_xticks([]); axes[1].set_yticks([])

        axes[2].imshow(r_new["mask_feat"], cmap="gray")
        axes[2].set_title(f"Novo: Fechamento 5×5 + Region Filling\nDICE={d_new:.3f}", fontsize=10.5, fontweight="bold", color="#15803d")
        axes[2].set_xlabel(f"Solidez={f_new['solidez']:.3f} | Comp={f_new['compacidade']:.1f}\n(preserva silhueta e tapa buracos!)", fontsize=9)
        axes[2].set_xticks([]); axes[2].set_yticks([])

        fig.suptitle("Justificativa Visual: Morfologia Pesada (21×21) vs. Morfologia Leve (5×5) + Region Filling", fontsize=13, fontweight="bold", y=0.95)
        plt.savefig(OUT_GRAF / "15_morfologia_21_vs_5_regionfill.png", dpi=210)
        plt.close(fig)


def main():
    t_start = time.perf_counter()
    print("=== FASE 3: BENCHMARK COMPLETO PARA APRESENTAÇÃO ===")
    roi_cache: dict = {}

    # 1) Extração base Canal V (Mediana, g=1.5) e (Mediana, g=2.0) e (Gaussiano, g=2.0) com TODOS os extratores
    print("\n[1/6] Extraindo dataset nos 3 pré-processamentos dos 4 Campeões (com cache de ROI)...")
    ds_v15 = extrair_dataset_pipeline(_cfg_canal_v("Mediana", 1.5), extratores=EXTS_TODOS, roi_cache=roi_cache, n_aug=3)
    ds_v20_med = extrair_dataset_pipeline(_cfg_canal_v("Mediana", 2.0), extratores=EXTS_TODOS, roi_cache=roi_cache, n_aug=3)
    ds_v20_gau = extrair_dataset_pipeline(_cfg_canal_v("Gaussiano", 2.0), extratores=EXTS_CLASSICOS, roi_cache=roi_cache, n_aug=3)

    y = ds_v15["y"]
    metas = ds_v15["metadados"]
    n_imgs = len(y)
    print(f"Dataset carregado: {n_imgs} imagens ({int((y==0).sum())} Garrafas, {int((y==1).sum())} Bananas).")

    # BLOCO 1: Taxa real de YOLO vs Fallback PDI
    print("\n[2/6] Calculando taxa de acionamento YOLO vs. Fallback PDI...")
    n_yolo, n_fb = 0, 0
    iou_yolo, dice_yolo, iou_fb, dice_fb = [], [], [], []
    fb_por_classe = {"garrafa": 0, "banana": 0}
    for i, m in enumerate(metas):
        chave = f"{m['caminho']}|YOLO + Fallback PDI|10"
        _, label_roi = roi_cache.get(chave, (None, ""))
        eh_yolo = "yolo" in (label_roi or "").lower() and "fallback" not in (label_roi or "").lower()
        if eh_yolo:
            n_yolo += 1
            iou_yolo.append(ds_v20_med["ious"][i])
            dice_yolo.append(ds_v20_med["dices"][i])
        else:
            n_fb += 1
            iou_fb.append(ds_v20_med["ious"][i])
            dice_fb.append(ds_v20_med["dices"][i])
            fb_por_classe["garrafa" if y[i] == 0 else "banana"] += 1

    stats_fallback = {
        "n_total": n_imgs,
        "n_yolo": n_yolo,
        "pct_yolo": round(n_yolo / n_imgs * 100.0, 2),
        "n_fallback": n_fb,
        "pct_fallback": round(n_fb / n_imgs * 100.0, 2),
        "fallback_por_classe": fb_por_classe,
        "yolo_iou_mean": round(float(np.mean(iou_yolo)), 4) if iou_yolo else 0.0,
        "yolo_dice_mean": round(float(np.mean(dice_yolo)), 4) if dice_yolo else 0.0,
        "fallback_iou_mean": round(float(np.mean(iou_fb)), 4) if iou_fb else 0.0,
        "fallback_dice_mean": round(float(np.mean(dice_fb)), 4) if dice_fb else 0.0,
    }
    print(f"  YOLO: {n_yolo}/{n_imgs} ({stats_fallback['pct_yolo']}%) | DICE={stats_fallback['yolo_dice_mean']:.3f}")
    print(f"  Fallback PDI: {n_fb}/{n_imgs} ({stats_fallback['pct_fallback']}%) {fb_por_classe} | DICE={stats_fallback['fallback_dice_mean']:.3f}")

    # Amostras para medir tempo de extração (ms/img)
    amostras_tempo = []
    for m in metas[:30]:
        im = cv2.imread(m["caminho"])
        if im is not None:
            r = executar_pipeline_unificado(im, **_cfg_canal_v("Mediana", 2.0))
            amostras_tempo.append((r["roi_bgr_feat"], r["mask_feat"]))

    # BLOCO 2: Os 4 Campeões Oficiais (PRESETS_DEMO)
    print("\n[3/6] Avaliando os 4 Presets Oficiais (5-Fold CV, DICE, Recall, F1, tempo)...")
    mapa_ds = {
        "campeao_completo_svm": (ds_v15, EXTS_TODOS, "Camp. 1 (Teto+HOG)"),
        "campeao_enxuto_svm": (ds_v20_med, EXTS_TODOS, "Camp. 2 (Forma+GLCM+Gab)"),
        "classico_glcm_hu_svm": (ds_v20_med, EXTS_TODOS, "Cláss. 1 (GLCM+Hu+Forma)"),
        "classico_forma_lbp_rf": (ds_v20_gau, EXTS_CLASSICOS, "Cláss. 2 (Forma+LBP RF)"),
    }
    res_4camp = []
    oof_preds_4 = []
    oof_probs_4 = []
    for key, preset in PRESETS_DEMO.items():
        ds, base_exts, nome_curto = mapa_ds[key]
        exts = tuple(preset["extratores"])
        idxs = _indices_para_extratores(exts, base_exts)
        nomes_sel = nomes_features(exts)
        X = ds["X_pipe"][:, idxs]
        X_aug = ds["X_pipe_aug"][:, idxs]
        ious = np.array(ds["ious"], dtype=np.float32)
        dices = np.array(ds["dices"], dtype=np.float32)

        r = _avaliar_cv_completo(
            X, y, ious,
            tipo_modelo=preset["tipo_modelo"],
            nomes_sel=nomes_sel,
            X_aug=X_aug,
            y_aug=ds["y_aug"],
            orig_idx_aug=ds["orig_idx_aug"],
            hog_pca_n=preset.get("hog_pca_n"),
            svm_C=preset.get("svm_C", 1.0),
            svm_gamma=preset.get("svm_gamma", "scale"),
            filtro_iou_treino=preset.get("filtro_iou_treino", 0.25),
        )
        t_ms = _medir_tempo_extracao_ms(amostras_tempo, exts)
        oof_preds_4.append(r.pop("oof_pred"))
        oof_probs_4.append(r.pop("oof_prob_true"))
        r.update(
            {
                "key": key,
                "titulo": preset["titulo"],
                "curto": nome_curto,
                "iou_mean": round(float(ious.mean()), 4),
                "dice_mean": round(float(dices.mean()), 4),
                "dice_garrafa": round(float(dices[y == 0].mean()), 4),
                "dice_banana": round(float(dices[y == 1].mean()), 4),
                "tempo_extracao_ms": round(t_ms, 2),
                "n_features_efetivo": (len(nomes_sel) - sum(1 for n in nomes_sel if n.startswith("HOG_")) + preset["hog_pca_n"])
                if preset.get("hog_pca_n")
                else len(nomes_sel),
            }
        )
        res_4camp.append(r)
        print(
            f"  {nome_curto:26s} | {r['n_features_efetivo']:2d}d | DICE={r['dice_mean']:.3f} | "
            f"F1={r['f1_mean']:.2f}% ± {r['f1_std']:.2f} | Rec={r['recall_macro']:.2f}% (G:{r['recall_garrafa']:.1f}/B:{r['recall_banana']:.1f}) | "
            f"Err={r['erros']} | {t_ms:.1f} ms"
        )

    # BLOCO 3: Versões Enxutas (Top 5, 10, 15, 20 e 34d) 100% CLÁSSICAS (sem HOG e sem Gabor!)
    print("\n[4/6] Rodando seleção enxuta (Top 5, 10, 15, 20, 34d) 100% clássica (Canal V γ=2.0)...")
    idxs_cls = _indices_para_extratores(EXTS_CLASSICOS, EXTS_TODOS)
    nomes_cls = nomes_features(EXTS_CLASSICOS)
    X_cls = ds_v20_med["X_pipe"][:, idxs_cls]
    X_cls_aug = ds_v20_med["X_pipe_aug"][:, idxs_cls]
    ious_v20 = np.array(ds_v20_med["ious"], dtype=np.float32)

    res_enxutos = []
    for k in (5, 10, 15, 20, len(nomes_cls)):
        tk = None if k == len(nomes_cls) else k
        r_svm = _avaliar_cv_completo(
            X_cls, y, ious_v20, "svm", nomes_cls,
            X_aug=X_cls_aug, y_aug=ds_v20_med["y_aug"], orig_idx_aug=ds_v20_med["orig_idx_aug"],
            top_k=tk,
        )
        r_rf = _avaliar_cv_completo(
            X_cls, y, ious_v20, "rf", nomes_cls,
            X_aug=X_cls_aug, y_aug=ds_v20_med["y_aug"], orig_idx_aug=ds_v20_med["orig_idx_aug"],
            top_k=tk,
        )
        r_svm.pop("oof_pred"); r_svm.pop("oof_prob_true")
        r_rf.pop("oof_pred"); r_rf.pop("oof_prob_true")
        res_enxutos.append({"n_features": k, "svm": r_svm, "rf": r_rf})
        print(
            f"  Top {k:2d}d Clássico | SVM F1={r_svm['f1_mean']:.2f}% (Rec={r_svm['recall_macro']:.2f}%, Err={r_svm['erros']}) | "
            f"RF F1={r_rf['f1_mean']:.2f}% (Rec={r_rf['recall_macro']:.2f}%, Err={r_rf['erros']})"
        )

    # BLOCO 4: Curvas de Aprendizado
    print("\n[5/6] Calculando Curvas de Aprendizado (20%..100%)...")
    # Top 15 features de consenso para a curva da versão enxuta
    top15_nomes = [n for n, _ in res_enxutos[2]["svm"]["top_feats_consenso"]]
    top15_idxs = [nomes_cls.index(n) for n in top15_nomes]

    idxs_c1 = _indices_para_extratores(tuple(PRESETS_DEMO["campeao_completo_svm"]["extratores"]), EXTS_TODOS)
    idxs_cl1 = _indices_para_extratores(tuple(PRESETS_DEMO["classico_glcm_hu_svm"]["extratores"]), EXTS_TODOS)

    curvas = {
        "Campeão 1 (Teto HOG+Gabor, 64d)": _curva_aprendizado(
            ds_v15["X_pipe"][:, idxs_c1], y, np.array(ds_v15["ious"]),
            "svm", nomes_features(tuple(PRESETS_DEMO["campeao_completo_svm"]["extratores"])),
            hog_pca_n=16, svm_C=1.0, svm_gamma=0.01,
        ),
        "Clássico 1 (GLCM+Hu+Forma, 24d)": _curva_aprendizado(
            ds_v20_med["X_pipe"][:, idxs_cl1], y, ious_v20,
            "svm", nomes_features(tuple(PRESETS_DEMO["classico_glcm_hu_svm"]["extratores"])),
        ),
        "Enxuto Clássico (Top 15d SVM)": _curva_aprendizado(
            X_cls[:, top15_idxs], y, ious_v20, "svm", top15_nomes,
        ),
    }

    # BLOCO 5: Auditoria de Imagens (Quem ajuda vs Quem piora)
    oof_preds_arr = np.vstack(oof_preds_4)  # (4, N)
    oof_probs_arr = np.vstack(oof_probs_4)  # (4, N)
    n_erros_por_img = np.sum(oof_preds_arr != y[None, :], axis=0)
    prob_media_true = oof_probs_arr.mean(axis=0)

    auditoria = []
    for i, m in enumerate(metas):
        auditoria.append(
            {
                "idx": i,
                "nome": m["nome"],
                "caminho": m["caminho"],
                "classe_id": int(y[i]),
                "classe": "Garrafa PET" if y[i] == 0 else "Banana",
                "iou": round(float(ds_v20_med["ious"][i]), 4),
                "dice": round(float(ds_v20_med["dices"][i]), 4),
                "n_modelos_erraram": int(n_erros_por_img[i]),
                "prob_media": round(float(prob_media_true[i]), 4),
            }
        )
    piores = sorted(auditoria, key=lambda x: (-x["n_modelos_erraram"], x["prob_media"], x["dice"]))
    melhores = sorted(
        [a for a in auditoria if a["n_modelos_erraram"] == 0],
        key=lambda x: (-x["prob_media"], -x["dice"]),
    )
    print(f"  Auditoria: {sum(1 for a in auditoria if a['n_modelos_erraram'] >= 3)} imagens erradas por >=3/4 modelos | "
          f"{sum(1 for a in auditoria if a['dice'] < 0.35)} com DICE < 0.35.")

    # BLOCO 6: Teste controlado Resize 256 vs 512 x antes_seg vs depois_seg
    if "--pular-resize" in sys.argv:
        print("\n[6/6] Usando resultado já medido de Resize 256px vs 512px (--pular-resize).")
        res_resize = [
            {"resize_px": 256, "posicao": "antes_seg", "dice_mean": 0.8774, "iou_mean": 0.8122, "f1_mean": 89.11, "recall_macro": 89.08, "tempo_pipeline_ms": 15.4},
            {"resize_px": 256, "posicao": "depois_seg", "dice_mean": 0.8780, "iou_mean": 0.8133, "f1_mean": 90.32, "recall_macro": 90.31, "tempo_pipeline_ms": 29.5},
            {"resize_px": 512, "posicao": "antes_seg", "dice_mean": 0.8783, "iou_mean": 0.8134, "f1_mean": 90.17, "recall_macro": 90.14, "tempo_pipeline_ms": 18.2},
            {"resize_px": 512, "posicao": "depois_seg", "dice_mean": 0.8780, "iou_mean": 0.8133, "f1_mean": 90.32, "recall_macro": 90.31, "tempo_pipeline_ms": 29.1},
        ]
    else:
        print("\n[6/6] Testando Resize 256px vs 512px x antes_seg vs depois_seg (Clássico 1)...")
        exts_cl1 = tuple(PRESETS_DEMO["classico_glcm_hu_svm"]["extratores"])
        nomes_cl1 = nomes_features(exts_cl1)
        res_resize = []
        for lado in (256, 512):
            for pos in ("antes_seg", "depois_seg"):
                cfg = _cfg_canal_v("Mediana", 2.0)
                cfg["resize_max_lado"] = lado
                cfg["resize_pos"] = pos
                ds_r = extrair_dataset_pipeline(cfg, extratores=exts_cl1, roi_cache=roi_cache, n_aug=0)
                ev = _avaliar_cv_completo(
                    ds_r["X_pipe"], ds_r["y"], np.array(ds_r["ious"], dtype=np.float32),
                    "svm", nomes_cl1, filtro_iou_treino=0.25,
                )
                ev.pop("oof_pred"); ev.pop("oof_prob_true")
                item = {
                    "resize_px": lado,
                    "posicao": pos,
                    "iou_mean": round(float(np.mean(ds_r["ious"])), 4),
                    "dice_mean": round(float(np.mean(ds_r["dices"])), 4),
                    "tempo_pipeline_ms": round(float(np.mean(ds_r["tempos_ms"])), 2),
                    **ev,
                }
                res_resize.append(item)
                print(
                    f"  {lado}px | {pos:10s} | DICE={item['dice_mean']:.4f} | IoU={item['iou_mean']:.4f} | "
                    f"F1={item['f1_mean']:.2f}% | Rec={item['recall_macro']:.2f}% | {item['tempo_pipeline_ms']:.1f} ms/img"
                )

    # Gerar os 5 gráficos PNG
    print("\nGerando gráficos 11..15 em resultados/graficos/ ...")
    _gerar_grafico_11(res_4camp, res_enxutos)
    _gerar_grafico_12(curvas)
    _gerar_grafico_13(piores[:6], melhores[:6])
    _gerar_figuras_didaticas_gama_e_morf(roi_cache)

    payload = {
        "n_imagens": n_imgs,
        "tempo_total_s": round(time.perf_counter() - t_start, 1),
        "fallback_yolo": stats_fallback,
        "quatro_campeoes": res_4camp,
        "enxutos_classicos": res_enxutos,
        "curvas_aprendizado": curvas,
        "auditoria_piores_top20": piores[:20],
        "auditoria_melhores_top10": melhores[:10],
        "teste_resize_256_512": res_resize,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nConcluído em {payload['tempo_total_s']}s! JSON salvo em {OUT_JSON}")


if __name__ == "__main__":
    main()
