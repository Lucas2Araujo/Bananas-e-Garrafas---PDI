"""
Gera os 4 gráficos PNG em alta resolução (300 DPI) para a apresentação e defesa final em resultados/graficos/:
  1. 01_evolucao_pipelines_A_B_C.png  — Evolução A1 -> A2 -> B -> C (IoU, Acurácia, F1, Recall)
  2. 02_ablacao_extratores.png        — Ablação dos 4 extratores (Forma_Inv, Hu, LBP, GLCM) em RF vs SVM
  3. 03_heatmap_matriz_confusao.png   — Heatmaps da Matriz de Confusão (Controle A1 vs Campeão)
  4. 04_heatmap_correlacao_features.png — Heatmap de Correlação (32 features nos 4 blocos)
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
RES_DIR = RAIZ / "resultados"
GRAF_DIR = RES_DIR / "graficos"


def _ler_csv(caminho: Path) -> list[dict]:
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def grafico_01_evolucao_pipelines():
    caminho = RES_DIR / "benchmark_resumo.csv"
    if not caminho.exists():
        print("⚠️ benchmark_resumo.csv não encontrado; pulando gráfico 01.")
        return
    rows = _ler_csv(caminho)
    ordem = [
        ("A1_controle_S_morf21", "A1 Controle\n(Canal S + 21×21)"),
        ("A2_controle_GRAY_morf7", "A2 Controle\n(GRAY + 7×7)"),
        ("B_antes_256_morf5", "B Escala+Morf\n(256px + Fill)"),
        ("C_antes_256_morf5", "C Invariante\n(Forma+LBP ROI)"),
    ]
    sel = {}
    for r in rows:
        if r["regime"] == "pipeline_para_pipeline" and r["modelo"] == "RF":
            sel[r["pipeline"]] = r

    labels, ious, accs, acc_sd, f1s, f1_sd, recs, rec_sd = [], [], [], [], [], [], [], []
    for key, lbl in ordem:
        if key not in sel:
            continue
        r = sel[key]
        labels.append(lbl)
        ious.append(float(r["iou_medio"]) * 100.0)
        accs.append(float(r["acc_mean"]))
        acc_sd.append(float(r["acc_std"]))
        f1s.append(float(r["f1_mean"]))
        f1_sd.append(float(r["f1_std"]))
        recs.append(float(r.get("rec_mean", r["f1_mean"])))
        rec_sd.append(float(r.get("rec_std", r["f1_std"])))

    x = np.arange(len(labels))
    w = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=300)
    b1 = ax.bar(x - 1.5 * w, ious, w, label="IoU Médio (%)", color="#0284c7", edgecolor="white")
    b2 = ax.bar(x - 0.5 * w, accs, w, yerr=acc_sd, capsize=3, label="Acurácia (%)", color="#16a34a", edgecolor="white")
    b3 = ax.bar(x + 0.5 * w, f1s, w, yerr=f1_sd, capsize=3, label="F1-Macro (%)", color="#7c3aed", edgecolor="white")
    b4 = ax.bar(x + 1.5 * w, recs, w, yerr=rec_sd, capsize=3, label="Recall Macro (%)", color="#ea580c", edgecolor="white")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + 1.2),
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e293b")

    ax.set_ylabel("Pontuação (%) — Média ± DP (5-Fold CV)", fontweight="bold")
    ax.set_title("Evolução dos Pipelines PDI: Controle (A1/A2) → Morfologia+Escala (B) → Invariante (C)", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    out = GRAF_DIR / "01_evolucao_pipelines_A_B_C.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"✅ Gerado: {out}")


def grafico_02_ablacao_extratores():
    caminho = RES_DIR / "ablacao_extratores.csv"
    if not caminho.exists():
        print("⚠️ ablacao_extratores.csv não encontrado; pulando gráfico 02.")
        return
    rows = [r for r in _ler_csv(caminho) if r["pipeline"] == "YOLO_Fix_g2.0"]
    combos_ordem = []
    rf_map, svm_map = {}, {}
    for r in rows:
        c = r["combinacao"]
        if c not in combos_ordem:
            combos_ordem.append(c)
        if r["modelo"] == "RF":
            rf_map[c] = (float(r["f1_mean"]), float(r["f1_std"]))
        else:
            svm_map[c] = (float(r["f1_mean"]), float(r["f1_std"]))

    labels = [c.split("_", 1)[1].replace("_", " ") for c in combos_ordem]
    rf_m = [rf_map[c][0] for c in combos_ordem]
    rf_s = [rf_map[c][1] for c in combos_ordem]
    svm_m = [svm_map[c][0] for c in combos_ordem]
    svm_s = [svm_map[c][1] for c in combos_ordem]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    ax.barh(y - h / 2, rf_m, h, xerr=rf_s, capsize=3, label="Random Forest (F1-Macro ± DP)", color="#2563eb", edgecolor="white")
    ax.barh(y + h / 2, svm_m, h, xerr=svm_s, capsize=3, label="SVM RBF + Scaler (F1-Macro ± DP)", color="#9333ea", edgecolor="white")

    for i, (rv, sv) in enumerate(zip(rf_m, svm_m)):
        ax.text(rv + 0.8, i - h / 2, f"{rv:.1f}%", va="center", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax.text(sv + 0.8, i + h / 2, f"{sv:.1f}%", va="center", fontsize=8, fontweight="bold", color="#581c87")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("F1-Macro (%) — Stratified 5-Fold CV (YOLO+Fallback, GRAY, γ=2.0, 256px)", fontweight="bold")
    ax.set_title("Estudo de Ablação dos 4 Extratores: Forma Invariante, Hu, LBP e Haralick GLCM", fontweight="bold", pad=12)
    ax.set_xlim(40, 104)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    out = GRAF_DIR / "02_ablacao_extratores.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"✅ Gerado: {out}")


def grafico_03_heatmap_cm():
    bench_csv = RES_DIR / "benchmark_resumo.csv"
    camp_json = RES_DIR / "campeao_yolo.json"
    if not bench_csv.exists() or not camp_json.exists():
        print("⚠️ Arquivos de CM ausentes; pulando gráfico 03.")
        return
    rows = _ler_csv(bench_csv)
    a1 = next((r for r in rows if r["pipeline"] == "A1_controle_S_morf21" and r["regime"] == "pipeline_para_pipeline" and r["modelo"] == "RF"), None)
    with open(camp_json, encoding="utf-8") as f:
        camp = json.load(f)
    if a1 is None:
        return

    cm_a1 = np.array([[int(a1["cm_garrafa_ok"]), int(a1["cm_garrafa_err"])],
                      [int(a1["cm_banana_err"]), int(a1["cm_banana_ok"])]])
    cm_cp = np.array([[int(camp["cm_gg"]), int(camp["cm_gb"])],
                      [int(camp["cm_bg"]), int(camp["cm_bb"])]])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), dpi=300)
    paineis = [
        (axes[0], cm_a1, f"Controle A1 (Canal S + 21×21 | RF)\nF1={float(a1['f1_mean']):.2f}% | Rec={float(a1.get('rec_mean', a1['f1_mean'])):.2f}%", "Oranges"),
        (axes[1], cm_cp, f"Campeão ({camp['pipeline']} | {camp['combinacao'].split('_',1)[1]} | {camp['modelo']})\nF1={camp['f1_mean']:.2f}% | Rec={camp['rec_mean']:.2f}%", "Blues"),
    ]
    cls_labels = ["Garrafa (0)", "Banana (1)"]
    for ax, cm, titulo, cmap in paineis:
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        im = ax.imshow(pct, interpolation="nearest", cmap=cmap, vmin=0, vmax=100)
        ax.set_title(titulo, fontsize=9.5, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(cls_labels, fontweight="bold")
        ax.set_yticklabels(cls_labels, fontweight="bold")
        ax.set_xlabel("Classe Predita", fontweight="bold")
        ax.set_ylabel("Classe Real", fontweight="bold")
        for i in range(2):
            for j in range(2):
                cor_txt = "white" if pct[i, j] > 55 else "#0f172a"
                ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                        fontsize=12, fontweight="bold", color=cor_txt)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% da Classe Real (Recall)")

    fig.suptitle("Heatmap da Matriz de Confusão: Controle Inicial vs. Pipeline Campeão (5-Fold CV)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = GRAF_DIR / "03_heatmap_matriz_confusao.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gerado: {out}")


def grafico_04_heatmap_correlacao():
    feat_csv = RES_DIR / "features_32_YOLO_Fix_g2.0.csv"
    if not feat_csv.exists():
        print("⚠️ features_32_YOLO_Fix_g2.0.csv não encontrado; pulando gráfico 04.")
        return
    with open(feat_csv, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        nomes = header[5:]
        data = np.array([[float(x) for x in row[5:]] for row in reader], dtype=np.float64)

    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    fig, ax = plt.subplots(figsize=(11.2, 9.6), dpi=300)
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(nomes)))
    ax.set_yticks(range(len(nomes)))
    ax.set_xticklabels(nomes, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticklabels(nomes, fontsize=7.5)

    # Divisórias visuais entre os 4 blocos (Forma_Inv: 0..10 | LBP: 11..20 | Hu: 21..27 | Haralick: 28..31)
    for corte in (10.5, 20.5, 27.5):
        ax.axhline(corte, color="#0f172a", linewidth=1.6)
        ax.axvline(corte, color="#0f172a", linewidth=1.6)

    ax.set_title("Heatmap de Correlação de Pearson — 32 Features (Forma_Inv | LBP | Hu | Haralick)", fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Correlação (r)")
    fig.tight_layout()
    out = GRAF_DIR / "04_heatmap_correlacao_features.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"✅ Gerado: {out}")


def main():
    GRAF_DIR.mkdir(parents=True, exist_ok=True)
    grafico_01_evolucao_pipelines()
    grafico_02_ablacao_extratores()
    grafico_03_heatmap_cm()
    grafico_04_heatmap_correlacao()


if __name__ == "__main__":
    main()
