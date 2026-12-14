"""
Gera os 4 gráficos PNG em alta resolução (300 DPI) para a apresentação e defesa final em resultados/graficos/:
  1. 01_evolucao_pipelines_A_B_C.png  — Evolução A1 -> A2 -> B -> C (IoU, Acurácia, F1, Recall)
  2. 02_ablacao_extratores.png        — Ablação dos 4 extratores (Forma_Inv, Hu, LBP, GLCM) em RF vs SVM
  3. 03_heatmap_matriz_confusao.png   — Heatmaps da Matriz de Confusão (Controle A1 vs Campeão)
  4. 04_heatmap_correlacao_features.png — Heatmap de Correlação (32 features nos 4 blocos)
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RAIZ = Path(__file__).resolve().parents[2]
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
    fig, ax = plt.subplots(figsize=(11.0, 7.2), dpi=300)
    ax.barh(y - h / 2, rf_m, h, xerr=rf_s, capsize=3, label="Random Forest (F1-Macro ± DP)", color="#2563eb", edgecolor="white")
    ax.barh(y + h / 2, svm_m, h, xerr=svm_s, capsize=3, label="SVM RBF + Scaler (F1-Macro ± DP)", color="#9333ea", edgecolor="white")

    for i, (rv, rs, sv, ss) in enumerate(zip(rf_m, rf_s, svm_m, svm_s)):
        ax.text(rv + rs + 0.9, i - h / 2, f"{rv:.1f}%", va="center", ha="left", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax.text(sv + ss + 0.9, i + h / 2, f"{sv:.1f}%", va="center", ha="left", fontsize=8, fontweight="bold", color="#581c87")

    max_x = max(max(v + s for v, s in zip(rf_m, rf_s)), max(v + s for v, s in zip(svm_m, svm_s)))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("F1-Macro (%) — Stratified 5-Fold CV (YOLO+Fallback, GRAY, γ=2.0, 256px)", fontweight="bold")
    ax.set_title("Estudo de Ablação dos 4 Extratores: Forma Invariante, Hu, LBP e Haralick GLCM", fontweight="bold", pad=32)
    ax.set_xlim(40, max(108, max_x + 7.0))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=9,
    )
    fig.tight_layout()
    out = GRAF_DIR / "02_ablacao_extratores.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gerado: {out}")


def grafico_02b_novos_extratores():
    caminho = RES_DIR / "novos_extratores.csv"
    if not caminho.exists():
        print("⚠️ novos_extratores.csv não encontrado; pulando gráfico 02b.")
        return
    rows = _ler_csv(caminho)
    combos_ordem = []
    label_map, rf_map, svm_map = {}, {}, {}
    for r in rows:
        c = r["combinacao"]
        if c not in combos_ordem:
            combos_ordem.append(c)
            label_map[c] = r["label"]
        if r["modelo"] == "RF":
            rf_map[c] = (float(r["f1_mean"]), float(r["f1_std"]))
        else:
            svm_map[c] = (float(r["f1_mean"]), float(r["f1_std"]))

    labels = [label_map[c] for c in combos_ordem]
    rf_m = [rf_map[c][0] for c in combos_ordem]
    rf_s = [rf_map[c][1] for c in combos_ordem]
    svm_m = [svm_map[c][0] for c in combos_ordem]
    svm_s = [svm_map[c][1] for c in combos_ordem]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=300)
    ax.barh(y - h / 2, rf_m, h, xerr=rf_s, capsize=3, label="Random Forest (F1-Macro ± DP)", color="#2563eb", edgecolor="white")
    ax.barh(y + h / 2, svm_m, h, xerr=svm_s, capsize=3, label="SVM RBF + Scaler (F1-Macro ± DP)", color="#9333ea", edgecolor="white")

    for i, (rv, rs, sv, ss) in enumerate(zip(rf_m, rf_s, svm_m, svm_s)):
        ax.text(rv + rs + 0.9, i - h / 2, f"{rv:.1f}%", va="center", ha="left", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax.text(sv + ss + 0.9, i + h / 2, f"{sv:.1f}%", va="center", ha="left", fontsize=8, fontweight="bold", color="#581c87")

    # Linha vertical tracejada marcando o F1-Macro da referência FormaInv+Haralick
    ref_idx = next((i for i, c in enumerate(combos_ordem) if c == "R1_Campeao_FormaInv_Haralick"), 0)
    ref_svm = svm_m[ref_idx] if svm_m else 95.0
    ax.axvline(ref_svm, color="#9333ea", linestyle=":", linewidth=1.3, alpha=0.65)

    max_x = max(max(v + s for v, s in zip(rf_m, rf_s)), max(v + s for v, s in zip(svm_m, svm_s)))
    min_x = min(min(rf_m), min(svm_m))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("F1-Macro (%) — Stratified 5-Fold CV (YOLO+Fallback, Canal V HSV, γ=1.5, 256px)", fontweight="bold")
    ax.set_title("Comparativo Geral de Extratores (Clássicos + Novos) no Padrão Canal V (HSV)", fontweight="bold", pad=32)
    ax.set_xlim(max(0, min(40, min_x - 8)), max(108, max_x + 7.5))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.065),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=9,
    )
    fig.tight_layout()
    out = GRAF_DIR / "02b_novos_extratores.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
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


def _carregar_features_completas():
    """Carrega arquivos, rótulos (0=Garrafa PET, 1=Banana), nomes e matriz X de features_32_YOLO_Fix_g2.0.csv."""
    feat_csv = RES_DIR / "features_32_YOLO_Fix_g2.0.csv"
    if not feat_csv.exists():
        return None
    arquivos, y, data = [], [], []
    with open(feat_csv, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        nomes = header[5:]
        for row in reader:
            arquivos.append(row[0])
            y.append(int(row[2]))
            data.append([float(x) for x in row[5:]])
    return arquivos, np.array(y, dtype=np.int32), nomes, np.array(data, dtype=np.float64)


def _selecionar_melhor_feature_forma(X: np.ndarray, y: np.ndarray, nomes: list[str]) -> tuple[int, str, float]:
    """Seleciona a feature de Forma mais discriminativa (maior |AUC - 0.5|) entre descritores interpretáveis."""
    candidatas = [
        "Solidez", "Compacidade", "AspectRatio_MinRect",
        "Hu_1", "Hu_2", "Hu_3", "Hu_4", "Hu_5", "Hu_6", "Hu_7",
    ]
    melhor_idx, melhor_nome, melhor_auc = 0, nomes[0], 0.5
    for nm in candidatas:
        if nm not in nomes:
            continue
        idx = nomes.index(nm)
        col = X[:, idx]
        if np.std(col) < 1e-12:
            continue
        auc = float(roc_auc_score(y, col))
        auc_sym = max(auc, 1.0 - auc)
        if auc_sym > melhor_auc:
            melhor_auc = auc_sym
            melhor_idx = idx
            melhor_nome = nm
    return melhor_idx, melhor_nome, melhor_auc


def grafico_05_fronteira_2features(feature_forma: str | None = None):
    """
    Gráfico 05 (Didático — 2 Features Reais):
      Eixo X: feature de Forma mais discriminativa (ex: Solidez ou Hu_3)
      Eixo Y: GLCM Contraste (Har_Contraste)
      Compara lado a lado SVM (RBF + StandardScaler) vs. Random Forest.
    """
    carregado = _carregar_features_completas()
    if carregado is None:
        print("⚠️ features_32_YOLO_Fix_g2.0.csv não encontrado; pulando gráfico 05.")
        return None
    _, y, nomes, X = carregado

    if feature_forma and feature_forma in nomes:
        idx_x = nomes.index(feature_forma)
        nome_x = feature_forma
        auc_x = max(float(roc_auc_score(y, X[:, idx_x])), 1.0 - float(roc_auc_score(y, X[:, idx_x])))
    else:
        idx_x, nome_x, auc_x = _selecionar_melhor_feature_forma(X, y, nomes)

    idx_y = nomes.index("Har_Contraste")
    X2 = X[:, [idx_x, idx_y]]

    svm_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)),
    ])
    rf_clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    svm_clf.fit(X2, y)
    rf_clf.fit(X2, y)

    pad_x = (X2[:, 0].max() - X2[:, 0].min()) * 0.08
    pad_y = (X2[:, 1].max() - X2[:, 1].min()) * 0.08
    xx, yy = np.meshgrid(
        np.linspace(X2[:, 0].min() - pad_x, X2[:, 0].max() + pad_x, 300),
        np.linspace(X2[:, 1].min() - pad_y, X2[:, 1].max() + pad_y, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    cmap_bg = ListedColormap(["#dbeafe", "#fef3c7"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300, sharey=True)

    paineis = [
        (axes[0], svm_clf, "SVM (RBF + StandardScaler)\nFronteira curva e suave"),
        (axes[1], rf_clf, "Random Forest (200 árvores)\nCortes ortogonais em degraus"),
    ]
    for ax, clf, titulo in paineis:
        Z = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.55, cmap=cmap_bg)
        ax.contour(xx, yy, Z, levels=[0.5], colors="#0f172a", linewidths=1.4, linestyles="--")

        m_gar = y == 0
        m_ban = y == 1
        ax.scatter(X2[m_gar, 0], X2[m_gar, 1], c="#2563eb", edgecolors="white", s=34, linewidth=0.6, label="Garrafa PET (0)", zorder=3)
        ax.scatter(X2[m_ban, 0], X2[m_ban, 1], c="#d97706", edgecolors="white", s=34, linewidth=0.6, label="Banana (1)", zorder=3)

        acc_2d = float((clf.predict(X2) == y).mean() * 100.0)
        ax.set_title(f"{titulo}\n(Acurácia no plano 2D: {acc_2d:.1f}%)", fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel(f"Forma: {nome_x} (AUC={auc_x:.3f})", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)

    axes[0].set_ylabel("Textura: GLCM Contraste (4 direções)", fontweight="bold")
    fig.suptitle(
        f"Fronteira de Decisão Didática (2 Features Reais: {nome_x} × GLCM Contraste)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = GRAF_DIR / "grafico_05_fronteira_2features.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gerado: {out} (Forma={nome_x}, AUC={auc_x:.3f})")
    return {"out": str(out), "feature_x": nome_x, "auc_x": auc_x, "feature_y": "Har_Contraste"}


def grafico_06_fronteira_pca2d(destacar_arquivos: list[str] | None = None):
    """
    Gráfico 06 (Técnico — PCA 2D do Vetor Completo):
      StandardScaler + PCA(n_components=2) sobre as 32 features (Forma + Textura).
      Compara fronteiras SVM (destacando vetores de suporte) vs. Random Forest.
      Destaca opcionalmente 2 imagens específicas (ou auto-seleciona 1 caso fácil e 1 difícil).
    """
    carregado = _carregar_features_completas()
    if carregado is None:
        print("⚠️ features_32_YOLO_Fix_g2.0.csv não encontrado; pulando gráfico 06.")
        return None
    arquivos, y, nomes, X = carregado

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_std)
    var1, var2 = pca.explained_variance_ratio_ * 100.0

    svm_clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
    rf_clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    svm_clf.fit(X_pca, y)
    rf_clf.fit(X_pca, y)

    # Seleção de 2 imagens para destaque (caso fácil e caso difícil)
    destaques: list[tuple[int, str]] = []
    if destacar_arquivos:
        for arq in destacar_arquivos[:2]:
            if arq in arquivos:
                destaques.append((arquivos.index(arq), arq))
    else:
        margens = np.abs(svm_clf.decision_function(X_pca))
        idx_facil = int(np.argmax(margens))
        idx_dificil = int(np.argmin(margens))
        destaques = [
            (idx_facil, f"Fácil: {arquivos[idx_facil]}"),
            (idx_dificil, f"Difícil: {arquivos[idx_dificil]}"),
        ]

    pad_x = (X_pca[:, 0].max() - X_pca[:, 0].min()) * 0.08
    pad_y = (X_pca[:, 1].max() - X_pca[:, 1].min()) * 0.08
    xx, yy = np.meshgrid(
        np.linspace(X_pca[:, 0].min() - pad_x, X_pca[:, 0].max() + pad_x, 300),
        np.linspace(X_pca[:, 1].min() - pad_y, X_pca[:, 1].max() + pad_y, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    cmap_bg = ListedColormap(["#dbeafe", "#fef3c7"])
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), dpi=300, sharey=True)

    paineis = [
        (axes[0], svm_clf, True, f"SVM RBF no espaço PCA 2D\n({len(svm_clf.support_)} vetores de suporte destacados)"),
        (axes[1], rf_clf, False, "Random Forest (200 árvores) no espaço PCA 2D\nParticionamento por eixos PC1/PC2"),
    ]
    for ax, clf, is_svm, titulo in paineis:
        Z = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.52, cmap=cmap_bg)
        ax.contour(xx, yy, Z, levels=[0.5], colors="#0f172a", linewidths=1.4, linestyles="--")

        m_gar = y == 0
        m_ban = y == 1
        ax.scatter(X_pca[m_gar, 0], X_pca[m_gar, 1], c="#2563eb", edgecolors="white", s=32, linewidth=0.5, label="Garrafa PET (0)", zorder=3)
        ax.scatter(X_pca[m_ban, 0], X_pca[m_ban, 1], c="#d97706", edgecolors="white", s=32, linewidth=0.5, label="Banana (1)", zorder=3)

        if is_svm:
            sv = clf.support_vectors_
            ax.scatter(sv[:, 0], sv[:, 1], s=110, facecolors="none", edgecolors="#dc2626", linewidths=1.3, label="Vetores de Suporte", zorder=4)

        marcadores = [("*", "#16a34a"), ("D", "#9333ea")]
        for k, (idx_pt, rotulo) in enumerate(destaques):
            mk, cor = marcadores[k % len(marcadores)]
            px, py = X_pca[idx_pt, 0], X_pca[idx_pt, 1]
            ax.scatter([px], [py], marker=mk, s=160, c=cor, edgecolors="#0f172a", linewidths=1.1, zorder=6)
            ax.annotate(
                rotulo,
                xy=(px, py),
                xytext=(10, 10 if k == 0 else -18),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cor, lw=1.0, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=cor, lw=1.0),
                zorder=7,
            )

        acc_pca = float((clf.predict(X_pca) == y).mean() * 100.0)
        ax.set_title(f"{titulo}\n(Acurácia em PCA 2D: {acc_pca:.1f}%)", fontsize=9.8, fontweight="bold", pad=8)
        ax.set_xlabel(f"PC1 ({var1:.1f}% da variância explicada)", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.0)

    axes[0].set_ylabel(f"PC2 ({var2:.1f}% da variância explicada)", fontweight="bold")
    fig.suptitle(
        f"Fronteira de Decisão Técnica — PCA 2D sobre Vetor Completo ({len(nomes)} Features | Variância Acumulada: {var1 + var2:.1f}%)",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = GRAF_DIR / "grafico_06_fronteira_pca2d.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Gerado: {out} (PC1={var1:.1f}%, PC2={var2:.1f}%, destaques={[d[1] for d in destaques]})")
    return {"out": str(out), "var_pc1": var1, "var_pc2": var2, "destaques": [d[1] for d in destaques]}


def main():
    parser = argparse.ArgumentParser(description="Gera os gráficos de alta resolução para a defesa.")
    parser.add_argument("--destacar", nargs="*", default=None, help="Nomes de até 2 arquivos para destacar no gráfico PCA 2D.")
    parser.add_argument("--feature-forma", default=None, help="Nome da feature de Forma para o eixo X do gráfico 05.")
    args = parser.parse_args()

    GRAF_DIR.mkdir(parents=True, exist_ok=True)
    grafico_01_evolucao_pipelines()
    grafico_02_ablacao_extratores()
    grafico_02b_novos_extratores()
    grafico_03_heatmap_cm()
    grafico_04_heatmap_correlacao()
    grafico_05_fronteira_2features(feature_forma=args.feature_forma)
    grafico_06_fronteira_pca2d(destacar_arquivos=args.destacar)


if __name__ == "__main__":
    main()
