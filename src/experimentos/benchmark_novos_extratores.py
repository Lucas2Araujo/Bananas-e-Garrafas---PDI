"""
Benchmark comparativo dos novos extratores experimentais (Excentricidade, Fourier, HOG, Gabor)
isolados e combinados com os campeões atuais (Stratified 5-Fold CV, SVM RBF + Random Forest).

Salva:
  - resultados/novos_extratores.csv
  - resultados/novos_extratores.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.core.validacao_metricas import extrair_dataset_pipeline
RES_DIR = RAIZ / "resultados"

CFG_CAMPEAO = {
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

EXTRATORES_ALL = (
    "chain",          # 19 (legado)
    "forma_inv",      # 11
    "excentricidade", # 1
    "fourier",        # 12
    "lbp",            # 10 (legado)
    "lbp_roi",        # 10
    "hu",             # 7
    "haralick",       # 4
    "hog",            # 324
    "gabor",          # 16
)

DIMS_MAP = {
    "chain": 19,
    "forma_inv": 11,
    "excentricidade": 1,
    "fourier": 12,
    "lbp": 10,
    "lbp_roi": 10,
    "hu": 7,
    "haralick": 4,
    "hog": 324,
    "gabor": 16,
}


def _indices_blocos(extratores_sel: tuple[str, ...]) -> tuple[list[int], list[int]]:
    """Retorna (indices_totais, indices_hog_relativos) dentro do vetor completo EXTRATORES_ALL."""
    offsets = {}
    pos = 0
    for ext in EXTRATORES_ALL:
        offsets[ext] = (pos, pos + DIMS_MAP[ext])
        pos += DIMS_MAP[ext]

    idxs = []
    hog_rel = []
    rel_pos = 0
    for ext in extratores_sel:
        ini, fim = offsets[ext]
        n = fim - ini
        idxs.extend(range(ini, fim))
        if ext == "hog":
            hog_rel = list(range(rel_pos, rel_pos + n))
        rel_pos += n
    return idxs, hog_rel


def _avaliar_combo(
    X_all: np.ndarray,
    y: np.ndarray,
    extratores_sel: tuple[str, ...],
    tipo_modelo: str,
    hog_pca_n: int | None = None,
    n_splits: int = 5,
) -> dict:
    idxs, hog_rel = _indices_blocos(extratores_sel)
    X = X_all[:, idxs]
    n_total = X.shape[1]
    outros_rel = [i for i in range(n_total) if i not in set(hog_rel)]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y)
    accs, f1s, precs, recs = [], [], [], []

    for tr, te in cv.split(X, y):
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]

        if hog_pca_n is not None and len(hog_rel) > 0:
            n_comp = min(hog_pca_n, len(hog_rel), len(tr) - 1)
            transformers = []
            if outros_rel:
                transformers.append(("outros", StandardScaler(), outros_rel))
            transformers.append((
                "hog_pca",
                Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=n_comp, random_state=42))]),
                hog_rel,
            ))
            prep = ColumnTransformer(transformers)
        else:
            prep = StandardScaler()

        if tipo_modelo == "svm":
            clf = Pipeline([
                ("prep", prep),
                ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42)),
            ])
        else:
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )
            if hog_pca_n is not None and len(hog_rel) > 0:
                clf = Pipeline([("prep", prep), ("rf", rf)])
            else:
                clf = rf

        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        y_pred[te] = pred

        accs.append(float(accuracy_score(y_te, pred)))
        f1s.append(float(f1_score(y_te, pred, average="macro", zero_division=0)))
        precs.append(float(precision_score(y_te, pred, average="macro", zero_division=0)))
        recs.append(float(recall_score(y_te, pred, average="macro", zero_division=0)))

    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    dim_efetiva = (len(outros_rel) + hog_pca_n) if (hog_pca_n is not None and hog_rel) else n_total
    return {
        "n_dims": int(dim_efetiva),
        "acc_mean": round(float(np.mean(accs) * 100.0), 2),
        "acc_std": round(float(np.std(accs) * 100.0), 2),
        "f1_mean": round(float(np.mean(f1s) * 100.0), 2),
        "f1_std": round(float(np.std(f1s) * 100.0), 2),
        "prec_mean": round(float(np.mean(precs) * 100.0), 2),
        "rec_mean": round(float(np.mean(recs) * 100.0), 2),
        "cm": cm.tolist(),
        "erros": int(np.sum(y_pred != y)),
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[*] Extraindo todos os 8 extratores (385 dims) no dataset atual ...")
    dados = extrair_dataset_pipeline(CFG_CAMPEAO, extratores=EXTRATORES_ALL)
    if "erro" in dados:
        raise RuntimeError(dados["erro"])

    X_all = dados["X_pipe"]
    y = dados["y"]
    t_ext = time.perf_counter() - t0
    print(
        f"[*] Extração concluída em {t_ext:.1f}s | {len(y)} imagens "
        f"(Garrafas={(y == 0).sum()}, Bananas={(y == 1).sum()}) | IoU={np.mean(dados['ious']):.4f}\n"
    )

    combos: list[tuple[str, str, tuple[str, ...], int | None]] = [
        # Clássicos e Referências
        ("R0_Chain_LBP_Legado",              "Clássico: Chain + LBP legado (29d)",     ("chain", "lbp"), None),
        ("R0b_Hu_Haralick",                  "Clássico: Hu + Haralick GLCM (11d)",     ("hu", "haralick"), None),
        ("R0c_Chain_LBP_Hu_GLCM",            "Clássico: Chain+LBP+Hu+GLCM (40d)",      ("chain", "lbp", "hu", "haralick"), None),
        ("R1_Campeao_FormaInv_Haralick",     "Ref: FormaInv + Haralick (15d)",         ("forma_inv", "haralick"), None),
        ("R2_Todos4_Classicos",              "Ref: 4 Clássicos Inv. (32d)",            ("forma_inv", "haralick", "hu", "lbp_roi"), None),
        # Novos isolados
        ("N1_Excentricidade",                "Novo: Excentricidade (1d)",              ("excentricidade",), None),
        ("N2_Fourier",                       "Novo: Fourier 12 harm. (12d)",           ("fourier",), None),
        ("N3_Gabor",                         "Novo: Gabor 4x2 (16d)",                  ("gabor",), None),
        ("N4_HOG_Bruto",                     "Novo: HOG 64x64 Bruto (324d)",           ("hog",), None),
        ("N5_HOG_PCA16",                     "Novo: HOG 64x64 + PCA (16d)",            ("hog",), 16),
        # Combinados com o Campeão (FormaInv + Haralick) e Clássicos
        ("C1_Campeao_Excentricidade",        "FormaInv+GLCM + Excentricidade (16d)",   ("forma_inv", "haralick", "excentricidade"), None),
        ("C2_Campeao_Fourier",               "FormaInv+GLCM + Fourier (27d)",          ("forma_inv", "haralick", "fourier"), None),
        ("C3_Campeao_Gabor",                 "FormaInv+GLCM + Gabor (31d)",            ("forma_inv", "haralick", "gabor"), None),
        ("C4_Campeao_HOG_PCA16",             "FormaInv+GLCM + HOG PCA16 (31d)",        ("forma_inv", "haralick", "hog"), 16),
        ("C5_4Classicos_Gabor_HOG_PCA16",    "4 Clássicos + Gabor + HOG PCA16 (64d)",  ("forma_inv", "haralick", "hu", "lbp_roi", "gabor", "hog"), 16),
        ("C6_Todos_Classicos_Novos",         "Todos (4 Cláss. + Exc+Four+Gab+HOG)",    ("forma_inv", "haralick", "hu", "lbp_roi", "excentricidade", "fourier", "gabor", "hog"), 16),
    ]

    linhas_csv = []
    for cid, label, exts, hog_pca in combos:
        for modelo in ("svm", "rf"):
            res = _avaliar_combo(X_all, y, exts, tipo_modelo=modelo, hog_pca_n=hog_pca)
            linhas_csv.append({
                "combinacao": cid,
                "label": label,
                "modelo": modelo.upper(),
                "n_dims": res["n_dims"],
                "acc_mean": res["acc_mean"],
                "acc_std": res["acc_std"],
                "f1_mean": res["f1_mean"],
                "f1_std": res["f1_std"],
                "prec_mean": res["prec_mean"],
                "rec_mean": res["rec_mean"],
                "erros": res["erros"],
                "cm_gg": res["cm"][0][0],
                "cm_gb": res["cm"][0][1],
                "cm_bg": res["cm"][1][0],
                "cm_bb": res["cm"][1][1],
            })

    csv_path = RES_DIR / "novos_extratores.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()))
        writer.writeheader()
        writer.writerows(linhas_csv)

    json_path = RES_DIR / "novos_extratores.json"
    meta_json = {
        "n_imagens": int(len(y)),
        "n_garrafas": int((y == 0).sum()),
        "n_bananas": int((y == 1).sum()),
        "iou_medio": round(float(np.mean(dados["ious"])), 4),
        "dice_medio": round(float(np.mean(dados["dices"])), 4),
        "resultados": linhas_csv,
    }
    json_path.write_text(json.dumps(meta_json, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'Combinação':40s} | {'SVM Acc':13s} | {'SVM F1':13s} | {'RF Acc':13s} | {'RF F1':13s}")
    print("-" * 102)
    by_cid = {}
    for row in linhas_csv:
        by_cid.setdefault(row["combinacao"], {})[row["modelo"]] = row
    for cid, label, _, _ in combos:
        s = by_cid[cid]["SVM"]
        r = by_cid[cid]["RF"]
        print(
            f"{label:40s} | {s['acc_mean']:5.2f}±{s['acc_std']:4.2f}%  | {s['f1_mean']:5.2f}±{s['f1_std']:4.2f}%  "
            f"| {r['acc_mean']:5.2f}±{r['acc_std']:4.2f}%  | {r['f1_mean']:5.2f}±{r['f1_std']:4.2f}%"
        )

    print(f"\n✅ Salvo em:\n  - {csv_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
