"""
Estudo de ablação completo dos 4 extratores clássicos:
  - forma_inv (11 dims): ChainDiff 8 + Compacidade + Solidez + AspectRatio minAreaRect
  - hu (7 dims): 7 Momentos Invariantes de Hu (escala log)
  - lbp_roi (10 dims): LBP uniforme invariante à rotação (ROI intacta, mask > 0)
  - haralick (4 dims): GLCM Contraste, Homogeneidade, Energia, Correlação

Testa isolados, pares, trios e todos os 4 juntos em RF e SVM (RBF + StandardScaler),
comparando YOLO+Fallback (corrigido) vs. Sem ROI (gamma 1.5 e 2.0), e salva o modelo campeão em dataset/modelo_pdi.pkl.
"""

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.core.validacao_metricas import (
    DATASET_DIR,
    _criar_classificador,
    avaliar_modelo_cv,
    extrair_dataset_pipeline,
    nomes_features,
)

BLOCOS_DIMS = {
    "forma_inv": (0, 11),
    "lbp_roi": (11, 21),
    "hu": (21, 28),
    "haralick": (28, 32),
}

EXTRATORES_ALL = ("forma_inv", "lbp_roi", "hu", "haralick")

COMBINACOES: list[tuple[str, tuple[str, ...]]] = [
    ("1_So_FormaInv", ("forma_inv",)),
    ("2_So_Hu", ("hu",)),
    ("3_So_LBP", ("lbp_roi",)),
    ("4_So_Haralick", ("haralick",)),
    ("5_FormaInv+LBP", ("forma_inv", "lbp_roi")),
    ("6_FormaInv+Haralick", ("forma_inv", "haralick")),
    ("7_Hu+LBP", ("hu", "lbp_roi")),
    ("8_Hu+Haralick", ("hu", "haralick")),
    ("9_FormaInv+Hu+LBP", ("forma_inv", "lbp_roi", "hu")),
    ("10_FormaInv+LBP+Haralick", ("forma_inv", "lbp_roi", "haralick")),
    ("11_Todos_4_Extratores", ("forma_inv", "lbp_roi", "hu", "haralick")),
]

CONFIGS_PIPE: list[tuple[str, dict]] = [
    (
        "YOLO_Fix_g2.0",
        {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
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
        },
    ),
    (
        "YOLO_Fix_g1.5",
        {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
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
        },
    ),
    (
        "SemROI_g1.5",
        {
            "modo_roi": "Sem ROI",
            "padding_roi": 10,
            "canal": "GRAY",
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
        },
    ),
    (
        "SemROI_g2.0",
        {
            "modo_roi": "Sem ROI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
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
        },
    ),
]


def _fatiar_colunas(X_all: np.ndarray, extratores: tuple[str, ...]) -> np.ndarray:
    partes = []
    for ext in extratores:
        ini, fim = BLOCOS_DIMS[ext]
        partes.append(X_all[:, ini:fim])
    return np.hstack(partes).astype(np.float32)


def executar_ablacao(saida_dir: Path = RAIZ / "resultados"):
    saida_dir.mkdir(parents=True, exist_ok=True)
    roi_cache: dict = {}
    linhas: list[dict] = []

    campeao_yolo = None  # Melhor F1-Macro sob YOLO + Fallback PDI (pronto para demo/webcam)

    for nome_pipe, cfg in CONFIGS_PIPE:
        print(f"\n▶ Extraindo 4 blocos ({nome_pipe}) ...")
        dados = extrair_dataset_pipeline(cfg, extratores=EXTRATORES_ALL, roi_cache=roi_cache)
        if "erro" in dados:
            raise RuntimeError(dados["erro"])

        X_gt_all, X_pipe_all, y_arr = dados["X_gt"], dados["X_pipe"], dados["y"]
        ious = np.array(dados["ious"])
        iou_all = float(ious.mean())
        iou_gar = float(ious[y_arr == 0].mean())
        iou_ban = float(ious[y_arr == 1].mean())
        n_splits = min(5, int(np.bincount(y_arr).min()))

        # Exporta matriz completa de 32 features do YOLO_Fix_g2.0 para o heatmap de correlação
        if nome_pipe == "YOLO_Fix_g2.0":
            nomes_32 = nomes_features(EXTRATORES_ALL)
            feat_csv = saida_dir / "features_32_YOLO_Fix_g2.0.csv"
            with open(feat_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["arquivo", "classe", "classe_id", "subclasse", "iou"] + nomes_32)
                for meta, row in zip(dados["metadados"], X_pipe_all):
                    w.writerow([meta["nome"], meta["classe_pasta"], meta["classe_id"], "", f"{meta['iou']:.4f}"] + [f"{float(v):.6f}" for v in row])

        for nome_combo, exts in COMBINACOES:
            X_gt_sub = _fatiar_colunas(X_gt_all, exts)
            X_pipe_sub = _fatiar_colunas(X_pipe_all, exts)

            for mod in ("rf", "svm"):
                r = avaliar_modelo_cv(
                    X_gt_arr=X_gt_sub,
                    X_pipe_arr=X_pipe_sub,
                    y_arr=y_arr,
                    extratores=exts,
                    modo_experimento="pipeline_para_pipeline",
                    tipo_modelo=mod,
                    n_splits=n_splits,
                )
                cm = r["matriz_confusao"]
                linha = {
                    "pipeline": nome_pipe,
                    "combinacao": nome_combo,
                    "extratores": "+".join(exts),
                    "n_features": int(X_pipe_sub.shape[1]),
                    "modelo": mod.upper(),
                    "n_amostras": int(len(y_arr)),
                    "n_garrafas": int((y_arr == 0).sum()),
                    "n_bananas": int((y_arr == 1).sum()),
                    "iou_all": round(iou_all, 4),
                    "iou_gar": round(iou_gar, 4),
                    "iou_ban": round(iou_ban, 4),
                    "acc_mean": round(r["acc_mean"] * 100.0, 2),
                    "acc_std": round(r["acc_std"] * 100.0, 2),
                    "f1_mean": round(r["f1_mean"] * 100.0, 2),
                    "f1_std": round(r["f1_std"] * 100.0, 2),
                    "rec_mean": round(r["rec_mean"] * 100.0, 2),
                    "rec_std": round(r["rec_std"] * 100.0, 2),
                    "rec_gar_mean": round(r["rec_gar_mean"] * 100.0, 2),
                    "rec_ban_mean": round(r["rec_ban_mean"] * 100.0, 2),
                    "prec_mean": round(r["prec_mean"] * 100.0, 2),
                    "prec_std": round(r["prec_std"] * 100.0, 2),
                    "cm_gg": int(cm[0, 0]),
                    "cm_gb": int(cm[0, 1]),
                    "cm_bg": int(cm[1, 0]),
                    "cm_bb": int(cm[1, 1]),
                    "peso_forma_pct": round(r["peso_forma"] * 100.0, 1) if mod == "rf" else "",
                    "peso_textura_pct": round(r["peso_textura"] * 100.0, 1) if mod == "rf" else "",
                }
                linhas.append(linha)

                if nome_pipe.startswith("YOLO_Fix"):
                    score = (r["f1_mean"], -r["f1_std"], iou_all)
                    if campeao_yolo is None or score > campeao_yolo["score"]:
                        campeao_yolo = {
                            "score": score,
                            "linha": linha,
                            "cfg": cfg,
                            "extratores": exts,
                            "tipo_modelo": mod,
                            "X_pipe": X_pipe_sub,
                            "y": y_arr,
                        }

    csv_out = saida_dir / "ablacao_extratores.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)

    # Salva modelo campeão pronto para demonstração ao vivo / webcam no Estúdio PDI
    if campeao_yolo is not None:
        if campeao_yolo["tipo_modelo"] == "svm":
            clf_final = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=3)),
            ])
        else:
            clf_final = _criar_classificador("rf")
        clf_final.fit(campeao_yolo["X_pipe"], campeao_yolo["y"])

        pacote = {
            "modelo": clf_final,
            "tipo_modelo": campeao_yolo["tipo_modelo"],
            "extratores": campeao_yolo["extratores"],
            "cfg": campeao_yolo["cfg"],
            "metricas": campeao_yolo["linha"],
        }
        with open(DATASET_DIR / "modelo_pdi.pkl", "wb") as f:
            pickle.dump(pacote, f)
        with open(saida_dir / "campeao_yolo.json", "w", encoding="utf-8") as f:
            json.dump(campeao_yolo["linha"], f, indent=2, ensure_ascii=False)

    print("\n=== TOP 10 GERAL (por F1-Macro) ===")
    top10 = sorted(linhas, key=lambda r: (r["f1_mean"], -r["f1_std"]), reverse=True)[:10]
    print(f"{'Pipeline':<14} | {'Combinação':<25} | {'Mod':<3} | {'Acc (%)':>12} | {'F1 (%)':>12} | {'Rec (%)':>12} | {'R_Gar':>5} | {'R_Ban':>5} | {'Prec (%)':>12} | CM")
    for r in top10:
        cm_s = f"[{r['cm_gg']},{r['cm_gb']}/{r['cm_bg']},{r['cm_bb']}]"
        print(
            f"{r['pipeline']:<14} | {r['combinacao']:<25} | {r['modelo']:<3} | "
            f"{r['acc_mean']:5.2f}±{r['acc_std']:4.2f} | {r['f1_mean']:5.2f}±{r['f1_std']:4.2f} | "
            f"{r['rec_mean']:5.2f}±{r['rec_std']:4.2f} | {r['rec_gar_mean']:5.1f} | {r['rec_ban_mean']:5.1f} | "
            f"{r['prec_mean']:5.2f}±{r['prec_std']:4.2f} | {cm_s}"
        )

    print("\n=== ABLAÇÃO COMPLETA EM YOLO_Fix_g2.0 (RF vs SVM) ===")
    for r in linhas:
        if r["pipeline"] == "YOLO_Fix_g2.0":
            cm_s = f"[{r['cm_gg']},{r['cm_gb']}/{r['cm_bg']},{r['cm_bb']}]"
            print(
                f"{r['combinacao']:<25} | {r['modelo']:<3} ({r['n_features']:2d}d) | "
                f"Acc={r['acc_mean']:5.2f}±{r['acc_std']:4.2f} | F1={r['f1_mean']:5.2f}±{r['f1_std']:4.2f} | "
                f"Rec={r['rec_mean']:5.2f} (G:{r['rec_gar_mean']:4.1f} B:{r['rec_ban_mean']:4.1f}) | CM={cm_s}"
            )

    if campeao_yolo is not None:
        c = campeao_yolo["linha"]
        print(f"\n🏆 Modelo campeão YOLO+Fallback salvo em dataset/modelo_pdi.pkl:")
        print(f"   {c['pipeline']} | {c['combinacao']} | {c['modelo']} | F1={c['f1_mean']}±{c['f1_std']}% | Rec={c['rec_mean']}% (G:{c['rec_gar_mean']}% B:{c['rec_ban_mean']}%)")
    print(f"✅ Salvo: {csv_out}")


if __name__ == "__main__":
    executar_ablacao()
