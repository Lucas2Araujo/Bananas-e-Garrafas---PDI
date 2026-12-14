"""
Bateria Geral Definitiva (334 imagens):
  1. Comparação de ROI (Sem ROI, PDI Clássico, YOLO+Fallback), Pré-processamento
     (GRAY g=1.0/1.5/2.0, Mediana, Sem Filtro, Canal S, Canal V) e Segmentadores
     (Otsu, Adaptativa, Watershed, GrabCut).
  2. Comparação de Extratores (Clássicos + Novos + Combos) x Classificadores (SVM RBF e RF).
  3. Impacto do Data Augmentation fotométrico (n_aug=3, sem data leakage) nos top modelos.
  4. Diagnóstico por Subclasse CLIP (banana_inteira, casca_banana, garrafa_inteira, garrafa_amassada)
     e Origem (propria vs. web) no melhor modelo geral.

Salva resultados/bateria_geral_334.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
from src.core.validacao_metricas import avaliar_modelo_cv, extrair_dataset_pipeline
from src.experimentos.benchmark_novos_extratores import EXTRATORES_ALL, _indices_blocos
RES_DIR = RAIZ / "resultados"


def _cfg_base(**overrides) -> dict:
    cfg = {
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
    }
    cfg.update(overrides)
    return cfg


def _avaliar_combo_aug(
    X_all: np.ndarray,
    y: np.ndarray,
    exts: tuple[str, ...],
    tipo_modelo: str,
    hog_pca_n: int | None = None,
    C: float = 1.0,
    X_aug_all: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
) -> dict:
    idxs, hog_rel = _indices_blocos(exts)
    X = X_all[:, idxs]
    X_aug = X_aug_all[:, idxs] if X_aug_all is not None else None
    outros_rel = [i for i in range(X.shape[1]) if i not in set(hog_rel)]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y)
    accs, f1s = [], []

    for tr, te in cv.split(X, y):
        X_tr, y_tr = X[tr], y[tr]
        if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
            m = np.isin(orig_idx_aug, tr)
            if np.any(m):
                X_tr = np.vstack([X_tr, X_aug[m]])
                y_tr = np.concatenate([y_tr, y_aug[m]])

        if hog_pca_n is not None and hog_rel:
            n_comp = min(hog_pca_n, len(hog_rel), len(X_tr) - 1)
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
                ("svm", SVC(kernel="rbf", C=C, class_weight="balanced", random_state=42)),
            ])
        else:
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )
            clf = Pipeline([("prep", prep), ("rf", rf)]) if (hog_pca_n is not None and hog_rel) else rf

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


def main() -> None:
    t_ini = time.perf_counter()
    roi_cache: dict = {}

    # ------------------------------------------------------------------
    # BLOCO 1: Pré-processamento, ROI e Segmentadores (sonda: forma_inv + haralick)
    # ------------------------------------------------------------------
    configs_preproc_seg = [
        ("Otsu | GRAY | Gauss 5x5 | g=1.5 (Ref)",   _cfg_base()),
        ("Otsu | GRAY | Gauss 5x5 | g=1.0",         _cfg_base(gamma=1.0)),
        ("Otsu | GRAY | Gauss 5x5 | g=2.0",         _cfg_base(gamma=2.0)),
        ("Otsu | GRAY | Mediana 5x5 | g=1.5",       _cfg_base(filtro="Mediana")),
        ("Otsu | GRAY | Sem Filtro | g=1.5",        _cfg_base(filtro="Nenhum")),
        ("Otsu | Canal S (HSV) | Gauss | g=2.0",    _cfg_base(canal="S", gamma=2.0)),
        ("Otsu | Canal V (HSV) | Gauss | g=1.5",    _cfg_base(canal="V", gamma=1.5)),
        ("Adaptativa | GRAY | Gauss | g=1.5",       _cfg_base(metodo_seg="Adaptativa")),
        ("Watershed | GRAY | Gauss | g=1.5",        _cfg_base(metodo_seg="Watershed")),
        ("GrabCut | BGR (ROI 256px)",               _cfg_base(metodo_seg="GrabCut")),
        ("ROI: PDI Classico | Otsu GRAY g=1.5",     _cfg_base(modo_roi="PDI Clássico")),
        ("ROI: Sem ROI | Otsu GRAY g=1.5",          _cfg_base(modo_roi="Sem ROI")),
    ]

    print("=== BLOCO 1: PRÉ-PROCESSAMENTO, ROI E SEGMENTADORES (sonda: forma_inv+haralick) ===")
    res_bloco1 = []
    melhor_cfg_nome = ""
    melhor_cfg = _cfg_base()
    melhor_score_b1 = -1.0

    for nome, cfg in configs_preproc_seg:
        d = extrair_dataset_pipeline(cfg, extratores=("forma_inv", "haralick"), roi_cache=roi_cache)
        r_svm = avaliar_modelo_cv(d["X_gt"], d["X_pipe"], d["y"], ("forma_inv", "haralick"), tipo_modelo="svm")
        r_rf = avaliar_modelo_cv(d["X_gt"], d["X_pipe"], d["y"], ("forma_inv", "haralick"), tipo_modelo="rf")
        iou_m = float(np.mean(d["ious"]))
        dice_m = float(np.mean(d["dices"]))
        ms_m = float(np.mean(d["tempos_ms"]))
        item = {
            "nome": nome,
            "iou": round(iou_m, 4),
            "dice": round(dice_m, 4),
            "tempo_ms": round(ms_m, 1),
            "svm_f1": round(r_svm["f1_mean"] * 100, 2),
            "svm_std": round(r_svm["f1_std"] * 100, 2),
            "rf_f1": round(r_rf["f1_mean"] * 100, 2),
            "rf_std": round(r_rf["f1_std"] * 100, 2),
        }
        res_bloco1.append(item)
        print(
            f"  {nome:40s} | IoU={iou_m:.4f} | Dice={dice_m:.4f} | {ms_m:5.1f}ms "
            f"| SVM F1={item['svm_f1']:5.2f}±{item['svm_std']:4.2f}% | RF F1={item['rf_f1']:5.2f}±{item['rf_std']:4.2f}%"
        )
        # Escolhe melhor configuração rápida (exclui GrabCut lento se empatado; critério: SVM F1 + 0.2*IoU)
        score = item["svm_f1"] + 5.0 * iou_m
        if score > melhor_score_b1:
            melhor_score_b1 = score
            melhor_cfg_nome = nome
            melhor_cfg = cfg

    print(f"\n[*] Melhor configuração de pré-proc/segmentação: {melhor_cfg_nome}\n")

    # ------------------------------------------------------------------
    # BLOCO 2 & 3: Extratores x Classificadores x Data Augmentation (n_aug=3)
    # ------------------------------------------------------------------
    print("[*] Extraindo todos os 8 extratores (385 dims) + Data Augmentation fotométrico (n_aug=3) ...")
    dados_full = extrair_dataset_pipeline(
        melhor_cfg,
        extratores=EXTRATORES_ALL,
        roi_cache=roi_cache,
        n_aug=3,
        aug_seed=42,
    )
    X_all = dados_full["X_pipe"]
    y = dados_full["y"]
    X_aug_all = dados_full["X_pipe_aug"]
    y_aug = dados_full["y_aug"]
    orig_idx_aug = dados_full["orig_idx_aug"]
    metas = dados_full["metadados"]
    subs = np.array([m["subclasse"] for m in metas])
    origens = np.array(["propria" if m["nome"].startswith("2026") else "web" for m in metas])

    combos_b2 = [
        ("FormaInv + Haralick (15d)",                  ("forma_inv", "haralick"), None, 1.0),
        ("4 Classicos (32d)",                          ("forma_inv", "haralick", "hu", "lbp_roi"), None, 1.0),
        ("Camp + Excentricidade (16d)",                ("forma_inv", "haralick", "excentricidade"), None, 1.0),
        ("Camp + Gabor (31d)",                         ("forma_inv", "haralick", "gabor"), None, 1.0),
        ("Camp + HOG_PCA16 (31d)",                     ("forma_inv", "haralick", "hog"), 16, 1.0),
        ("Camp + Exc+Fourier+Gabor (44d)",             ("forma_inv", "haralick", "excentricidade", "fourier", "gabor"), None, 1.0),
        ("4 Classicos + Gabor + HOG_PCA16 (C=1.0)",    ("forma_inv", "haralick", "hu", "lbp_roi", "gabor", "hog"), 16, 1.0),
        ("4 Classicos + Gabor + HOG_PCA16 (C=2.0)",    ("forma_inv", "haralick", "hu", "lbp_roi", "gabor", "hog"), 16, 2.0),
        ("4 Classicos + Exc+Four+Gab + HOG_PCA16",     ("forma_inv", "haralick", "hu", "lbp_roi", "excentricidade", "fourier", "gabor", "hog"), 16, 2.0),
    ]

    print("\n=== BLOCO 2 & 3: EXTRATORES x CLASSIFICADORES x DATA AUGMENTATION (334 imgs) ===")
    res_bloco2 = []
    melhor_global = None
    melhor_yp = None

    for nome, exts, hog_pca, C in combos_b2:
        row_info = {"combo": nome}
        for usar_aug in (False, True):
            tag = "aug3" if usar_aug else "noaug"
            for mod in ("svm", "rf"):
                if mod == "rf" and C != 1.0:
                    continue
                r = _avaliar_combo_aug(
                    X_all, y, exts, tipo_modelo=mod, hog_pca_n=hog_pca, C=C,
                    X_aug_all=X_aug_all if usar_aug else None,
                    y_aug=y_aug if usar_aug else None,
                    orig_idx_aug=orig_idx_aug if usar_aug else None,
                )
                key = f"{mod}_{tag}"
                row_info[key] = {k: v for k, v in r.items() if k != "y_pred"}
                if melhor_global is None or r["f1_mean"] > melhor_global["f1_mean"]:
                    melhor_global = {"combo": nome, "modelo": mod.upper(), "aug": usar_aug, **row_info[key]}
                    melhor_yp = r["y_pred"]
        res_bloco2.append(row_info)

        s0 = row_info["svm_noaug"]
        s1 = row_info["svm_aug3"]
        r0 = row_info.get("rf_noaug")
        r1 = row_info.get("rf_aug3")
        rf_str = (
            f"RF: {r0['f1_mean']:5.2f}% / Aug: {r1['f1_mean']:5.2f}%"
            if r0 and r1 else "RF: —"
        )
        print(
            f"  {nome:42s} | SVM: {s0['f1_mean']:5.2f}±{s0['f1_std']:4.2f}% ({s0['erros']:2d}e) "
            f"| SVM+Aug: {s1['f1_mean']:5.2f}±{s1['f1_std']:4.2f}% ({s1['erros']:2d}e) | {rf_str}"
        )

    # ------------------------------------------------------------------
    # BLOCO 4: Diagnóstico por Subclasse CLIP e Origem no Melhor Modelo Geral
    # ------------------------------------------------------------------
    print(f"\n=== BLOCO 4: DIAGNÓSTICO DO MELHOR MODELO GERAL ===")
    print(
        f"Campeão: {melhor_global['combo']} | {melhor_global['modelo']} | Aug={melhor_global['aug']} "
        f"| F1={melhor_global['f1_mean']:.2f}±{melhor_global['f1_std']:.2f}% | Erros={melhor_global['erros']}/334 | CM={melhor_global['cm']}"
    )

    por_sub = {}
    for s in sorted(set(subs.tolist())):
        msk = subs == s
        por_sub[s] = {
            "n": int(msk.sum()),
            "erros": int(np.sum(melhor_yp[msk] != y[msk])),
            "acc": round(float(np.mean(melhor_yp[msk] == y[msk]) * 100), 1),
        }
    por_orig = {}
    for o in ("propria", "web"):
        msk = origens == o
        por_orig[o] = {
            "n": int(msk.sum()),
            "erros": int(np.sum(melhor_yp[msk] != y[msk])),
            "acc": round(float(np.mean(melhor_yp[msk] == y[msk]) * 100), 1),
        }

    print("  Por subclasse CLIP:", por_sub)
    print("  Por origem:", por_orig)

    nomes_cls = {0: "Garrafa", 1: "Banana"}
    erros_lista = []
    for idx, (m, yt, yp) in enumerate(zip(metas, y.tolist(), melhor_yp.tolist())):
        if yt != yp:
            erros_lista.append({
                "filepath": f"{m['classe_pasta']}/{m['nome']}",
                "real": nomes_cls[yt],
                "predito": nomes_cls[yp],
                "subclasse": m["subclasse"],
                "origem": str(origens[idx]),
                "iou": round(float(m["iou"]), 4),
            })
    erros_lista.sort(key=lambda e: e["iou"])
    print("\n  Erros restantes:")
    for e in erros_lista:
        print(
            f"    - {e['filepath']:32s} | {e['real']:7s} -> {e['predito']:7s} "
            f"| sub={e['subclasse']:16s} | {e['origem']:7s} | IoU={e['iou']:.4f}"
        )

    out_json = RES_DIR / "bateria_geral_334.json"
    out_json.write_text(
        json.dumps(
            {
                "n_imagens": int(len(y)),
                "n_garrafas": int((y == 0).sum()),
                "n_bananas": int((y == 1).sum()),
                "tempo_total_s": round(time.perf_counter() - t_ini, 1),
                "melhor_preproc_seg": melhor_cfg_nome,
                "bloco1_preproc_seg": res_bloco1,
                "bloco2_extratores_aug": res_bloco2,
                "melhor_global": melhor_global,
                "por_subclasse": por_sub,
                "por_origem": por_orig,
                "erros_melhor_global": erros_lista,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ Relatório JSON salvo em: {out_json} (tempo total: {time.perf_counter() - t_ini:.1f}s)")


if __name__ == "__main__":
    main()
