"""
Bateria Geral de Fine-Tuning no Padrão Otsu + Canal V (HSV) (~571+ imagens):
  1. Pré-processamento & Pós-processamento Morfológico (gama, filtro, ksize, ordem, morfologia, region_filling).
  2. Todos os Extratores Atômicos & Combos x Augmentation Fotométrico (n_aug=0 vs n_aug=3).
  3. Fine-Tuning refinado de SVM RBF (C, gamma) e Random Forest (max_depth, min_samples_leaf, max_features).
  4. Diagnóstico de Distratores (erros persistentes SVM+RF, IoU crítico, margem invertida) vs.
     Fotos Mais Significativas (Vetores de Suporte de margem corretos) + desempenho por subclasse CLIP.

Salva resultados/fine_tuning_geral_v.json.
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

from src.core.validacao_metricas import avaliar_modelo_cv, extrair_dataset_pipeline, nomes_features

RES_DIR = RAIZ / "resultados"

EXTRATORES_ALL = (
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
    "hog",             # 324
)


def _cfg_v(**ov) -> dict:
    cfg = {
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
    cfg.update(ov)
    return cfg


def _avaliar_cv(
    X: np.ndarray,
    y: np.ndarray,
    clf_builder,
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    retornar_margem: bool = False,
) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y)
    margens = np.zeros(len(y), dtype=np.float64)
    accs, f1s = [], []

    for tr, te in cv.split(X, y):
        X_tr, y_tr = X[tr], y[tr]
        if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
            m = np.isin(orig_idx_aug, tr)
            if np.any(m):
                X_tr = np.vstack([X_tr, X_aug[m]])
                y_tr = np.concatenate([y_tr, y_aug[m]])
        clf = clf_builder()
        clf.fit(X_tr, y_tr)
        p = clf.predict(X[te])
        y_pred[te] = p
        if retornar_margem:
            if hasattr(clf, "decision_function"):
                margens[te] = clf.decision_function(X[te])
            elif hasattr(clf, "predict_proba"):
                margens[te] = clf.predict_proba(X[te])[:, 1] - 0.5
        accs.append(float(accuracy_score(y[te], p)))
        f1s.append(float(f1_score(y[te], p, average="macro", zero_division=0)))

    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    out = {
        "acc_mean": round(float(np.mean(accs) * 100), 2),
        "acc_std": round(float(np.std(accs) * 100), 2),
        "f1_mean": round(float(np.mean(f1s) * 100), 2),
        "f1_std": round(float(np.std(f1s) * 100), 2),
        "erros": int(np.sum(y_pred != y)),
        "cm": cm.tolist(),
        "y_pred": y_pred,
    }
    if retornar_margem:
        out["margens"] = margens
    return out


def main() -> None:
    t0 = time.perf_counter()
    roi_cache: dict = {}

    # ------------------------------------------------------------------
    # BLOCO 1: Variações de Pré-processamento e Pós-processamento (Canal V + Otsu)
    # ------------------------------------------------------------------
    sonda_exts = ("chain_inv", "compacidade", "solidez", "aspect_ratio", "haralick", "gabor")
    configs_b1 = [
        ("g=1.5 | Gauss 5x5 | filtro->g | Fech 5x5 + Fill (Ref)", _cfg_v()),
        ("g=1.0 | Gauss 5x5 | filtro->g | Fech 5x5 + Fill",       _cfg_v(gamma=1.0)),
        ("g=1.25| Gauss 5x5 | filtro->g | Fech 5x5 + Fill",       _cfg_v(gamma=1.25)),
        ("g=1.75| Gauss 5x5 | filtro->g | Fech 5x5 + Fill",       _cfg_v(gamma=1.75)),
        ("g=2.0 | Gauss 5x5 | filtro->g | Fech 5x5 + Fill",       _cfg_v(gamma=2.0)),
        ("g=1.5 | Gauss 3x3 | filtro->g | Fech 5x5 + Fill",       _cfg_v(filtro_ksize=3)),
        ("g=1.5 | Mediana 5x5 | filtro->g | Fech 5x5 + Fill",     _cfg_v(filtro="Mediana")),
        ("g=1.5 | Sem Filtro | filtro->g | Fech 5x5 + Fill",      _cfg_v(filtro="Nenhum")),
        ("g=1.5 | Gauss 5x5 | g->filtro | Fech 5x5 + Fill",       _cfg_v(ordem_preproc="gamma_filtro")),
        ("g=1.5 | Gauss 5x5 | filtro->g | Fech 3x3 + Fill",       _cfg_v(morf_ksize=3)),
        ("g=1.5 | Gauss 5x5 | filtro->g | Fech 7x7 + Fill",       _cfg_v(morf_ksize=7)),
        ("g=1.5 | Gauss 5x5 | filtro->g | Fech 5x5 SEM Fill",     _cfg_v(region_filling=False)),
        ("g=1.5 | Gauss 5x5 | filtro->g | Abertura+Fech 5x5+Fill",_cfg_v(morfologia="Abertura+Fechamento")),
    ]

    print("=== BLOCO 1: PRÉ-PROCESSAMENTO E MORFOLOGIA (Canal V HSV + Otsu) ===")
    res_b1 = []
    melhor_b1_nome = ""
    melhor_b1_cfg = _cfg_v()
    melhor_b1_score = -1.0

    for nome, cfg in configs_b1:
        d = extrair_dataset_pipeline(cfg, extratores=sonda_exts, roi_cache=roi_cache)
        rs = avaliar_modelo_cv(d["X_gt"], d["X_pipe"], d["y"], sonda_exts, tipo_modelo="svm")
        rr = avaliar_modelo_cv(d["X_gt"], d["X_pipe"], d["y"], sonda_exts, tipo_modelo="rf")
        iou = float(np.mean(d["ious"]))
        dice = float(np.mean(d["dices"]))
        item = {
            "nome": nome,
            "iou": round(iou, 4),
            "dice": round(dice, 4),
            "svm_f1": round(rs["f1_mean"] * 100, 2),
            "svm_std": round(rs["f1_std"] * 100, 2),
            "rf_f1": round(rr["f1_mean"] * 100, 2),
            "rf_std": round(rr["f1_std"] * 100, 2),
        }
        res_b1.append(item)
        print(
            f"  {nome:56s} | IoU={iou:.4f} | SVM={item['svm_f1']:5.2f}±{item['svm_std']:4.2f}% | RF={item['rf_f1']:5.2f}±{item['rf_std']:4.2f}%"
        )
        score = item["svm_f1"] + 3.0 * iou
        if score > melhor_b1_score:
            melhor_b1_score = score
            melhor_b1_nome = nome
            melhor_b1_cfg = cfg

    print(f"\n[*] Melhor Pré/Pós-processamento: {melhor_b1_nome}\n")

    # ------------------------------------------------------------------
    # BLOCO 2: Todos os Extratores Atômicos & Combos (sem e com Aug n=3)
    # ------------------------------------------------------------------
    print("[*] Extraindo todos os extratores atômicos (385 dims) + Augmentation fotométrico (n_aug=3) ...")
    dados = extrair_dataset_pipeline(melhor_b1_cfg, extratores=EXTRATORES_ALL, roi_cache=roi_cache, n_aug=3, aug_seed=42)
    X_all = dados["X_pipe"]
    y = dados["y"]
    X_aug_all = dados["X_pipe_aug"]
    y_aug = dados["y_aug"]
    orig_idx_aug = dados["orig_idx_aug"]
    metas = dados["metadados"]
    subs = np.array([m.get("subclasse") or "sem_subclasse" for m in metas])
    origens = np.array(["propria" if m["nome"].startswith("2026") else "web" for m in metas])
    print(f"[*] Dataset: {len(y)} imagens (Garrafas={(y==0).sum()}, Bananas={(y==1).sum()}) | IoU={np.mean(dados['ious']):.4f}\n")

    offsets = {}
    pos = 0
    for ext in EXTRATORES_ALL:
        n_e = len(nomes_features((ext,)))
        offsets[ext] = list(range(pos, pos + n_e))
        pos += n_e

    def _cols(exts: tuple[str, ...]) -> tuple[list[int], bool]:
        out = []
        for e in exts:
            out.extend(offsets[e])
        return out, ("hog" in exts)

    combos_b2 = [
        ("Textura (Haralick+Gabor+LBP_ROI) [30d]",              ("haralick", "gabor", "lbp_roi")),
        ("Textura + Solidez + Compacidade [32d]",               ("haralick", "gabor", "lbp_roi", "solidez", "compacidade")),
        ("Har+Gab + Sol+Comp+ChainInv+AR [31d]",                ("haralick", "gabor", "solidez", "compacidade", "chain_inv", "aspect_ratio")),
        ("Textura + Sol+Comp+ChainInv+AR [41d]",                ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "chain_inv", "aspect_ratio")),
        ("Textura + Forma Atomica + Hu [48d]",                  ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "chain_inv", "aspect_ratio", "hu")),
        ("Textura + Forma Atomica + Fourier [53d]",             ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "chain_inv", "aspect_ratio", "fourier")),
        ("Textura + Forma Atomica + Exc [42d]",                 ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "chain_inv", "aspect_ratio", "excentricidade")),
        ("Textura + Sol+Comp + HOG_PCA16 [48d]",                ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "hog")),
        ("Textura + Forma Atomica + HOG_PCA16 [57d]",           ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "chain_inv", "aspect_ratio", "hog")),
        ("Textura + Forma Atomica + Hu + HOG_PCA16 [64d]",      ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "chain_inv", "aspect_ratio", "hu", "hog")),
    ]

    print("=== BLOCO 2: COMBINAÇÕES DE EXTRATORES x AUGMENTATION (n_aug=0 vs 3) ===")
    res_b2 = []
    top_candidatos_tuning = []

    for nome, exts in combos_b2:
        cols, tem_hog = _cols(exts)
        Xc, Xc_aug = X_all[:, cols], X_aug_all[:, cols]
        n_c = Xc.shape[1]
        outros = list(range(n_c - 324)) if tem_hog else list(range(n_c))
        hog_rel = list(range(n_c - 324, n_c)) if tem_hog else []

        def _prep():
            if tem_hog:
                return ColumnTransformer([
                    ("outros", StandardScaler(), outros),
                    ("hog_pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=16, random_state=42))]), hog_rel),
                ])
            return StandardScaler()

        svm_fn = lambda: Pipeline([("prep", _prep()), ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42))])
        rf_fn = lambda: (
            Pipeline([("prep", _prep()), ("rf", RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42))])
            if tem_hog
            else RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)
        )

        s0 = _avaliar_cv(Xc, y, svm_fn)
        s1 = _avaliar_cv(Xc, y, svm_fn, Xc_aug, y_aug, orig_idx_aug)
        r0 = _avaliar_cv(Xc, y, rf_fn)
        r1 = _avaliar_cv(Xc, y, rf_fn, Xc_aug, y_aug, orig_idx_aug)

        item = {
            "nome": nome,
            "exts": list(exts),
            "svm_noaug": {k: v for k, v in s0.items() if k != "y_pred"},
            "svm_aug3": {k: v for k, v in s1.items() if k != "y_pred"},
            "rf_noaug": {k: v for k, v in r0.items() if k != "y_pred"},
            "rf_aug3": {k: v for k, v in r1.items() if k != "y_pred"},
        }
        res_b2.append(item)
        top_candidatos_tuning.append((max(s0["f1_mean"], s1["f1_mean"]), nome, exts))
        print(
            f"  {nome:48s} | SVM: {s0['f1_mean']:5.2f}% / Aug:{s1['f1_mean']:5.2f}% ({s1['erros']:2d}e) "
            f"| RF: {r0['f1_mean']:5.2f}% / Aug:{r1['f1_mean']:5.2f}% ({r1['erros']:2d}e)"
        )

    # ------------------------------------------------------------------
    # BLOCO 3: Fine-Tuning de SVM RBF e Random Forest nos Top-4 Candidatos
    # ------------------------------------------------------------------
    top_candidatos_tuning.sort(key=lambda x: x[0], reverse=True)
    top4 = top_candidatos_tuning[:4]
    print("\n=== BLOCO 3: FINE-TUNING SVM RBF E RANDOM FOREST (Top-4 Candidatos, Aug n=3) ===")

    best_svm = None
    best_svm_yp = None
    best_svm_mg = None
    best_rf = None
    best_rf_yp = None

    for _, nome, exts in top4:
        cols, tem_hog = _cols(exts)
        Xc, Xc_aug = X_all[:, cols], X_aug_all[:, cols]
        n_c = Xc.shape[1]
        outros = list(range(n_c - 324)) if tem_hog else list(range(n_c))
        hog_rel = list(range(n_c - 324, n_c)) if tem_hog else []

        def _prep_t():
            if tem_hog:
                return ColumnTransformer([
                    ("outros", StandardScaler(), outros),
                    ("hog_pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=16, random_state=42))]), hog_rel),
                ])
            return StandardScaler()

        for C in (0.5, 1.0, 2.0, 5.0, 10.0):
            for gam in ("scale", 0.01, 0.02, 0.05):
                r = _avaliar_cv(
                    Xc, y,
                    lambda C=C, gam=gam: Pipeline([("prep", _prep_t()), ("svm", SVC(kernel="rbf", C=C, gamma=gam, class_weight="balanced", random_state=42))]),
                    Xc_aug, y_aug, orig_idx_aug,
                    retornar_margem=True,
                )
                if best_svm is None or (r["f1_mean"], -r["f1_std"]) > (best_svm["f1_mean"], -best_svm["f1_std"]):
                    best_svm = {"nome": nome, "exts": list(exts), "params": {"C": C, "gamma": gam}, **{k: v for k, v in r.items() if k not in ("y_pred", "margens")}}
                    best_svm_yp = r["y_pred"]
                    best_svm_mg = r["margens"]

        for md in (6, 10, 14, None):
            for msl in (1, 2, 3):
                for mf in ("sqrt", 0.35):
                    r = _avaliar_cv(
                        Xc, y,
                        lambda md=md, msl=msl, mf=mf: (
                            Pipeline([("prep", _prep_t()), ("rf", RandomForestClassifier(n_estimators=250, max_depth=md, min_samples_leaf=msl, max_features=mf, class_weight="balanced", random_state=42, n_jobs=-1))])
                            if tem_hog
                            else RandomForestClassifier(n_estimators=250, max_depth=md, min_samples_leaf=msl, max_features=mf, class_weight="balanced", random_state=42, n_jobs=-1)
                        ),
                        Xc_aug, y_aug, orig_idx_aug,
                    )
                    if best_rf is None or (r["f1_mean"], -r["f1_std"]) > (best_rf["f1_mean"], -best_rf["f1_std"]):
                        best_rf = {"nome": nome, "exts": list(exts), "params": {"max_depth": md, "min_samples_leaf": msl, "max_features": mf}, **{k: v for k, v in r.items() if k != "y_pred"}}
                        best_rf_yp = r["y_pred"]

    print(f"  🏆 Melhor SVM Tunado: {best_svm['nome']} | params={best_svm['params']} | F1={best_svm['f1_mean']:.2f}±{best_svm['f1_std']:.2f}% | Acc={best_svm['acc_mean']:.2f}% | Erros={best_svm['erros']}/{len(y)} | CM={best_svm['cm']}")
    print(f"  🌲 Melhor RF  Tunado: {best_rf['nome']} | params={best_rf['params']} | F1={best_rf['f1_mean']:.2f}±{best_rf['f1_std']:.2f}% | Acc={best_rf['acc_mean']:.2f}% | Erros={best_rf['erros']}/{len(y)} | CM={best_rf['cm']}")

    # ------------------------------------------------------------------
    # BLOCO 4: Diagnóstico de Distratores vs. Fotos Mais Significativas
    # ------------------------------------------------------------------
    print("\n=== BLOCO 4: DISTRATORES (ATRAPALHAM) vs. FOTOS MAIS SIGNIFICATIVAS ===")
    nomes_cls = {0: "Garrafa", 1: "Banana"}
    distratores = []
    for i, m in enumerate(metas):
        err_svm = bool(best_svm_yp[i] != y[i])
        err_rf = bool(best_rf_yp[i] != y[i])
        if err_svm or err_rf:
            # Margem assinada correta > 0; negativa = erro confiante (distrator forte!)
            sinal = 1.0 if y[i] == 1 else -1.0
            margem_assinada = float(best_svm_mg[i] * sinal)
            distratores.append({
                "filepath": f"{m['classe_pasta']}/{m['nome']}",
                "real": nomes_cls[int(y[i])],
                "err_svm": err_svm,
                "err_rf": err_rf,
                "ambos_erraram": err_svm and err_rf,
                "subclasse": str(subs[i]),
                "origem": str(origens[i]),
                "iou": round(float(m["iou"]), 4),
                "margem_correta": round(margem_assinada, 4),
            })
    distratores.sort(key=lambda d: (not d["ambos_erraram"], d["margem_correta"]))

    ambos = [d for d in distratores if d["ambos_erraram"]]
    iou_baixo = [d for d in distratores if d["iou"] < 0.40]
    print(f"  Total erros SVM={best_svm['erros']} | Erros RF={best_rf['erros']} | Erraram em AMBOS (distratores duros)={len(ambos)} | Com IoU<0.40={len(iou_baixo)}")
    print("\n  Top-15 Distratores (erram em ambos / maior erro de margem):")
    for d in distratores[:15]:
        flag = "AMBOS" if d["ambos_erraram"] else ("SO_SVM" if d["err_svm"] else "SO_RF ")
        motivo = "SEG_FALHA" if d["iou"] < 0.40 else ("OUTLIER_FORTE" if d["margem_correta"] < -0.8 else "FRONTEIRA")
        print(
            f"    - [{flag}] {d['filepath']:32s} | {d['real']:7s} | sub={d['subclasse']:16s} "
            f"| {d['origem']:7s} | IoU={d['iou']:.3f} | mg={d['margem_correta']:+.3f} | {motivo}"
        )

    # Acurácia por subclasse CLIP no melhor SVM
    por_sub = {}
    for s in sorted(set(subs.tolist())):
        msk = subs == s
        por_sub[s] = {
            "n": int(msk.sum()),
            "erros": int(np.sum(best_svm_yp[msk] != y[msk])),
            "acc": round(float(np.mean(best_svm_yp[msk] == y[msk]) * 100), 1),
        }
    print("\n  Acurácia por Subclasse CLIP (Melhor SVM Tunado):")
    for s, v in por_sub.items():
        print(f"    - {s:18s}: n={v['n']:3d} | Acc={v['acc']:5.1f}% ({v['erros']:2d} erros)")

    # Quantifica impacto de remover distratores de segmentação (IoU < 0.25) APENAS do treino de cada fold
    cols_b, tem_hog_b = _cols(tuple(best_svm["exts"]))
    Xb, Xb_aug = X_all[:, cols_b], X_aug_all[:, cols_b]
    ious_arr = np.array(dados["ious"])
    n_iou25 = int(np.sum(ious_arr < 0.25))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_clean_tr = []
    outros_b = list(range(Xb.shape[1] - 324)) if tem_hog_b else list(range(Xb.shape[1]))
    hog_b = list(range(Xb.shape[1] - 324, Xb.shape[1])) if tem_hog_b else []
    for tr, te in cv.split(Xb, y):
        tr_clean = tr[ious_arr[tr] >= 0.25]
        m_aug = np.isin(orig_idx_aug, tr_clean)
        X_tr = np.vstack([Xb[tr_clean], Xb_aug[m_aug]])
        y_tr = np.concatenate([y[tr_clean], y_aug[m_aug]])
        prep = (
            ColumnTransformer([
                ("outros", StandardScaler(), outros_b),
                ("hog_pca", Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=16, random_state=42))]), hog_b),
            ])
            if tem_hog_b
            else StandardScaler()
        )
        clf = Pipeline([("prep", prep), ("svm", SVC(kernel="rbf", C=best_svm["params"]["C"], gamma=best_svm["params"]["gamma"], class_weight="balanced", random_state=42))])
        clf.fit(X_tr, y_tr)
        f1_clean_tr.append(float(f1_score(y[te], clf.predict(Xb[te]), average="macro")))
    print(f"\n  Teste anti-distrator (filtrando {n_iou25} imgs com IoU<0.25 SÓ do treino, teste 100% intacto): F1={np.mean(f1_clean_tr)*100:.2f}±{np.std(f1_clean_tr)*100:.2f}%")

    out_json = RES_DIR / "fine_tuning_geral_v.json"
    out_json.write_text(
        json.dumps(
            {
                "n_imagens": int(len(y)),
                "n_garrafas": int((y == 0).sum()),
                "n_bananas": int((y == 1).sum()),
                "tempo_s": round(time.perf_counter() - t0, 1),
                "melhor_preproc_morf": melhor_b1_nome,
                "bloco1_preproc_morf": res_b1,
                "bloco2_extratores_aug": res_b2,
                "melhor_svm_tunado": best_svm,
                "melhor_rf_tunado": best_rf,
                "por_subclasse_clip": por_sub,
                "distratores": distratores[:30],
                "n_iou_lt_025": n_iou25,
                "f1_filtrando_iou025_no_treino": round(float(np.mean(f1_clean_tr) * 100), 2),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n✅ Relatório completo salvo em {out_json} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
