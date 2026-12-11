from pathlib import Path
import time
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from caracteristicas import extrair_vetor_caracteristicas
from segmentacao import (
    aplicar_grabcut,
    executar_pipeline_otsu,
    executar_pipeline_unificado,
    redimensionar_proporcional,
)
from validar_segmentacao import calcular_iou_dice

DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
CLASSES = [("reciclavel", 0), ("organico", 1)]  # 0 = Garrafa, 1 = Banana
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def nomes_features(extratores=("chain", "lbp")) -> list[str]:
    """Retorna nomes exatos na mesma ordem de extrair_vetor_caracteristicas."""
    nomes = []
    if "chain" in extratores:
        nomes.extend([f"ChainDir_{i}" for i in range(8)])
        nomes.extend([f"ChainDiff_{i}" for i in range(8)])
        nomes.extend(["Perimetro", "Razao_PA", "Compacidade"])
    if "forma_inv" in extratores:
        nomes.extend([f"ChainDiff_{i}" for i in range(8)])
        nomes.extend(["Compacidade", "Solidez", "AspectRatio_MinRect"])
    if "lbp" in extratores:
        nomes.extend([f"LBP_{i}" for i in range(10)])
    if "lbp_roi" in extratores:
        nomes.extend([f"LBP_{i}" for i in range(10)])
    if "hu" in extratores:
        nomes.extend([f"Hu_{i + 1}" for i in range(7)])
    if "haralick" in extratores:
        nomes.extend(["Har_Contraste", "Har_Homog", "Har_Energia", "Har_Correl"])
    return nomes


def grupos_features(extratores=("chain", "lbp")) -> list[str]:
    """Retorna o grupo ('Forma' ou 'Textura') correspondente a cada feature em nomes_features."""
    grupos = []
    if "chain" in extratores:
        grupos.extend(["Forma"] * 19)
    if "forma_inv" in extratores:
        grupos.extend(["Forma"] * 11)
    if "lbp" in extratores:
        grupos.extend(["Textura"] * 10)
    if "lbp_roi" in extratores:
        grupos.extend(["Textura"] * 10)
    if "hu" in extratores:
        grupos.extend(["Forma"] * 7)
    if "haralick" in extratores:
        grupos.extend(["Textura"] * 4)
    return grupos


def _preparar_par_gt_para_extracao(img_bgr, gt_mask, rect_roi, cfg_pipeline):
    """
    Alinha a imagem e a máscara GT ao mesmo espaço de escala do pipeline avaliado.
    Se o pipeline usa resize proporcional (256px na ROI), recorta a ROI e aplica o mesmo resize.
    """
    resize_pos = cfg_pipeline.get("resize_pos", "nenhum")
    resize_max = cfg_pipeline.get("resize_max_lado", None)
    if not (resize_max is not None and int(resize_max) > 0 and resize_pos in ("antes_seg", "apos_morf")):
        return img_bgr, gt_mask

    h_img, w_img = img_bgr.shape[:2]
    x, y, rw, rh = rect_roi
    gt_crop = gt_mask[y : y + rh, x : x + rw]
    img_crop = img_bgr[y : y + rh, x : x + rw]

    # Fallback se a ROI detectada perdeu completamente o objeto do GT
    if not np.any(gt_crop > 0):
        ys, xs = np.where(gt_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            pad_x = int((x2 - x1) * 0.1)
            pad_y = int((y2 - y1) * 0.1)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w_img, x2 + pad_x)
            y2 = min(h_img, y2 + pad_y)
            img_crop = img_bgr[y1:y2, x1:x2]
            gt_crop = gt_mask[y1:y2, x1:x2]

    img_res = redimensionar_proporcional(img_crop, max_lado=resize_max, eh_mascara=False)
    gt_res = redimensionar_proporcional(gt_crop, max_lado=resize_max, eh_mascara=True)
    return img_res, gt_res


def _criar_classificador(tipo_modelo: str = "rf"):
    if tipo_modelo == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42)),
        ])
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )


def avaliar_modelo_cv(
    X_gt_arr: np.ndarray,
    X_pipe_arr: np.ndarray,
    y_arr: np.ndarray,
    extratores: tuple[str, ...],
    modo_experimento: str = "pipeline_para_pipeline",
    tipo_modelo: str = "rf",
    X_grab_arr: np.ndarray | None = None,
    n_splits: int = 5,
) -> dict:
    """
    Avalia RF ou SVM (kernel RBF com StandardScaler dentro do fold) sob Stratified K-Fold CV.
    Garante ausência de data leakage: versões GT e Pipeline da mesma imagem nunca se dividem entre treino e teste.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y_arr)
    acc_folds, f1_folds = [], []
    prec_folds, rec_folds = [], []
    rec_gar_folds, rec_ban_folds = [], []
    imps_folds = []

    for train_idx, test_idx in cv.split(X_pipe_arr, y_arr):
        if modo_experimento == "gt_para_gt":
            X_tr, y_tr = X_gt_arr[train_idx], y_arr[train_idx]
            X_te = X_gt_arr[test_idx]
        elif modo_experimento == "gt_para_pipeline":
            X_tr, y_tr = X_gt_arr[train_idx], y_arr[train_idx]
            X_te = X_pipe_arr[test_idx]
        elif modo_experimento == "gt_mais_pipeline_para_pipeline":
            X_tr = np.vstack([X_gt_arr[train_idx], X_pipe_arr[train_idx]])
            y_tr = np.concatenate([y_arr[train_idx], y_arr[train_idx]])
            X_te = X_pipe_arr[test_idx]
        elif modo_experimento == "grabcut_para_pipeline" and X_grab_arr is not None:
            X_tr, y_tr = X_grab_arr[train_idx], y_arr[train_idx]
            X_te = X_pipe_arr[test_idx]
        else:  # "pipeline_para_pipeline"
            X_tr, y_tr = X_pipe_arr[train_idx], y_arr[train_idx]
            X_te = X_pipe_arr[test_idx]

        clf = _criar_classificador(tipo_modelo)
        clf.fit(X_tr, y_tr)
        preds_fold = clf.predict(X_te)
        y_pred[test_idx] = preds_fold

        yt_f = y_arr[test_idx]
        acc_folds.append(float(accuracy_score(yt_f, preds_fold)))
        f1_folds.append(float(f1_score(yt_f, preds_fold, average="macro", zero_division=0)))
        prec_folds.append(float(precision_score(yt_f, preds_fold, average="macro", zero_division=0)))
        rec_folds.append(float(recall_score(yt_f, preds_fold, average="macro", zero_division=0)))
        rec_por_cls = recall_score(yt_f, preds_fold, labels=[0, 1], average=None, zero_division=0)
        rec_gar_folds.append(float(rec_por_cls[0]))
        rec_ban_folds.append(float(rec_por_cls[1]))
        if tipo_modelo == "rf" and hasattr(clf, "feature_importances_"):
            imps_folds.append(clf.feature_importances_)

    acc_global = float(accuracy_score(y_arr, y_pred))
    f1_global = float(f1_score(y_arr, y_pred, average="macro", zero_division=0))
    prec_global = float(precision_score(y_arr, y_pred, average="macro", zero_division=0))
    rec_global = float(recall_score(y_arr, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])

    nomes = nomes_features(extratores)
    grupos = grupos_features(extratores)
    importancias = []
    peso_forma = 0.0
    peso_textura = 0.0

    if imps_folds:
        imp_media = np.mean(imps_folds, axis=0)
        for nome, grp, val in zip(nomes, grupos, imp_media.tolist()):
            if grp == "Forma":
                peso_forma += val
            else:
                peso_textura += val
        importancias = sorted(
            zip(nomes, imp_media.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )

    return {
        "tipo_modelo": tipo_modelo,
        "acuracia": acc_global,
        "acc_mean": float(np.mean(acc_folds)),
        "acc_std": float(np.std(acc_folds)),
        "f1_macro": f1_global,
        "f1_mean": float(np.mean(f1_folds)),
        "f1_std": float(np.std(f1_folds)),
        "prec_macro": prec_global,
        "prec_mean": float(np.mean(prec_folds)),
        "prec_std": float(np.std(prec_folds)),
        "rec_macro": rec_global,
        "rec_mean": float(np.mean(rec_folds)),
        "rec_std": float(np.std(rec_folds)),
        "rec_gar_mean": float(np.mean(rec_gar_folds)),
        "rec_gar_std": float(np.std(rec_gar_folds)),
        "rec_ban_mean": float(np.mean(rec_ban_folds)),
        "rec_ban_std": float(np.std(rec_ban_folds)),
        "acc_folds": acc_folds,
        "f1_folds": f1_folds,
        "rec_folds": rec_folds,
        "matriz_confusao": cm,
        "y_pred": y_pred,
        "importancias": importancias,
        "peso_forma": float(peso_forma),
        "peso_textura": float(peso_textura),
    }


def extrair_dataset_pipeline(
    cfg_pipeline: dict,
    extratores=("chain", "lbp"),
    incluir_grabcut: bool = False,
    roi_cache: dict | None = None,
) -> dict:
    """
    Executa o pipeline configurado sobre todas as imagens rotuladas (com máscara GT).
    Retorna X_gt, X_pipe, X_grab (opcional), y, IoU/Dice, tempos e metadados.
    """
    X_gt, X_pipe, X_grab, y_list = [], [], [], []
    ious, dices, tempos_ms, metadados = [], [], [], []

    for sub, label in CLASSES:
        img_dir = DATASET_DIR / sub
        mask_dir = DATASET_DIR / "masks" / sub
        if not img_dir.exists() or not mask_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            gt_path = mask_dir / f"{img_path.stem}.png"
            if not gt_path.exists():
                continue

            img = cv2.imread(str(img_path))
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if img is None or gt is None:
                continue

            chave_cache = f"{img_path}|{cfg_pipeline.get('modo_roi')}|{cfg_pipeline.get('padding_roi', 10)}"
            cfg_exec = dict(cfg_pipeline)
            if roi_cache is not None and chave_cache in roi_cache:
                rect_c, label_c = roi_cache[chave_cache]
                cfg_exec["rect_roi_forcado"] = rect_c
                cfg_exec["label_roi_forcado"] = label_c

            t0 = time.perf_counter()
            res = executar_pipeline_unificado(img, **cfg_exec)
            t1 = time.perf_counter()

            if roi_cache is not None and chave_cache not in roi_cache:
                roi_cache[chave_cache] = (res["rect_roi"], res["label_roi"])

            mask_pipe_full = res["mask_final"]
            iou, dice = calcular_iou_dice(mask_pipe_full, gt)
            ious.append(iou)
            dices.append(dice)
            tempos_ms.append((t1 - t0) * 1000.0)
            metadados.append({
                "caminho": str(img_path),
                "nome": img_path.name,
                "classe_pasta": sub,
                "classe_id": label,
                "subclasse": "",
                "iou": iou,
                "dice": dice,
            })

            # Extração no espaço de escala correto (256px proporcional nos Pipelines B/C ou raw no Pipeline A)
            img_gt_feat, gt_feat = _preparar_par_gt_para_extracao(img, gt, res["rect_roi"], cfg_pipeline)
            X_gt.append(extrair_vetor_caracteristicas(img_gt_feat, gt_feat, extratores=extratores))
            X_pipe.append(extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=extratores))

            if incluir_grabcut:
                mask_gc = aplicar_grabcut(img, rect_xywh=res["rect_roi"] if cfg_pipeline.get("modo_roi") != "Sem ROI" else None)
                img_gc_feat, gc_feat = _preparar_par_gt_para_extracao(img, mask_gc, res["rect_roi"], cfg_pipeline)
                X_grab.append(extrair_vetor_caracteristicas(img_gc_feat, gc_feat, extratores=extratores))

            y_list.append(label)

    if len(y_list) < 5:
        return {"erro": f"Amostras insuficientes ({len(y_list)}). Rotule pelo menos 5 imagens."}

    return {
        "X_gt": np.vstack(X_gt).astype(np.float32),
        "X_pipe": np.vstack(X_pipe).astype(np.float32),
        "X_grab": np.vstack(X_grab).astype(np.float32) if incluir_grabcut and X_grab else None,
        "y": np.array(y_list, dtype=np.int64),
        "ious": ious,
        "dices": dices,
        "tempos_ms": tempos_ms,
        "metadados": metadados,
    }


def executar_validacao_pipeline(
    cfg_pipeline: dict,
    extratores=("chain", "lbp"),
    modo_experimento: str = "gt_para_pipeline",
    tipo_modelo: str = "rf",
    roi_cache: dict | None = None,
) -> dict:
    """
    Avalia o pipeline unificado em todo o dataset rotulado.
    Calcula IoU/Dice médios, Acurácia (média ± dp), F1-macro (média ± dp), Matriz de Confusão e Importância das Features.
    """
    dados = extrair_dataset_pipeline(
        cfg_pipeline=cfg_pipeline,
        extratores=extratores,
        incluir_grabcut=(modo_experimento == "grabcut_para_pipeline"),
        roi_cache=roi_cache,
    )
    if "erro" in dados:
        return dados

    y_arr = dados["y"]
    n_splits = min(5, int(np.bincount(y_arr).min()))
    if n_splits < 2:
        return {"erro": "É necessário ter pelo menos 2 amostras de cada classe."}

    res_cls = avaliar_modelo_cv(
        X_gt_arr=dados["X_gt"],
        X_pipe_arr=dados["X_pipe"],
        y_arr=y_arr,
        extratores=extratores,
        modo_experimento=modo_experimento,
        tipo_modelo=tipo_modelo,
        X_grab_arr=dados["X_grab"],
        n_splits=n_splits,
    )

    nomes_cls = {0: "Garrafa", 1: "Banana"}
    erros = []
    for meta, yt, yp in zip(dados["metadados"], y_arr.tolist(), res_cls["y_pred"].tolist()):
        if yt != yp:
            erros.append({
                "caminho": meta["caminho"],
                "nome": meta["nome"],
                "real": nomes_cls[yt],
                "predito": nomes_cls[yp],
                "iou": meta["iou"],
                "dice": meta["dice"],
            })
    erros.sort(key=lambda e: e["iou"])

    return {
        "n_amostras": len(y_arr),
        "n_garrafas": int((y_arr == 0).sum()),
        "n_bananas": int((y_arr == 1).sum()),
        "iou_medio": float(np.mean(dados["ious"])),
        "dice_medio": float(np.mean(dados["dices"])),
        "tempo_medio_ms": float(np.mean(dados["tempos_ms"])),
        "acuracia": res_cls["acuracia"],
        "acc_mean": res_cls["acc_mean"],
        "acc_std": res_cls["acc_std"],
        "f1_macro": res_cls["f1_macro"],
        "f1_mean": res_cls["f1_mean"],
        "f1_std": res_cls["f1_std"],
        "prec_macro": res_cls["prec_macro"],
        "prec_mean": res_cls["prec_mean"],
        "prec_std": res_cls["prec_std"],
        "rec_macro": res_cls["rec_macro"],
        "rec_mean": res_cls["rec_mean"],
        "rec_std": res_cls["rec_std"],
        "rec_gar_mean": res_cls["rec_gar_mean"],
        "rec_gar_std": res_cls["rec_gar_std"],
        "rec_ban_mean": res_cls["rec_ban_mean"],
        "rec_ban_std": res_cls["rec_ban_std"],
        "matriz_confusao": res_cls["matriz_confusao"],
        "importancias": res_cls["importancias"],
        "peso_forma": res_cls["peso_forma"],
        "peso_textura": res_cls["peso_textura"],
        "erros": erros,
        "modo_experimento": modo_experimento,
        "tipo_modelo": tipo_modelo,
    }


def executar_validacao_completa(
    canal: str = "GRAY",
    gamma: float = 1.0,
    gauss_ksize: int = 5,
    inverter_otsu: bool = True,
    morfologia: str = "Fechamento",
    morf_ksize: int = 5,
    extratores=("chain", "lbp"),
    segmentador: str = "Otsu",
    modo_validacao: str = "otsu",  # "gt", "otsu" ou "grabcut_treino"
) -> dict:
    """
    Avalia segmentação (IoU/Dice) e classificação (Acurácia, F1, Matriz de Confusão, Importância)
    comparando máscaras GT com o pipeline Otsu+Morfologia.
    """
    X_gt, X_otsu, X_grab, y_list = [], [], [], []
    ious, dices = [], []

    for sub, label in CLASSES:
        img_dir = DATASET_DIR / sub
        mask_dir = DATASET_DIR / "masks" / sub
        if not img_dir.exists() or not mask_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            gt_path = mask_dir / f"{img_path.stem}.png"
            if not gt_path.exists():
                continue

            img = cv2.imread(str(img_path))
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if img is None or gt is None:
                continue

            pipe = executar_pipeline_otsu(
                img,
                canal=canal,
                gamma=gamma,
                gauss_ksize=gauss_ksize,
                inverter_otsu=inverter_otsu,
                morfologia=morfologia,
                morf_ksize=morf_ksize,
            )
            mask_otsu = pipe["mask_final"]
            mask_grab = aplicar_grabcut(img) if (segmentador == "GrabCut" or modo_validacao == "grabcut_treino") else None
            mask_pred = mask_grab if segmentador == "GrabCut" else mask_otsu

            iou, dice = calcular_iou_dice(mask_pred, gt)
            ious.append(iou)
            dices.append(dice)

            X_gt.append(extrair_vetor_caracteristicas(img, gt, extratores=extratores))
            X_otsu.append(extrair_vetor_caracteristicas(img, mask_otsu, extratores=extratores))
            if mask_grab is not None:
                X_grab.append(extrair_vetor_caracteristicas(img, mask_grab, extratores=extratores))
            y_list.append(label)

    if len(y_list) < 5:
        return {"erro": f"Amostras insuficientes ({len(y_list)}). Rotule pelo menos 5 imagens."}

    X_gt_arr = np.vstack(X_gt).astype(np.float32)
    X_otsu_arr = np.vstack(X_otsu).astype(np.float32)
    y_arr = np.array(y_list, dtype=np.int64)

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )

    n_splits = min(5, int(np.bincount(y_arr).min()))
    if n_splits < 2:
        return {"erro": "É necessário ter pelo menos 2 amostras de cada classe."}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    if modo_validacao in ("otsu", "grabcut_treino"):
        X_treino = np.vstack(X_grab).astype(np.float32) if modo_validacao == "grabcut_treino" else X_gt_arr
        y_pred = np.zeros_like(y_arr)
        for train_idx, test_idx in cv.split(X_treino, y_arr):
            clf_fold = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )
            clf_fold.fit(X_treino[train_idx], y_arr[train_idx])
            y_pred[test_idx] = clf_fold.predict(X_otsu_arr[test_idx])
    else:
        y_pred = cross_val_predict(clf, X_gt_arr, y_arr, cv=cv)

    clf.fit(X_gt_arr, y_arr)
    acc = float(accuracy_score(y_arr, y_pred))
    f1 = float(f1_score(y_arr, y_pred, average="macro"))
    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])

    nomes = nomes_features(extratores)
    importancias = sorted(
        zip(nomes, clf.feature_importances_.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "n_amostras": len(y_arr),
        "iou_medio": float(np.mean(ious)),
        "dice_medio": float(np.mean(dices)),
        "acuracia": acc,
        "f1_macro": f1,
        "matriz_confusao": cm,
        "importancias": importancias,
        "modo_validacao": modo_validacao,
    }
