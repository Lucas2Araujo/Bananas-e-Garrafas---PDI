from pathlib import Path
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from caracteristicas import extrair_vetor_caracteristicas
from segmentacao import aplicar_grabcut, executar_pipeline_otsu, executar_pipeline_unificado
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
    if "lbp" in extratores:
        nomes.extend([f"LBP_{i}" for i in range(10)])
    if "hu" in extratores:
        nomes.extend([f"Hu_{i + 1}" for i in range(7)])
    if "haralick" in extratores:
        nomes.extend(["Har_Contraste", "Har_Homog", "Har_Energia", "Har_Correl"])
    return nomes


def executar_validacao_pipeline(
    cfg_pipeline: dict,
    extratores=("chain", "lbp"),
    modo_experimento: str = "gt_para_pipeline",  # "gt_para_gt", "gt_para_pipeline", "grabcut_para_pipeline"
) -> dict:
    """
    Avalia o pipeline unificado em todo o dataset rotulado.
    Calcula IoU/Dice médios, Acurácia, F1-macro, Matriz de Confusão e Importância das Features.
    """
    X_gt, X_pipe, X_grab, y_list = [], [], [], []
    ious, dices, metadados = [], [], []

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

            res = executar_pipeline_unificado(img, **cfg_pipeline)
            mask_pipe = res["mask_final"]
            iou, dice = calcular_iou_dice(mask_pipe, gt)
            ious.append(iou)
            dices.append(dice)
            metadados.append({
                "caminho": str(img_path),
                "nome": img_path.name,
                "classe_pasta": sub,
                "iou": iou,
                "dice": dice,
            })

            X_gt.append(extrair_vetor_caracteristicas(img, gt, extratores=extratores))
            X_pipe.append(extrair_vetor_caracteristicas(img, mask_pipe, extratores=extratores))
            if modo_experimento == "grabcut_para_pipeline":
                mask_gc = aplicar_grabcut(img)
                X_grab.append(extrair_vetor_caracteristicas(img, mask_gc, extratores=extratores))
            y_list.append(label)

    if len(y_list) < 5:
        return {"erro": f"Amostras insuficientes ({len(y_list)}). Rotule pelo menos 5 imagens."}

    X_gt_arr = np.vstack(X_gt).astype(np.float32)
    X_pipe_arr = np.vstack(X_pipe).astype(np.float32)
    y_arr = np.array(y_list, dtype=np.int64)

    n_splits = min(5, int(np.bincount(y_arr).min()))
    if n_splits < 2:
        return {"erro": "É necessário ter pelo menos 2 amostras de cada classe."}

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    if modo_experimento == "gt_para_gt":
        X_treino, X_teste = X_gt_arr, X_gt_arr
    elif modo_experimento == "grabcut_para_pipeline":
        X_treino, X_teste = np.vstack(X_grab).astype(np.float32), X_pipe_arr
    else:
        X_treino, X_teste = X_gt_arr, X_pipe_arr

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
        y_pred[test_idx] = clf_fold.predict(X_teste[test_idx])

    clf_final = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    clf_final.fit(X_treino, y_arr)

    acc = float(accuracy_score(y_arr, y_pred))
    f1 = float(f1_score(y_arr, y_pred, average="macro"))
    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    nomes = nomes_features(extratores)
    importancias = sorted(
        zip(nomes, clf_final.feature_importances_.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )

    nomes_cls = {0: "Garrafa", 1: "Banana"}
    erros = []
    for meta, yt, yp in zip(metadados, y_arr.tolist(), y_pred.tolist()):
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
        "iou_medio": float(np.mean(ious)),
        "dice_medio": float(np.mean(dices)),
        "acuracia": acc,
        "f1_macro": f1,
        "matriz_confusao": cm,
        "importancias": importancias,
        "erros": erros,
        "modo_experimento": modo_experimento,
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
