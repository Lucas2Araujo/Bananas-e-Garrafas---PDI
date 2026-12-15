import csv
from pathlib import Path
import time
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.segmentacao import (
    aplicar_grabcut,
    executar_pipeline_otsu,
    executar_pipeline_unificado,
    redimensionar_proporcional,
)
from src.core.validar_segmentacao import calcular_iou_dice

DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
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
    if "chain_inv" in extratores:
        nomes.extend([f"ChainDiff_{i}" for i in range(8)])
    if "compacidade" in extratores:
        nomes.append("Compacidade")
    if "solidez" in extratores:
        nomes.append("Solidez")
    if "aspect_ratio" in extratores:
        nomes.append("AspectRatio_MinRect")
    if "excentricidade" in extratores:
        nomes.append("Excentricidade")
    if "fourier" in extratores:
        nomes.extend([f"Fourier_{i + 2}" for i in range(12)])
    if "lbp" in extratores:
        nomes.extend([f"LBP_{i}" for i in range(10)])
    if "lbp_roi" in extratores:
        nomes.extend([f"LBP_{i}" for i in range(10)])
    if "hu" in extratores:
        nomes.extend([f"Hu_{i + 1}" for i in range(7)])
    if "hu_inv" in extratores:
        nomes.extend([f"Hu_{i + 1}" for i in range(7)] + ["Compacidade", "Solidez", "AspectRatio_MinRect", "Excentricidade"])
    if "haralick" in extratores:
        nomes.extend(["Har_Contraste", "Har_Homog", "Har_Energia", "Har_Correl"])
    if "hog" in extratores:
        nomes.extend([f"HOG_{i}" for i in range(324)])
    if "gabor" in extratores:
        for freq in ("f010", "f025"):
            for ang in ("0", "45", "90", "135"):
                nomes.extend([f"Gabor_{freq}_{ang}_mean", f"Gabor_{freq}_{ang}_std"])
    return nomes


def grupos_features(extratores=("chain", "lbp")) -> list[str]:
    """Retorna o grupo ('Forma' ou 'Textura') correspondente a cada feature em nomes_features."""
    grupos = []
    if "chain" in extratores:
        grupos.extend(["Forma"] * 19)
    if "forma_inv" in extratores:
        grupos.extend(["Forma"] * 11)
    if "chain_inv" in extratores:
        grupos.extend(["Forma"] * 8)
    if "compacidade" in extratores:
        grupos.extend(["Forma"] * 1)
    if "solidez" in extratores:
        grupos.extend(["Forma"] * 1)
    if "aspect_ratio" in extratores:
        grupos.extend(["Forma"] * 1)
    if "excentricidade" in extratores:
        grupos.extend(["Forma"] * 1)
    if "fourier" in extratores:
        grupos.extend(["Forma"] * 12)
    if "lbp" in extratores:
        grupos.extend(["Textura"] * 10)
    if "lbp_roi" in extratores:
        grupos.extend(["Textura"] * 10)
    if "hu" in extratores:
        grupos.extend(["Forma"] * 7)
    if "hu_inv" in extratores:
        grupos.extend(["Forma"] * 11)
    if "haralick" in extratores:
        grupos.extend(["Textura"] * 4)
    if "hog" in extratores:
        grupos.extend(["Forma"] * 324)
    if "gabor" in extratores:
        grupos.extend(["Textura"] * 16)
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


def _carregar_subclasses_catalog() -> dict[str, str]:
    """Lê a coluna 'subclass' (ou 'subclasse') do dataset/catalog.csv, se disponível."""
    catalog_path = DATASET_DIR / "catalog.csv"
    if not catalog_path.exists():
        return {}
    mapa: dict[str, str] = {}
    try:
        with open(catalog_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fp = (row.get("filepath") or "").strip()
                sub = (row.get("subclass") or row.get("subclasse") or "").strip()
                if fp and sub:
                    mapa[fp] = sub
    except Exception:
        return {}
    return mapa


def gerar_variantes_fotometricas(
    img_bgr: np.ndarray,
    n_variantes: int = 3,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Gera variantes fotométricas (brilho/contraste, gama e ruído gaussiano leve)
    para aumento de dados compatível com PDI clássico (Otsu + Forma + Haralick).
    """
    if n_variantes <= 0:
        return []
    rng = np.random.default_rng(seed)
    variantes: list[np.ndarray] = []

    for _ in range(n_variantes):
        # 1. Brilho e contraste leves (simula variação de iluminação na esteira)
        alpha = float(rng.uniform(0.85, 1.18))
        beta = float(rng.uniform(-18.0, 18.0))
        aug = cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)

        # 2. Correção gama leve (altera resposta de tons médios/escuros no Otsu)
        gamma = float(rng.uniform(0.82, 1.25))
        inv_g = 1.0 / gamma
        lut = np.array([((i / 255.0) ** inv_g) * 255.0 for i in range(256)], dtype=np.uint8)
        aug = cv2.LUT(aug, lut)

        # 3. Ruído gaussiano leve (simula sensor de webcam)
        sigma = float(rng.uniform(3.0, 7.0))
        ruido = rng.normal(0.0, sigma, aug.shape).astype(np.float32)
        aug = np.clip(aug.astype(np.float32) + ruido, 0, 255).astype(np.uint8)
        variantes.append(aug)

    return variantes


def _criar_classificador(tipo_modelo: str = "rf", pca_componentes: int | None = None):
    if tipo_modelo == "svm":
        steps = [("scaler", StandardScaler())]
        if pca_componentes is not None and pca_componentes > 0:
            steps.append(("pca", PCA(n_components=pca_componentes, random_state=42)))
        steps.append(("svm", SVC(kernel="rbf", class_weight="balanced", random_state=42)))
        return Pipeline(steps)
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    if pca_componentes is not None and pca_componentes > 0:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_componentes, random_state=42)),
            ("rf", rf),
        ])
    return rf


def avaliar_modelo_cv(
    X_gt_arr: np.ndarray,
    X_pipe_arr: np.ndarray,
    y_arr: np.ndarray,
    extratores: tuple[str, ...],
    modo_experimento: str = "pipeline_para_pipeline",
    tipo_modelo: str = "rf",
    X_grab_arr: np.ndarray | None = None,
    n_splits: int = 5,
    X_aug_arr: np.ndarray | None = None,
    y_aug_arr: np.ndarray | None = None,
    orig_idx_aug: np.ndarray | None = None,
    k_subclusters: int = 0,
    subclasses_arr: np.ndarray | None = None,
    pca_componentes: int | None = None,
    features_selecionadas: tuple[str, ...] | None = None,
    ious_arr: np.ndarray | None = None,
    filtro_iou_treino: float = 0.0,
) -> dict:
    """
    Avalia RF ou SVM (kernel RBF com StandardScaler dentro do fold) sob Stratified K-Fold CV.
    Garante ausência de data leakage: versões GT, Pipeline e Aumentadas da mesma imagem
    nunca se dividem entre treino e teste.
    Quando k_subclusters >= 2, descobre K sub-clusters por classe via KMeans apenas no treino
    do fold, treina um classificador multiclasse e mapeia a predição de volta para {0, 1}.
    """
    nomes_base = nomes_features(extratores)
    grupos_base = grupos_features(extratores)
    if features_selecionadas:
        idx_map = {n: i for i, n in enumerate(nomes_base)}
        sel_idxs = [idx_map[f] for f in features_selecionadas if f in idx_map]
        if sel_idxs:
            X_gt_arr = X_gt_arr[:, sel_idxs]
            X_pipe_arr = X_pipe_arr[:, sel_idxs]
            if X_grab_arr is not None and len(X_grab_arr) > 0:
                X_grab_arr = X_grab_arr[:, sel_idxs]
            if X_aug_arr is not None and len(X_aug_arr) > 0:
                X_aug_arr = X_aug_arr[:, sel_idxs]
            nomes = [nomes_base[i] for i in sel_idxs]
            grupos = [grupos_base[i] for i in sel_idxs]
        else:
            nomes, grupos = nomes_base, grupos_base
    else:
        nomes, grupos = nomes_base, grupos_base

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.zeros_like(y_arr)
    acc_folds, f1_folds = [], []
    prec_folds, rec_folds = [], []
    rec_gar_folds, rec_ban_folds = [], []
    imps_folds = []

    for train_idx, test_idx in cv.split(X_pipe_arr, y_arr):
        if filtro_iou_treino > 0 and ious_arr is not None:
            tr_ok = train_idx[ious_arr[train_idx] >= filtro_iou_treino]
            if len(tr_ok) >= 20:
                train_idx = tr_ok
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

        # Data Augmentation fotométrico estritamente no fold de treino (zero data leakage)
        sub_tr = subclasses_arr[train_idx] if subclasses_arr is not None else None
        if (
            X_aug_arr is not None
            and y_aug_arr is not None
            and orig_idx_aug is not None
            and len(X_aug_arr) > 0
            and modo_experimento in ("pipeline_para_pipeline", "gt_mais_pipeline_para_pipeline")
        ):
            mask_aug = np.isin(orig_idx_aug, train_idx)
            if np.any(mask_aug):
                X_tr = np.vstack([X_tr, X_aug_arr[mask_aug]])
                y_tr = np.concatenate([y_tr, y_aug_arr[mask_aug]])
                if sub_tr is not None:
                    sub_tr = np.concatenate([sub_tr, subclasses_arr[orig_idx_aug[mask_aug]]])

        clf = _criar_classificador(tipo_modelo, pca_componentes=pca_componentes)

        # Opção A: subclasses semânticas explícitas (ex.: rotuladas via CLIP no catalog.csv)
        if sub_tr is not None and len(np.unique(sub_tr)) > 2:
            # Mapeia cada subclasse única para um ID inteiro e guarda sua classe binária pai
            uniq_subs = sorted(set(sub_tr.tolist()))
            sub_to_id = {s: idx for idx, s in enumerate(uniq_subs)}
            id_to_bin = {}
            for s in uniq_subs:
                id_to_bin[sub_to_id[s]] = int(y_tr[sub_tr == s][0])
            y_tr_sub = np.array([sub_to_id[s] for s in sub_tr], dtype=np.int64)
            clf.fit(X_tr, y_tr_sub)
            preds_sub = clf.predict(X_te)
            preds_fold = np.array([id_to_bin[int(p)] for p in preds_sub], dtype=np.int64)
        # Opção B: sub-clusters automáticos intra-classe via KMeans (sem precisar rotular)
        elif k_subclusters >= 2:
            scaler_k = StandardScaler()
            X_tr_norm = scaler_k.fit_transform(X_tr)
            y_tr_sub = np.zeros_like(y_tr)
            for cls_id in (0, 1):
                idx_c = np.where(y_tr == cls_id)[0]
                if len(idx_c) >= k_subclusters:
                    km = KMeans(n_clusters=k_subclusters, n_init=10, random_state=42)
                    c_labels = km.fit_predict(X_tr_norm[idx_c])
                    y_tr_sub[idx_c] = cls_id * k_subclusters + c_labels
                else:
                    y_tr_sub[idx_c] = cls_id * k_subclusters
            clf.fit(X_tr, y_tr_sub)
            preds_sub = clf.predict(X_te)
            preds_fold = (preds_sub >= k_subclusters).astype(np.int64)
        else:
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
    n_aug: int = 0,
    aug_seed: int = 42,
) -> dict:
    """
    Executa o pipeline configurado sobre todas as imagens rotuladas (com máscara GT).
    Retorna X_gt, X_pipe, X_grab (opcional), X_pipe_aug (opcional), y, IoU/Dice, tempos e metadados.
    """
    X_gt, X_pipe, X_grab, y_list = [], [], [], []
    X_pipe_aug, y_aug_list, orig_idx_aug = [], [], []
    ious, dices, tempos_ms, metadados = [], [], [], []
    mapa_subclasses = _carregar_subclasses_catalog()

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
            rel_fp = f"{sub}/{img_path.name}"
            idx_atual = len(y_list)
            metadados.append({
                "caminho": str(img_path),
                "nome": img_path.name,
                "classe_pasta": sub,
                "classe_id": label,
                "subclasse": mapa_subclasses.get(rel_fp, ""),
                "iou": iou,
                "dice": dice,
            })

            # Extração no espaço de escala correto (256px proporcional nos Pipelines B/C ou raw no Pipeline A)
            img_gt_feat, gt_feat = _preparar_par_gt_para_extracao(img, gt, res["rect_roi"], cfg_pipeline)
            X_gt.append(extrair_vetor_caracteristicas(img_gt_feat, gt_feat, extratores=extratores))
            X_pipe.append(extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=extratores))

            if n_aug > 0:
                rx, ry, rw, rh = res["rect_roi"]
                roi_crop = img[ry : ry + rh, rx : rx + rw]
                # Reduz ROI muito grande (ex.: 4080x3060) antes do ruído gaussiano para manter velocidade
                max_lado_aug = cfg_pipeline.get("resize_max_lado") or 512
                roi_base = redimensionar_proporcional(roi_crop, max_lado=int(max_lado_aug), eh_mascara=False)
                h_b, w_b = roi_base.shape[:2]
                cfg_aug = dict(cfg_pipeline)
                cfg_aug["modo_roi"] = "Sem ROI"
                cfg_aug["rect_roi_forcado"] = (0, 0, w_b, h_b)
                cfg_aug["label_roi_forcado"] = res["label_roi"]
                variantes = gerar_variantes_fotometricas(roi_base, n_variantes=n_aug, seed=aug_seed + idx_atual * 101)
                for img_var in variantes:
                    res_var = executar_pipeline_unificado(img_var, **cfg_aug)
                    X_pipe_aug.append(
                        extrair_vetor_caracteristicas(res_var["roi_bgr_feat"], res_var["mask_feat"], extratores=extratores)
                    )
                    y_aug_list.append(label)
                    orig_idx_aug.append(idx_atual)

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
        "X_pipe_aug": np.vstack(X_pipe_aug).astype(np.float32) if X_pipe_aug else None,
        "y_aug": np.array(y_aug_list, dtype=np.int64) if y_aug_list else None,
        "orig_idx_aug": np.array(orig_idx_aug, dtype=np.int64) if orig_idx_aug else None,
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
    n_aug: int = 0,
    k_subclusters: int = 0,
    usar_subclasses_csv: bool = False,
    features_selecionadas: tuple[str, ...] | None = None,
    filtro_iou_treino: float = 0.0,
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
        n_aug=n_aug,
    )
    if "erro" in dados:
        return dados

    y_arr = dados["y"]
    n_splits = min(5, int(np.bincount(y_arr).min()))
    if n_splits < 2:
        return {"erro": "É necessário ter pelo menos 2 amostras de cada classe."}

    subclasses_arr = None
    if usar_subclasses_csv:
        subs = [m.get("subclasse", "") for m in dados["metadados"]]
        if all(bool(s) for s in subs):
            subclasses_arr = np.array(subs)

    res_cls = avaliar_modelo_cv(
        X_gt_arr=dados["X_gt"],
        X_pipe_arr=dados["X_pipe"],
        y_arr=y_arr,
        extratores=extratores,
        modo_experimento=modo_experimento,
        tipo_modelo=tipo_modelo,
        X_grab_arr=dados["X_grab"],
        n_splits=n_splits,
        X_aug_arr=dados.get("X_pipe_aug"),
        y_aug_arr=dados.get("y_aug"),
        orig_idx_aug=dados.get("orig_idx_aug"),
        k_subclusters=k_subclusters,
        subclasses_arr=subclasses_arr,
        features_selecionadas=features_selecionadas,
        ious_arr=dados.get("ious"),
        filtro_iou_treino=filtro_iou_treino,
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

    nomes_base = nomes_features(extratores)
    if features_selecionadas:
        idx_map = {n: i for i, n in enumerate(nomes_base)}
        sel_idxs = [idx_map[f] for f in features_selecionadas if f in idx_map]
        X_pipe_sel = dados["X_pipe"][:, sel_idxs] if sel_idxs else dados["X_pipe"]
    else:
        X_pipe_sel = dados["X_pipe"]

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
        "X_pipe_sel": X_pipe_sel,
        "y": y_arr,
        "features_selecionadas": features_selecionadas,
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
