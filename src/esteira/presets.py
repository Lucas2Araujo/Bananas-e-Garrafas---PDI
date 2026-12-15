"""Presets oficiais (4 Sabores: 2 Campeões + 2 Clássicos) e utilitários de carga/treino para a Esteira PDI."""

import pickle
import sys
from pathlib import Path
import numpy as np

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    RAIZ = Path(sys._MEIPASS)
else:
    RAIZ = Path(__file__).resolve().parents[2]
MODELO_PADRAO = RAIZ / "dataset" / "modelo_pdi.pkl"
MODELOS_DEMO_DIR = RAIZ / "dataset" / "modelos_demo"


def _cfg_canal_v(
    filtro: str = "Mediana",
    gamma: float = 1.5,
    resize_max_lado: int = 256,
    morf_ksize: int = 5,
) -> dict:
    return {
        "modo_roi": "YOLO + Fallback PDI",
        "padding_roi": 10,
        "canal": "V",
        "gamma": gamma,
        "filtro": filtro,
        "filtro_ksize": 5,
        "ordem_preproc": "filtro_gamma",
        "metodo_seg": "Otsu",
        "orientacao": "Auto (Bordas)",
        "morfologia": "Fechamento",
        "morf_ksize": morf_ksize,
        "region_filling": True,
        "resize_max_lado": resize_max_lado,
        "resize_pos": "antes_seg",
    }


# Sabores Oficiais (Enxuto 13d como padrão + 2 Campeões + 2 Clássicos + Estável 6d) no padrão Canal V (HSV) + Otsu
PRESETS_DEMO: dict[str, dict] = {
    "enxuto_13d_svm": {
        "titulo": "🏆 Enxuto 13d — Canal V (512px, 5×5) + Forma + LBP + Hu + GLCM (SVM)",
        "categoria": "Enxuto",
        "tipo_modelo": "svm",
        "extratores": ("solidez", "compacidade", "chain_inv", "haralick", "lbp_roi", "hu"),
        "features_selecionadas": (
            "Solidez", "Har_Correl", "ChainDiff_2", "ChainDiff_1", "ChainDiff_0",
            "Compacidade", "LBP_2", "Hu_4", "Har_Contraste", "ChainDiff_7",
            "Hu_5", "LBP_6", "Hu_1",
        ),
        "hog_pca_n": None,
        "svm_C": 1.0,
        "svm_gamma": "scale",
        "n_aug": 3,
        "filtro_iou_treino": 0.25,
        "cfg": _cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=512, morf_ksize=5),
    },
    "campeao_completo_svm": {
        "titulo": "🏆 Campeão 1 — Canal V + Completo + HOG_PCA16 (SVM)",
        "categoria": "Campeão",
        "tipo_modelo": "svm",
        "extratores": ("haralick", "gabor", "lbp_roi", "solidez", "compacidade", "aspect_ratio", "chain_inv", "hu", "hog"),
        "hog_pca_n": 16,
        "svm_C": 1.0,
        "svm_gamma": 0.01,
        "n_aug": 3,
        "filtro_iou_treino": 0.25,
        "cfg": _cfg_canal_v(filtro="Mediana", gamma=1.5),
    },
    "campeao_enxuto_svm": {
        "titulo": "🥈 Campeão 2 — Canal V (γ=2.0) + Forma + GLCM + Gabor (SVM)",
        "categoria": "Campeão",
        "tipo_modelo": "svm",
        "extratores": ("solidez", "compacidade", "aspect_ratio", "chain_inv", "haralick", "gabor"),
        "hog_pca_n": None,
        "svm_C": 1.0,
        "svm_gamma": "scale",
        "n_aug": 3,
        "filtro_iou_treino": 0.25,
        "cfg": _cfg_canal_v(filtro="Mediana", gamma=2.0),
    },
    "classico_glcm_hu_svm": {
        "titulo": "📐 Clássico 1 — Canal V (γ=2.0) + GLCM + Hu + Forma (SVM)",
        "categoria": "Clássico",
        "tipo_modelo": "svm",
        "extratores": ("haralick", "hu", "solidez", "compacidade", "aspect_ratio", "chain_inv"),
        "hog_pca_n": None,
        "svm_C": 1.0,
        "svm_gamma": "scale",
        "n_aug": 3,
        "filtro_iou_treino": 0.25,
        "cfg": _cfg_canal_v(filtro="Mediana", gamma=2.0),
    },
    "classico_forma_lbp_rf": {
        "titulo": "🔬 Clássico 2 — Canal V (γ=2.0) + Forma + LBP (Random Forest)",
        "categoria": "Clássico",
        "tipo_modelo": "rf",
        "extratores": ("solidez", "compacidade", "aspect_ratio", "chain_inv", "lbp_roi"),
        "hog_pca_n": None,
        "n_aug": 3,
        "filtro_iou_treino": 0.25,
        "cfg": _cfg_canal_v(filtro="Gaussiano", gamma=2.0),
    },
    "estavel_6d_svm": {
        "titulo": "⚡ Estável 6d — Canal V (256px, 7×7) + Forma + Chain + GLCM (SVM)",
        "categoria": "Enxuto",
        "tipo_modelo": "svm",
        "extratores": ("solidez", "compacidade", "chain_inv", "haralick"),
        "features_selecionadas": (
            "Solidez", "Har_Correl", "ChainDiff_0", "ChainDiff_1", "ChainDiff_2", "Compacidade",
        ),
        "hog_pca_n": None,
        "svm_C": 1.0,
        "svm_gamma": "scale",
        "n_aug": 3,
        "filtro_iou_treino": 0.25,
        "cfg": _cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=256, morf_ksize=7),
    },
}


def _construir_preprocessador(
    extratores: tuple[str, ...],
    hog_pca_n: int | None,
    features_selecionadas: tuple[str, ...] | None = None,
):
    """Monta StandardScaler ou ColumnTransformer (com seleção de features ou PCA no HOG)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from src.core.validacao_metricas import nomes_features

    nomes = nomes_features(extratores)
    if features_selecionadas:
        idx_map = {n: i for i, n in enumerate(nomes)}
        sel_idxs = [idx_map[f] for f in features_selecionadas]
        return ColumnTransformer([("sel", StandardScaler(), sel_idxs)])

    hog_idxs = [i for i, n in enumerate(nomes) if n.startswith("HOG_")]
    if hog_pca_n is not None and hog_idxs:
        outros = [i for i in range(len(nomes)) if i not in set(hog_idxs)]
        transformers = []
        if outros:
            transformers.append(("outros", StandardScaler(), outros))
        transformers.append((
            "hog_pca",
            Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=hog_pca_n, random_state=42))]),
            hog_idxs,
        ))
        return ColumnTransformer(transformers)
    return StandardScaler()


def carregar_modelo(caminho: Path) -> tuple[object, tuple[str, ...], dict]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {caminho}. Rode '.venv/bin/python src/demo_esteira.py --treinar-presets'."
        )
    with open(caminho, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "modelo" in obj:
        return obj["modelo"], tuple(obj.get("extratores", ("forma_inv", "haralick"))), obj.get("cfg", {})
    return obj, ("forma_inv", "lbp_roi"), {}


def treinar_presets_demo(progresso_cb=None, chaves: tuple[str, ...] | None = None) -> dict[str, dict]:
    """Treina e salva modelos oficiais em dataset/modelos_demo/*.pkl (sem apagar existentes)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.svm import SVC
    from src.core.validacao_metricas import extrair_dataset_pipeline

    MODELOS_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    alvo = {k: PRESETS_DEMO[k] for k in chaves} if chaves else PRESETS_DEMO

    roi_cache: dict = {}
    resumo: dict[str, dict] = {}
    total = len(alvo)

    for idx, (chave, spec) in enumerate(alvo.items(), 1):
        if progresso_cb:
            progresso_cb(f"[{idx}/{total}] Treinando {spec['titulo']}...")
        n_aug = int(spec.get("n_aug", 0))
        filtro_iou = float(spec.get("filtro_iou_treino", 0.0))
        dados = extrair_dataset_pipeline(
            spec["cfg"], extratores=spec["extratores"], roi_cache=roi_cache, n_aug=n_aug, aug_seed=42
        )
        if "erro" in dados:
            raise RuntimeError(dados["erro"])

        X_pipe, y_arr = dados["X_pipe"], dados["y"]
        X_aug = dados.get("X_pipe_aug")
        y_aug = dados.get("y_aug")
        orig_idx_aug = dados.get("orig_idx_aug")
        ious = np.array(dados["ious"], dtype=np.float32)
        hog_pca_n = spec.get("hog_pca_n")
        feats_sel = spec.get("features_selecionadas")

        def _criar_clf(calibrado: bool = False):
            prep = _construir_preprocessador(spec["extratores"], hog_pca_n, feats_sel)
            if spec["tipo_modelo"] == "svm":
                svc = SVC(
                    kernel="rbf",
                    C=float(spec.get("svm_C", 1.0)),
                    gamma=spec.get("svm_gamma", "scale"),
                    class_weight="balanced",
                    random_state=42,
                )
                est = CalibratedClassifierCV(svc, cv=5) if calibrado else svc
                return Pipeline([("prep", prep), ("svm", est)])
            rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            return Pipeline([("prep", prep), ("rf", rf)]) if hog_pca_n else rf

        # Validação honesta Stratified 5-Fold CV (filtro IoU e Aug aplicados SÓ no treino de cada fold)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accs, f1s = [], []
        for tr, te in cv.split(X_pipe, y_arr):
            tr_ok = tr[ious[tr] >= filtro_iou] if filtro_iou > 0 else tr
            X_tr, y_tr = X_pipe[tr_ok], y_arr[tr_ok]
            if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
                m = np.isin(orig_idx_aug, tr_ok)
                if np.any(m):
                    X_tr = np.vstack([X_tr, X_aug[m]])
                    y_tr = np.concatenate([y_tr, y_aug[m]])
            clf_fold = _criar_clf(calibrado=False)
            clf_fold.fit(X_tr, y_tr)
            p = clf_fold.predict(X_pipe[te])
            accs.append(float(accuracy_score(y_arr[te], p)))
            f1s.append(float(f1_score(y_arr[te], p, average="macro", zero_division=0)))

        # Treino final completo (filtrando IoU crítico + Augmentation fotométrico)
        all_ok = np.where(ious >= filtro_iou)[0] if filtro_iou > 0 else np.arange(len(y_arr))
        X_final, y_final = X_pipe[all_ok], y_arr[all_ok]
        if X_aug is not None and y_aug is not None and orig_idx_aug is not None:
            m_all = np.isin(orig_idx_aug, all_ok)
            if np.any(m_all):
                X_final = np.vstack([X_final, X_aug[m_all]])
                y_final = np.concatenate([y_final, y_aug[m_all]])

        clf_final = _criar_clf(calibrado=True)
        clf_final.fit(X_final, y_final)

        from src.core.validacao_metricas import nomes_features
        from src.ui.renderizadores import construir_dados_pca_svm

        pca_viz = construir_dados_pca_svm(
            X_pipe,
            y_arr,
            features_selecionadas=feats_sel,
            nomes_todos=nomes_features(spec["extratores"]),
        )

        pacote = {
            "chave": chave,
            "titulo": spec["titulo"],
            "categoria": spec.get("categoria", ""),
            "modelo": clf_final,
            "tipo_modelo": spec["tipo_modelo"],
            "extratores": spec["extratores"],
            "features_selecionadas": spec.get("features_selecionadas"),
            "cfg": spec["cfg"],
            "pca_viz": pca_viz,
            "acc_mean": round(float(np.mean(accs) * 100.0), 2),
            "acc_std": round(float(np.std(accs) * 100.0), 2),
            "f1_mean": round(float(np.mean(f1s) * 100.0), 2),
            "f1_std": round(float(np.std(f1s) * 100.0), 2),
            "iou_medio": round(float(np.mean(ious)), 4),
            "n_amostras": int(len(y_arr)),
            "n_treino_final": int(len(y_final)),
        }
        caminho = MODELOS_DEMO_DIR / f"{chave}.pkl"
        with open(caminho, "wb") as f:
            pickle.dump(pacote, f)
        if chave == "enxuto_13d_svm":
            with open(MODELO_PADRAO, "wb") as f:
                pickle.dump(pacote, f)
        resumo[chave] = {k: v for k, v in pacote.items() if k not in ("modelo", "pca_viz")}
    return resumo
