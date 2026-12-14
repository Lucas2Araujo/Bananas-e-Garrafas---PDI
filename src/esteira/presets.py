"""Presets de modelos pré-treinados e utilitários de carga/treino para a Esteira PDI."""

import pickle
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
MODELO_PADRAO = RAIZ / "dataset" / "modelo_pdi.pkl"
MODELOS_DEMO_DIR = RAIZ / "dataset" / "modelos_demo"

PRESETS_DEMO: dict[str, dict] = {
    "v_forma_glcm_gabor_svm": {
        "titulo": "🏆 Novo Campeão — Canal V + Forma_Inv + GLCM + Gabor (SVM)",
        "tipo_modelo": "svm",
        "extratores": ("forma_inv", "haralick", "gabor"),
        "cfg": {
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
        },
    },
    "forma_glcm_svm": {
        "titulo": "🥈 Campeão Clássico — Canal V + Forma_Inv + GLCM (SVM)",
        "tipo_modelo": "svm",
        "extratores": ("forma_inv", "haralick"),
        "cfg": {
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
        },
    },
    "forma_glcm_rf": {
        "titulo": "🥈 Campeão 2 — Forma_Inv + GLCM (Random Forest)",
        "tipo_modelo": "rf",
        "extratores": ("forma_inv", "haralick"),
        "cfg": {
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
    },
    "forma_lbp_svm": {
        "titulo": "🔬 Escolha Inicial — Forma_Inv + LBP (SVM)",
        "tipo_modelo": "svm",
        "extratores": ("forma_inv", "lbp_roi"),
        "cfg": {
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
    },
    "forma_lbp_rf": {
        "titulo": "🔬 Escolha Inicial — Forma_Inv + LBP (Random Forest)",
        "tipo_modelo": "rf",
        "extratores": ("forma_inv", "lbp_roi"),
        "cfg": {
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
    },
}


def carregar_modelo(caminho: Path) -> tuple[object, tuple[str, ...], dict]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {caminho}. Rode 'python3 src/experimentos/ablativo_extratores.py' ou treine pelo Estúdio PDI."
        )
    with open(caminho, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "modelo" in obj:
        return obj["modelo"], tuple(obj.get("extratores", ("forma_inv", "haralick"))), obj.get("cfg", {})
    return obj, ("forma_inv", "lbp_roi"), {}


def treinar_presets_demo(progresso_cb=None) -> dict[str, dict]:
    """Treina e salva os modelos de demonstração em dataset/modelos_demo/*.pkl."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from src.core.validacao_metricas import _criar_classificador, avaliar_modelo_cv, extrair_dataset_pipeline

    MODELOS_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    roi_cache: dict = {}
    resumo: dict[str, dict] = {}
    total = len(PRESETS_DEMO)

    for idx, (chave, spec) in enumerate(PRESETS_DEMO.items(), 1):
        if progresso_cb:
            progresso_cb(f"[{idx}/{total}] Treinando {spec['titulo']}...")
        dados = extrair_dataset_pipeline(spec["cfg"], extratores=spec["extratores"], roi_cache=roi_cache)
        if "erro" in dados:
            raise RuntimeError(dados["erro"])
        X_pipe, y_arr = dados["X_pipe"], dados["y"]
        cv_res = avaliar_modelo_cv(
            dados["X_gt"], X_pipe, y_arr, spec["extratores"],
            modo_experimento="pipeline_para_pipeline", tipo_modelo=spec["tipo_modelo"],
        )
        if spec["tipo_modelo"] == "svm":
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=3)),
            ])
        else:
            clf = _criar_classificador("rf")
        clf.fit(X_pipe, y_arr)

        pacote = {
            "chave": chave,
            "titulo": spec["titulo"],
            "modelo": clf,
            "tipo_modelo": spec["tipo_modelo"],
            "extratores": spec["extratores"],
            "cfg": spec["cfg"],
            "acc_mean": round(cv_res["acc_mean"] * 100.0, 2),
            "f1_mean": round(cv_res["f1_mean"] * 100.0, 2),
            "n_amostras": int(len(y_arr)),
        }
        caminho = MODELOS_DEMO_DIR / f"{chave}.pkl"
        with open(caminho, "wb") as f:
            pickle.dump(pacote, f)
        if chave == "forma_glcm_svm":
            with open(MODELO_PADRAO, "wb") as f:
                pickle.dump(pacote, f)
        resumo[chave] = {k: v for k, v in pacote.items() if k != "modelo"}
    return resumo
