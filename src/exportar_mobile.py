"""
Exporta os modelos treinados do projeto (SVM PDI + YOLO) para uso embarcado no Flutter (Android),
mantendo um registro modular (`modelos_manifest.json`) que permite adicionar novos modelos sem remover os anteriores.

Saídas em `mobile_assets/` e sincronizadas em `app_flutter/assets/`:
  - `modelo_svm_estavel6.json`  — Estável 6d (ultra-rápido, 256px, 7x7)
  - `modelo_svm_enxuto13.json`  — Enxuto 13d (padrão clássico + LBP, 384px, 9x9)
  - `modelo_svm_classico.json`  — Clássico 22d (GLCM + Hu + Forma, 256px, 5x5)
  - `modelo_svm_teto.json`      — Teto Gabor 31d (Forma + GLCM + Gabor, 256px, 5x5)
  - `modelos_manifest.json`     — Registro modular lido dinamicamente pelo app Flutter

Uso:
  .venv/bin/python src/exportar_mobile.py --sem-yolo
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
MODELOS_DEMO_DIR = ROOT / "dataset" / "modelos_demo"
OUT_DIR = ROOT / "mobile_assets"
FLUTTER_ASSETS = ROOT / "app_flutter" / "assets"

_EXTRATOR_LABELS: dict[str, list[str]] = {
    "chain_inv": [f"ChainDiff_{i}" for i in range(8)],
    "compacidade": ["Compacidade"],
    "solidez": ["Solidez"],
    "aspect_ratio": ["AspectRatio"],
    "lbp_roi": [f"LBP_{i}" for i in range(10)],
    "hu": [f"Hu_{i+1}" for i in range(7)],
    "haralick": ["Har_Contraste", "Har_Homog", "Har_Energia", "Har_Correl"],
    "gabor": [
        f"Gabor_f{fi+1}_{ang}_{stat}"
        for fi in range(2)
        for ang in (0, 45, 90, 135)
        for stat in ("m", "s")
    ],
}

# Ordem canônica exata de `src/core/caracteristicas.py:extrair_vetor_caracteristicas`
_CANONICAL_ORDER = (
    "chain_inv",
    "compacidade",
    "solidez",
    "aspect_ratio",
    "lbp_roi",
    "hu",
    "haralick",
    "gabor",
)

# Catálogo padrão de modelos exportáveis (aditivo: nunca remove modelos já presentes no manifest)
CATALOGO_EXPORTACAO = [
    {
        "id": "estavel_6d_svm",
        "pkl": MODELOS_DEMO_DIR / "estavel_6d_svm.pkl",
        "json_name": "modelo_svm_estavel6.json",
        "label_curto": "⚡ Estável 6d",
        "descricao": "Ultra-rápido Ao Vivo (6 features, 256px)",
        "default_live": True,
        "default_validation": False,
    },
    {
        "id": "enxuto_13d_svm",
        "pkl": MODELOS_DEMO_DIR / "enxuto_13d_svm.pkl",
        "json_name": "modelo_svm_enxuto13.json",
        "label_curto": "🏆 Enxuto 13d",
        "descricao": "Padrão 100% Clássico + LBP (13 features, 512px, 5×5)",
        "default_live": False,
        "default_validation": True,
    },
    {
        "id": "classico_glcm_hu_svm",
        "pkl": MODELOS_DEMO_DIR / "classico_glcm_hu_svm.pkl",
        "json_name": "modelo_svm_classico.json",
        "label_curto": "📐 Clássico 22d",
        "descricao": "GLCM + Hu + Forma (22 features, 256px)",
        "default_live": False,
        "default_validation": False,
    },
    {
        "id": "campeao_enxuto_svm",
        "pkl": MODELOS_DEMO_DIR / "campeao_enxuto_svm.pkl",
        "json_name": "modelo_svm_teto.json",
        "label_curto": "🔬 Teto Gabor 31d",
        "descricao": "Referência Alta Acurácia c/ Gabor (31 features)",
        "default_live": False,
        "default_validation": False,
    },
]


def _feature_names_for(extratores: tuple[str, ...]) -> tuple[list[str], list[str]]:
    ordered_ext = [e for e in _CANONICAL_ORDER if e in extratores]
    names: list[str] = []
    for ext in ordered_ext:
        names.extend(_EXTRATOR_LABELS[ext])
    return ordered_ext, names


def _extract_scaler_and_indices(prep, full_feature_names: list[str]):
    """Extrai StandardScaler e (opcionalmente) feature_indices de um StandardScaler ou ColumnTransformer."""
    if isinstance(prep, ColumnTransformer):
        name, transformer, cols = prep.transformers_[0]
        idxs = [int(i) for i in cols]
        selected_names = [full_feature_names[i] for i in idxs]
        return transformer, idxs, selected_names
    return prep, None, full_feature_names


def _build_pca_viz(cal_clf, feature_names: list[str], max_per_class: int = 60) -> dict:
    """Calcula projeção PCA 2D sobre os vetores de suporte (espaço padronizado) para visualização no app."""
    est0 = cal_clf.calibrated_classifiers_[0].estimator
    sv = np.asarray(est0.support_vectors_, dtype=np.float64)
    dual = np.asarray(est0.dual_coef_[0], dtype=np.float64)
    labels = (dual > 0).astype(np.int32)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(sv)

    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    rng = np.random.default_rng(42)
    sel0 = rng.choice(idx0, size=min(max_per_class, len(idx0)), replace=False) if len(idx0) else idx0
    sel1 = rng.choice(idx1, size=min(max_per_class, len(idx1)), replace=False) if len(idx1) else idx1

    points = [
        [round(float(coords[idx, 0]), 4), round(float(coords[idx, 1]), 4), int(labels[idx])]
        for idx in np.concatenate([sel0, sel1])
    ]

    mean0 = sv[idx0].mean(axis=0) if len(idx0) else np.zeros(sv.shape[1])
    mean1 = sv[idx1].mean(axis=0) if len(idx1) else np.zeros(sv.shape[1])
    sep = np.abs(mean1 - mean0)
    top_k = min(6, len(feature_names))
    top_indices = [int(i) for i in np.argsort(sep)[::-1][:top_k].tolist()]

    return {
        "pca_mean": [round(float(x), 6) for x in pca.mean_.tolist()],
        "pca_components": [[round(float(x), 6) for x in row] for row in pca.components_.tolist()],
        "explained_variance": [round(float(x), 4) for x in pca.explained_variance_ratio_.tolist()],
        "points": points,
        "class0_mean": [round(float(x), 4) for x in mean0.tolist()],
        "class1_mean": [round(float(x), 4) for x in mean1.tolist()],
        "top_indices": top_indices,
        "top_labels": [feature_names[i] for i in top_indices],
    }


def exportar_svm_json(pkl_path: Path, out_json: Path, label_curto: str | None = None) -> dict:
    """Exporta Pipeline(StandardScaler/ColumnTransformer + CalibratedClassifierCV(SVC RBF)) para JSON puro."""
    if not pkl_path.exists():
        raise FileNotFoundError(f"Modelo PDI não encontrado: {pkl_path}")

    bundle = joblib.load(pkl_path)
    pipe = bundle["modelo"]
    prep = pipe.named_steps["prep"]
    cal_clf = pipe.named_steps["svm"]
    ordered_ext, full_names = _feature_names_for(tuple(bundle.get("extratores", ())))
    scaler, feature_indices, selected_names = _extract_scaler_and_indices(prep, full_names)

    if len(selected_names) != len(scaler.mean_):
        raise ValueError(
            f"Contagem de features divergente em {pkl_path.name}: "
            f"esperado {len(scaler.mean_)}, montado {len(selected_names)}"
        )

    folds = []
    for cc in cal_clf.calibrated_classifiers_:
        est = cc.estimator
        calibrator = cc.calibrators[0]
        folds.append(
            {
                "gamma": float(est._gamma),
                "intercept": float(est.intercept_[0]),
                "dual_coef": [float(v) for v in est.dual_coef_[0].tolist()],
                "support_vectors": [[float(x) for x in row] for row in est.support_vectors_.tolist()],
                "sigmoid_a": float(calibrator.a_),
                "sigmoid_b": float(calibrator.b_),
            }
        )

    cfg = bundle.get("cfg", {})
    pipeline_cfg = {
        "canal": cfg.get("canal", "V"),
        "gamma": float(cfg.get("gamma", 2.0)),
        "filtro": cfg.get("filtro", "Mediana"),
        "filtro_ksize": int(cfg.get("filtro_ksize", 5)),
        "morfologia": cfg.get("morfologia", "Fechamento"),
        "morf_ksize": int(cfg.get("morf_ksize", 5)),
        "region_filling": bool(cfg.get("region_filling", True)),
        "resize_max_lado": int(cfg.get("resize_max_lado", 256)),
    }

    payload = {
        "chave": bundle.get("chave", pkl_path.stem),
        "titulo": bundle.get("titulo", pkl_path.stem),
        "label_curto": label_curto or bundle.get("chave", pkl_path.stem),
        "tipo_modelo": "calibrated_rbf_svm",
        "classes": [int(c) for c in cal_clf.classes_.tolist()],
        "class_names": {"0": "GARRAFA", "1": "BANANA"},
        "extratores": ordered_ext,
        "feature_indices": feature_indices,
        "feature_names": selected_names,
        "pipeline_cfg": pipeline_cfg,
        "cfg": cfg,
        "scaler": {
            "mean": [float(x) for x in scaler.mean_.tolist()],
            "scale": [float(x) for x in scaler.scale_.tolist()],
        },
        "folds": folds,
        "viz": _build_pca_viz(cal_clf, selected_names),
        "metricas_treino": {
            "acc_mean": float(bundle.get("acc_mean", 0.0)),
            "f1_mean": float(bundle.get("f1_mean", 0.0)),
            "iou_medio": float(bundle.get("iou_medio", 0.0)),
            "n_amostras": int(bundle.get("n_amostras", 0)),
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = out_json.stat().st_size / 1024.0
    print(
        f"[OK] {out_json.name} ({size_kb:.1f} KB | {len(selected_names)}d | "
        f"{pipeline_cfg['resize_max_lado']}px / morf={pipeline_cfg['morf_ksize']} | "
        f"F1={payload['metricas_treino']['f1_mean']:.2f}%)"
    )
    return payload


def atualizar_manifest(manifest_path: Path, novas_entradas: list[dict]) -> list[dict]:
    """Atualiza modelos_manifest.json de forma ADITIVA (nunca remove modelos já registrados)."""
    existentes: list[dict] = []
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("models"), list):
                existentes = data["models"]
        except Exception:
            existentes = []

    by_id = {m["id"]: m for m in existentes if isinstance(m, dict) and "id" in m}
    ordem = [m["id"] for m in existentes if isinstance(m, dict) and "id" in m]
    for entry in novas_entradas:
        mid = entry["id"]
        if mid not in by_id:
            ordem.append(mid)
        by_id[mid] = entry

    merged = [by_id[mid] for mid in ordem]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"version": 1, "models": merged}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[OK] Manifest atualizado ({len(merged)} modelos): {manifest_path}")
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Exporta modelos SVM do projeto para Flutter/Android.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sem-yolo", action="store_true", help="Mantido por compatibilidade.")
    args = parser.parse_args()

    entradas_manifest: list[dict] = []
    for spec in CATALOGO_EXPORTACAO:
        pkl_path: Path = spec["pkl"]
        if not pkl_path.exists():
            print(f"[AVISO] Pulando {spec['id']} (arquivo ausente: {pkl_path})")
            continue
        out_json = args.out_dir / spec["json_name"]
        payload = exportar_svm_json(pkl_path, out_json, label_curto=spec["label_curto"])

        # Aliases retrocompatíveis
        if spec["id"] == "enxuto_13d_svm":
            shutil.copy2(out_json, args.out_dir / "modelo_svm.json")
        if spec["id"] == "campeao_enxuto_svm":
            shutil.copy2(out_json, args.out_dir / "modelo_svm_enxuto.json")

        entradas_manifest.append(
            {
                "id": spec["id"],
                "asset": f"assets/{spec['json_name']}",
                "label": spec["label_curto"],
                "descricao": spec["descricao"],
                "n_features": len(payload["feature_names"]),
                "f1_mean": payload["metricas_treino"]["f1_mean"],
                "acc_mean": payload["metricas_treino"]["acc_mean"],
                "resize_max_lado": payload["pipeline_cfg"]["resize_max_lado"],
                "morf_ksize": payload["pipeline_cfg"]["morf_ksize"],
                "default_live": spec["default_live"],
                "default_validation": spec["default_validation"],
            }
        )

    atualizar_manifest(args.out_dir / "modelos_manifest.json", entradas_manifest)

    if FLUTTER_ASSETS.exists():
        for json_file in args.out_dir.glob("*.json"):
            shutil.copy2(json_file, FLUTTER_ASSETS / json_file.name)
        print(f"[OK] JSONs sincronizados em {FLUTTER_ASSETS}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
