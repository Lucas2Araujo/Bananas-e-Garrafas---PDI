"""
Exporta os modelos do projeto (YOLO ROI + Classificadores PDI SVM) para uso embarcado no Flutter (Android).

Saídas em `mobile_assets/` (e copiadas para `app_flutter/assets/`):
  - `modelo_svm_classico.json` (e alias `modelo_svm.json`):
      Clássico 1 (88,97% acc, 22 features: ChainDiff + Forma + Hu + GLCM) — ultra-leve para Ao Vivo.
  - `modelo_svm_enxuto.json`:
      Campeão Enxuto (93,17% acc, 31 features: ChainDiff + Forma + GLCM + Gabor) — alta acurácia para Validação/Foto.
  - Cada JSON inclui projeção PCA 2D (`viz`) e médias por classe para o gráfico visual de espaço de features no app.
  - `yolo26n_fp16.tflite` (opcional): Detector YOLO 320x320 FP16.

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
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSICO_PKL = ROOT / "dataset" / "modelos_demo" / "classico_glcm_hu_svm.pkl"
DEFAULT_ENXUTO_PKL = ROOT / "dataset" / "modelos_demo" / "campeao_enxuto_svm.pkl"
DEFAULT_YOLO_PT = ROOT / "yolo26n.pt"
OUT_DIR = ROOT / "mobile_assets"
FLUTTER_ASSETS = ROOT / "app_flutter" / "assets"

_EXTRATOR_LABELS: dict[str, list[str]] = {
    "chain_inv": [f"ChainDiff {i}" for i in range(8)],
    "compacidade": ["Compacidade"],
    "solidez": ["Solidez"],
    "aspect_ratio": ["Aspect Ratio"],
    "hu": [f"Hu {i+1}" for i in range(7)],
    "haralick": ["GLCM Contraste", "GLCM Homog.", "GLCM Energia", "GLCM Correl."],
    "gabor": [
        f"Gabor f{fi+1} {ang}° {stat}"
        for fi in range(2)
        for ang in (0, 45, 90, 135)
        for stat in ("μ", "σ")
    ],
}

# Ordem canônica em `src/core/caracteristicas.py:extrair_vetor_caracteristicas`
_CANONICAL_ORDER = (
    "chain_inv",
    "compacidade",
    "solidez",
    "aspect_ratio",
    "hu",
    "haralick",
    "gabor",
)


def _feature_names_for(extratores: tuple[str, ...]) -> tuple[list[str], list[str]]:
    ordered_ext = [e for e in _CANONICAL_ORDER if e in extratores]
    names: list[str] = []
    for ext in ordered_ext:
        names.extend(_EXTRATOR_LABELS[ext])
    return ordered_ext, names


def _build_pca_viz(cal_clf, feature_names: list[str], max_per_class: int = 60) -> dict:
    """Calcula projeção PCA 2D sobre os vetores de suporte (espaço padronizado) para visualização no app."""
    est0 = cal_clf.calibrated_classifiers_[0].estimator
    sv = np.asarray(est0.support_vectors_, dtype=np.float64)
    dual = np.asarray(est0.dual_coef_[0], dtype=np.float64)
    # Em SVC binário do scikit-learn (classes [0, 1]), dual_coef > 0 pertence à classe 1 (BANANA)
    labels = (dual > 0).astype(np.int32)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(sv)

    # Amostra balanceada para manter o JSON leve (~8 KB)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    rng = np.random.default_rng(42)
    sel0 = rng.choice(idx0, size=min(max_per_class, len(idx0)), replace=False) if len(idx0) else idx0
    sel1 = rng.choice(idx1, size=min(max_per_class, len(idx1)), replace=False) if len(idx1) else idx1

    points = []
    for idx in np.concatenate([sel0, sel1]):
        points.append([
            round(float(coords[idx, 0]), 4),
            round(float(coords[idx, 1]), 4),
            int(labels[idx]),
        ])

    mean0 = sv[idx0].mean(axis=0) if len(idx0) else np.zeros(sv.shape[1])
    mean1 = sv[idx1].mean(axis=0) if len(idx1) else np.zeros(sv.shape[1])
    sep = np.abs(mean1 - mean0)
    top_indices = [int(i) for i in np.argsort(sep)[::-1][:6].tolist()]

    return {
        "pca_mean": [round(float(x), 6) for x in pca.mean_.tolist()],
        "pca_components": [
            [round(float(x), 6) for x in row] for row in pca.components_.tolist()
        ],
        "explained_variance": [round(float(x), 4) for x in pca.explained_variance_ratio_.tolist()],
        "points": points,
        "class0_mean": [round(float(x), 4) for x in mean0.tolist()],
        "class1_mean": [round(float(x), 4) for x in mean1.tolist()],
        "top_indices": top_indices,
        "top_labels": [feature_names[i] for i in top_indices],
    }


def exportar_svm_json(pkl_path: Path, out_json: Path) -> dict:
    """Exporta Pipeline(StandardScaler + CalibratedClassifierCV(SVC RBF)) para JSON puro com metadados PCA."""
    if not pkl_path.exists():
        raise FileNotFoundError(f"Modelo PDI não encontrado: {pkl_path}")

    bundle = joblib.load(pkl_path)
    pipe = bundle["modelo"]
    scaler = pipe.named_steps["prep"]
    cal_clf = pipe.named_steps["svm"]
    ordered_ext, feature_names = _feature_names_for(tuple(bundle.get("extratores", ())))

    if len(feature_names) != len(scaler.mean_):
        raise ValueError(
            f"Contagem de features divergente em {pkl_path.name}: "
            f"esperado {len(scaler.mean_)}, montado {len(feature_names)} ({ordered_ext})"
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
                "support_vectors": [
                    [float(x) for x in row] for row in est.support_vectors_.tolist()
                ],
                "sigmoid_a": float(calibrator.a_),
                "sigmoid_b": float(calibrator.b_),
            }
        )

    payload = {
        "chave": bundle.get("chave", pkl_path.stem),
        "titulo": bundle.get("titulo", pkl_path.stem),
        "tipo_modelo": "calibrated_rbf_svm",
        "classes": [int(c) for c in cal_clf.classes_.tolist()],
        "class_names": {"0": "GARRAFA", "1": "BANANA"},
        "extratores": ordered_ext,
        "feature_order": feature_names,
        "cfg": bundle.get("cfg", {}),
        "scaler": {
            "mean": [float(x) for x in scaler.mean_.tolist()],
            "scale": [float(x) for x in scaler.scale_.tolist()],
        },
        "folds": folds,
        "viz": _build_pca_viz(cal_clf, feature_names),
        "metricas_treino": {
            "acc_mean": float(bundle.get("acc_mean", 0.0)),
            "f1_mean": float(bundle.get("f1_mean", 0.0)),
            "n_amostras": int(bundle.get("n_amostras", 0)),
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = out_json.stat().st_size / 1024.0
    print(
        f"[OK] SVM exportado: {out_json.name} "
        f"({size_kb:.1f} KB | {len(folds)} folds | {len(feature_names)} features | extratores={ordered_ext})"
    )
    return payload


def exportar_yolo_tflite(pt_path: Path, out_tflite: Path, imgsz: int = 320, quantize: str | int | None = "fp16") -> Path | None:
    """Exporta YOLO (.pt) para TFLite (entrada imgsz x imgsz) via ONNX -> onnx2tf."""
    if not pt_path.exists():
        print(f"[AVISO] Modelo YOLO não encontrado em {pt_path}. Pulando exportação TFLite.")
        return None

    import onnx2tf
    import onnx2tf.onnx2tf as _onnx2tf_mod
    from ultralytics import YOLO

    print(f"[INFO] Exportando {pt_path.name} -> ONNX ({imgsz}x{imgsz})...")
    model = YOLO(str(pt_path))
    onnx_path = Path(model.export(format="onnx", imgsz=imgsz, simplify=False))

    saved_model_dir = out_tflite.parent / f"{pt_path.stem}_tf_{imgsz}"
    saved_model_dir.mkdir(parents=True, exist_ok=True)
    # Evita falha no download externo do calibration_image_sample_data_20x128x128x3_float32.npy do onnx2tf
    _onnx2tf_mod.download_test_image_data = lambda: np.zeros((20, 128, 128, 3), dtype=np.float32)

    print(f"[INFO] Convertendo ONNX -> TFLite via onnx2tf em {saved_model_dir}...")
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(saved_model_dir),
        non_verbose=True,
    )

    fp16_candidates = list(saved_model_dir.glob("*float16.tflite"))
    fp32_candidates = list(saved_model_dir.glob("*float32.tflite"))
    chosen = fp16_candidates[0] if (quantize == "fp16" and fp16_candidates) else (fp32_candidates[0] if fp32_candidates else None)
    if chosen is None:
        raise FileNotFoundError(f"Nenhum .tflite gerado em {saved_model_dir}")

    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen, out_tflite)
    size_mb = out_tflite.stat().st_size / (1024.0 * 1024.0)
    print(f"[OK] YOLO TFLite exportado: {out_tflite} ({size_mb:.2f} MB)")
    return out_tflite


def main() -> int:
    parser = argparse.ArgumentParser(description="Exporta modelos do projeto para Flutter/Android.")
    parser.add_argument("--svm-pkl", type=Path, default=DEFAULT_CLASSICO_PKL)
    parser.add_argument("--enxuto-pkl", type=Path, default=DEFAULT_ENXUTO_PKL)
    parser.add_argument("--yolo-pt", type=Path, default=DEFAULT_YOLO_PT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--sem-yolo", action="store_true", help="Exporta apenas os modelos SVM JSON.")
    args = parser.parse_args()

    classico_json = args.out_dir / "modelo_svm_classico.json"
    exportar_svm_json(args.svm_pkl, classico_json)
    # Alias compatível com versão anterior
    shutil.copy2(classico_json, args.out_dir / "modelo_svm.json")

    if args.enxuto_pkl.exists():
        enxuto_json = args.out_dir / "modelo_svm_enxuto.json"
        exportar_svm_json(args.enxuto_pkl, enxuto_json)

    # Sincroniza com app_flutter/assets/ se existir
    if FLUTTER_ASSETS.exists():
        for name in ("modelo_svm.json", "modelo_svm_classico.json", "modelo_svm_enxuto.json"):
            src = args.out_dir / name
            if src.exists():
                shutil.copy2(src, FLUTTER_ASSETS / name)

    if not args.sem_yolo:
        try:
            exportar_yolo_tflite(args.yolo_pt, args.out_dir / "yolo26n_fp16.tflite", imgsz=args.imgsz, quantize="fp16")
        except Exception as exc:
            print(f"[AVISO] Falha ao exportar YOLO TFLite: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
