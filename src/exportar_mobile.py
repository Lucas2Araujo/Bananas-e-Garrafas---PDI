"""
Exporta os modelos do projeto (YOLO ROI + Classificador PDI SVM) para uso embarcado no Flutter (Android).

Saídas em `mobile_assets/`:
  - `modelo_svm.json`: StandardScaler + 5 folds CalibratedClassifierCV(SVC RBF) + metadados do pipeline PDI.
  - `yolo26n_fp16.tflite`: Detector YOLO (320x320 FP16) para detecção de ROI (bottle=39, banana=46).

Uso:
  .venv/bin/python src/exportar_mobile.py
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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SVM_PKL = ROOT / "dataset" / "modelos_demo" / "classico_glcm_hu_svm.pkl"
DEFAULT_YOLO_PT = ROOT / "yolo26n.pt"
OUT_DIR = ROOT / "mobile_assets"


def exportar_svm_json(pkl_path: Path, out_json: Path) -> dict:
    """Exporta Pipeline(StandardScaler + CalibratedClassifierCV(SVC RBF)) para JSON puro."""
    if not pkl_path.exists():
        raise FileNotFoundError(f"Modelo PDI não encontrado: {pkl_path}")

    bundle = joblib.load(pkl_path)
    pipe = bundle["modelo"]
    scaler = pipe.named_steps["prep"]
    cal_clf = pipe.named_steps["svm"]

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
        "chave": bundle.get("chave", "classico_glcm_hu_svm"),
        "titulo": bundle.get("titulo", "Clássico 1 — Canal V + GLCM + Hu + Forma (SVM)"),
        "tipo_modelo": "calibrated_rbf_svm",
        "classes": [int(c) for c in cal_clf.classes_.tolist()],
        "class_names": {"0": "GARRAFA", "1": "BANANA"},
        "extratores": list(bundle.get("extratores", ())),
        "feature_order": [
            "chain_diff_0", "chain_diff_1", "chain_diff_2", "chain_diff_3",
            "chain_diff_4", "chain_diff_5", "chain_diff_6", "chain_diff_7",
            "compacidade", "solidez", "aspect_ratio",
            "hu_0", "hu_1", "hu_2", "hu_3", "hu_4", "hu_5", "hu_6",
            "glcm_contraste", "glcm_homogeneidade", "glcm_energia", "glcm_correlacao",
        ],
        "cfg": bundle.get("cfg", {}),
        "scaler": {
            "mean": [float(x) for x in scaler.mean_.tolist()],
            "scale": [float(x) for x in scaler.scale_.tolist()],
        },
        "folds": folds,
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
    print(f"[OK] SVM exportado: {out_json} ({size_kb:.1f} KB | {len(folds)} folds | {len(scaler.mean_)} features)")
    return payload


def exportar_yolo_tflite(pt_path: Path, out_tflite: Path, imgsz: int = 320, quantize: str | int | None = "fp16") -> Path | None:
    """Exporta YOLO (.pt) para TFLite (entrada imgsz x imgsz) via ONNX -> onnx2tf."""
    if not pt_path.exists():
        print(f"[AVISO] Modelo YOLO não encontrado em {pt_path}. Pulando exportação TFLite.")
        return None

    import subprocess
    from ultralytics import YOLO

    print(f"[INFO] Exportando {pt_path.name} -> ONNX ({imgsz}x{imgsz})...")
    model = YOLO(str(pt_path))
    onnx_path = Path(model.export(format="onnx", imgsz=imgsz, simplify=False))

    saved_model_dir = out_tflite.parent / f"{pt_path.stem}_tf_{imgsz}"
    saved_model_dir.mkdir(parents=True, exist_ok=True)
    onnx2tf_bin = Path(sys.executable).parent / "onnx2tf"
    cmd = [
        str(onnx2tf_bin),
        "-i", str(onnx_path),
        "-o", str(saved_model_dir),
        "--non_verbose",
    ]
    print(f"[INFO] Convertendo ONNX -> TFLite via onnx2tf em {saved_model_dir}...")
    subprocess.run(cmd, check=True)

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
    parser.add_argument("--svm-pkl", type=Path, default=DEFAULT_SVM_PKL)
    parser.add_argument("--yolo-pt", type=Path, default=DEFAULT_YOLO_PT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--sem-yolo", action="store_true", help="Exporta apenas o SVM JSON.")
    args = parser.parse_args()

    exportar_svm_json(args.svm_pkl, args.out_dir / "modelo_svm.json")

    if not args.sem_yolo:
        try:
            exportar_yolo_tflite(args.yolo_pt, args.out_dir / "yolo26n_fp16.tflite", imgsz=args.imgsz, quantize="fp16")
        except Exception as exc:
            print(f"[AVISO] Falha ao exportar YOLO TFLite: {exc}", file=sys.stderr)
            print("[INFO] Instale onnx, onnx2tf e tensorflow no .venv para gerar o .tflite.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
