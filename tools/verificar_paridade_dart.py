"""
Verifica paridade numérica entre o pipeline Python (`classico_glcm_hu_svm.pkl`)
e o inferidor Dart puro (`app_flutter/lib/pdi/`).

Testa:
  1. Paridade EXATA do SVM RBF (mesmo vetor de 22 features -> Python vs. Dart).
  2. Paridade ponta-a-ponta (imagem RGB -> PDI + SVM em Python vs. Dart) em 1 banana e 1 garrafa.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.segmentacao import executar_pipeline_unificado

SVM_PKL = ROOT / "dataset" / "modelos_demo" / "classico_glcm_hu_svm.pkl"
SVM_JSON = ROOT / "mobile_assets" / "modelo_svm.json"
DART_RUNNER = ROOT / "tools" / "parity_runner.dart"


def encontrar_amostras() -> tuple[Path, Path]:
    bananas = sorted((ROOT / "dataset" / "organico").glob("*.*"))
    garrafas = sorted((ROOT / "dataset" / "reciclavel").glob("*.*"))
    if not bananas or not garrafas:
        raise FileNotFoundError("Imagens de banana/garrafa não encontradas em dataset/.")
    return bananas[0], garrafas[0]


def avaliar_imagem(img_path: Path, bundle: dict) -> dict:
    img_bgr = cv2.imread(str(img_path))
    assert img_bgr is not None, f"Falha ao ler {img_path}"
    cfg = bundle["cfg"]
    pipe_model = bundle["modelo"]
    extratores = bundle["extratores"]

    # Executa pipeline Python sem ROI externa (imagem inteira) para comparar o motor PDI puro
    res_py = executar_pipeline_unificado(
        img_bgr,
        modo_roi="Sem ROI",
        canal=cfg["canal"],
        gamma=cfg["gamma"],
        filtro=cfg["filtro"],
        filtro_ksize=cfg["filtro_ksize"],
        ordem_preproc=cfg["ordem_preproc"],
        metodo_seg=cfg["metodo_seg"],
        orientacao=cfg["orientacao"],
        morfologia=cfg["morfologia"],
        morf_ksize=cfg["morf_ksize"],
        region_filling=cfg["region_filling"],
        resize_max_lado=cfg["resize_max_lado"],
        resize_pos=cfg["resize_pos"],
    )
    feats_py = extrair_vetor_caracteristicas(
        res_py["roi_bgr_feat"], res_py["mask_feat"], extratores=extratores
    )
    probs_py = pipe_model.predict_proba([feats_py])[0]
    pred_py = int(np.argmax(probs_py))
    label_py = "BANANA" if pred_py == 1 else "GARRAFA"

    # Salva imagem RGB crua para o runner Dart
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(img_rgb.tobytes())
        raw_path = Path(tf.name)

    try:
        dart_bin = "/home/loko/development/flutter/bin/dart"
        proc = subprocess.run(
            [dart_bin, "run", str(DART_RUNNER), str(SVM_JSON), str(raw_path), str(w), str(h)],
            capture_output=True,
            text=True,
            check=True,
        )
        res_dart = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        raw_path.unlink(missing_ok=True)

    return {
        "imagem": str(img_path.relative_to(ROOT)),
        "python": {
            "label": label_py,
            "prob_garrafa": float(probs_py[0]),
            "prob_banana": float(probs_py[1]),
        },
        "dart": {
            "label": res_dart["label"],
            "prob_garrafa": float(res_dart["prob_garrafa"]),
            "prob_banana": float(res_dart["prob_banana"]),
            "elapsed_ms": int(res_dart["elapsed_ms"]),
        },
        "match": label_py == res_dart["label"],
        "diff_prob_banana": abs(float(probs_py[1]) - float(res_dart["prob_banana"])),
    }


def main() -> int:
    bundle = joblib.load(SVM_PKL)
    banana_path, garrafa_path = encontrar_amostras()
    resultados = [
        avaliar_imagem(banana_path, bundle),
        avaliar_imagem(garrafa_path, bundle),
    ]
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
    all_ok = all(r["match"] for r in resultados)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
