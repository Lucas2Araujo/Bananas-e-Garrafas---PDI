"""
Exporta yolo26n.pt para ONNX FP32 (320x320) e quantiza para INT8 (dinâmico)
via ONNX Runtime, gerando um modelo ultraleve (~3 MB) para rodar sem PyTorch
em CPUs Intel Atom (2 GB RAM).

Saídas:
  - dataset/modelos_demo/yolo26n_320.onnx
  - dataset/modelos_demo/yolo26n_320_int8.onnx
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parents[1]
YOLO_PT = RAIZ / "yolo26n.pt"
OUT_DIR = RAIZ / "dataset" / "modelos_demo"


def _benchmark_onnx(onnx_path: Path, img_bgr: np.ndarray, imgsz: int = 320, runs: int = 20) -> tuple[float, tuple]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    blob = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    # Warmup
    out = sess.run(None, {in_name: blob})[0]
    t0 = time.perf_counter()
    for _ in range(runs):
        out = sess.run(None, {in_name: blob})[0]
    ms = (time.perf_counter() - t0) * 1000.0 / runs
    return ms, out.shape


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    imgsz = 320
    fp32_dst = OUT_DIR / f"yolo26n_{imgsz}.onnx"
    int8_dst = OUT_DIR / f"yolo26n_{imgsz}_int8.onnx"

    print(f"[*] Exportando {YOLO_PT.name} para ONNX FP32 ({imgsz}x{imgsz}) ...")
    model = YOLO(str(YOLO_PT))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=False, opset=17, dynamic=False))
    shutil.move(str(exported), str(fp32_dst))

    print(f"[*] Quantizando {fp32_dst.name} -> {int8_dst.name} (INT8 dinâmico) ...")
    quantize_dynamic(
        model_input=str(fp32_dst),
        model_output=str(int8_dst),
        weight_type=QuantType.QUInt8,
    )

    mb_pt = YOLO_PT.stat().st_size / (1024 * 1024)
    mb_fp32 = fp32_dst.stat().st_size / (1024 * 1024)
    mb_int8 = int8_dst.stat().st_size / (1024 * 1024)

    # Benchmark rápido em uma imagem real do dataset
    sample_img = next((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))
    img_bgr = cv2.imread(str(sample_img))
    ms_fp32, shape_fp32 = _benchmark_onnx(fp32_dst, img_bgr, imgsz=imgsz)
    ms_int8, shape_int8 = _benchmark_onnx(int8_dst, img_bgr, imgsz=imgsz)

    print("\n=== RESUMO EXPORTAÇÃO YOLO -> ONNX INT8 ===")
    print(f"  PyTorch (.pt)  : {mb_pt:5.2f} MB (requer PyTorch ~1.2 GB RAM)")
    print(f"  ONNX FP32      : {mb_fp32:5.2f} MB | {ms_fp32:5.1f} ms/frame | saída={shape_fp32}")
    print(f"  ONNX INT8      : {mb_int8:5.2f} MB | {ms_int8:5.1f} ms/frame | saída={shape_int8}")
    print(f"\n✅ Modelos salvos em:\n  - {fp32_dst}\n  - {int8_dst}")


if __name__ == "__main__":
    main()
