"""
Empacota a versão ultra-leve da Esteira PDI para Intel Atom (Linux x86_64, 2 GB RAM)
usando PyInstaller em modo --onedir (abre instantaneamente, zero PyTorch/PySide6).

Gera: dist/esteira_atom/esteira_atom
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MODELOS_DIR = RAIZ / "dataset" / "modelos_demo"

EXCLUDES = [
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "tensorflow",
    "tensorflow_cpu",
    "keras",
    "tensorboard",
    "jax",
    "onnx",
    "pandas",
    "pyarrow",
    "sympy",
    "PySide6",
    "PyQt5",
    "PyQt6",
    "matplotlib",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "rembg",
    "numba",
    "llvmlite",
    "icrawler",
    "ddgs",
    "tkinter",
    "IPython",
    "jupyter",
    "pytest",
]


def main() -> None:
    pyinstaller_bin = Path(sys.executable).parent / "pyinstaller"
    if not pyinstaller_bin.exists():
        raise FileNotFoundError(f"PyInstaller não encontrado em {pyinstaller_bin}. Instale com: pip install pyinstaller")

    cmd = [
        str(pyinstaller_bin),
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name", "esteira_atom",
        "--paths", str(RAIZ),
        "--add-data", f"{MODELOS_DIR / 'yolo26n_320_int8.onnx'}:dataset/modelos_demo",
        "--add-data", f"{RAIZ / 'dataset' / 'modelo_pdi.pkl'}:dataset",
    ]

    for pkl in sorted(MODELOS_DIR.glob("*.pkl")):
        cmd.extend(["--add-data", f"{pkl}:dataset/modelos_demo"])

    # Hidden imports usados por sklearn/onnxruntime/serial
    for mod in (
        "sklearn.utils._typedefs",
        "sklearn.neighbors._partition_nodes",
        "sklearn.tree._utils",
        "serial.tools.list_ports",
        "onnxruntime",
    ):
        cmd.extend(["--hidden-import", mod])

    for ex in EXCLUDES:
        cmd.extend(["--exclude-module", ex])

    cmd.append(str(RAIZ / "src" / "demo_esteira.py"))

    print("[*] Executando PyInstaller (--onedir) sem PyTorch/PySide6 ...")
    subprocess.run(cmd, cwd=str(RAIZ), check=True)
    dist_dir = RAIZ / "dist" / "esteira_atom"
    print(f"\n✅ Bundle gerado com sucesso em: {dist_dir}")
    print(f"   Executar no Atom: ./dist/esteira_atom/esteira_atom --preset campeao_enxuto_svm --roi onnx --modo-atom")


if __name__ == "__main__":
    main()
