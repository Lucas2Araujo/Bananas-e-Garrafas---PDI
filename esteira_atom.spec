# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/src/demo_esteira.py'],
    pathex=['/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI'],
    binaries=[],
    datas=[('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/yolo26n_320_int8.onnx', 'dataset/modelos_demo'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelo_pdi.pkl', 'dataset'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/campeao_completo_svm.pkl', 'dataset/modelos_demo'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/campeao_enxuto_svm.pkl', 'dataset/modelos_demo'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/classico_forma_lbp_rf.pkl', 'dataset/modelos_demo'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/classico_glcm_hu_svm.pkl', 'dataset/modelos_demo'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/enxuto_13d_svm.pkl', 'dataset/modelos_demo'), ('/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/dataset/modelos_demo/estavel_6d_svm.pkl', 'dataset/modelos_demo')],
    hiddenimports=['sklearn.utils._typedefs', 'sklearn.neighbors._partition_nodes', 'sklearn.tree._utils', 'serial.tools.list_ports', 'onnxruntime'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'torchaudio', 'ultralytics', 'tensorflow', 'tensorflow_cpu', 'keras', 'tensorboard', 'jax', 'onnx', 'pandas', 'polars', '_polars_runtime_32', 'pydantic', 'pydantic_core', 'pyarrow', 'sympy', 'PySide6', 'PyQt5', 'PyQt6', 'matplotlib', 'transformers', 'tokenizers', 'huggingface_hub', 'rembg', 'numba', 'llvmlite', 'icrawler', 'ddgs', 'tkinter', 'IPython', 'jupyter', 'pytest'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='esteira_atom',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='esteira_atom',
)
