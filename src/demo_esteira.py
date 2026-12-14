"""Wrapper de compatibilidade para a Esteira PDI Ultra-Leve (Plano B OpenCV)."""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.esteira import (  # noqa: E402, F401
    MODELO_PADRAO,
    MODELOS_DEMO_DIR,
    PRESETS_DEMO,
    ControladorEstabilidadeEsteira,
    PonteSerialESP,
    carregar_modelo,
    desenhar_painel,
    detectar_cameras_ativas,
    listar_portas_seriais,
    processar_frame,
    treinar_presets_demo,
    validar_objeto_esteira,
)
from src.esteira.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
