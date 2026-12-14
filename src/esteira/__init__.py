"""Pacote modular da Esteira PDI em tempo real (presets, câmera, ESP32, estabilidade e HUD)."""

from src.esteira.camera import detectar_cameras_ativas
from src.esteira.estabilidade import (
    ControladorEstabilidadeEsteira,
    processar_frame,
    validar_objeto_esteira,
)
from src.esteira.hud_opencv import desenhar_painel, texto_ascii_cv2
from src.esteira.presets import (
    MODELO_PADRAO,
    MODELOS_DEMO_DIR,
    PRESETS_DEMO,
    RAIZ,
    carregar_modelo,
    treinar_presets_demo,
)
from src.esteira.serial_esp import PonteSerialESP, listar_portas_seriais

__all__ = [
    "RAIZ",
    "MODELO_PADRAO",
    "MODELOS_DEMO_DIR",
    "PRESETS_DEMO",
    "carregar_modelo",
    "treinar_presets_demo",
    "detectar_cameras_ativas",
    "listar_portas_seriais",
    "PonteSerialESP",
    "validar_objeto_esteira",
    "processar_frame",
    "ControladorEstabilidadeEsteira",
    "texto_ascii_cv2",
    "desenhar_painel",
]
