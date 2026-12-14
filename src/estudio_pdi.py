"""Wrapper de compatibilidade para o Estúdio Visual PDI."""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.ui.janela_estudio import EstudioPDIWindow, main  # noqa: E402, F401

if __name__ == "__main__":
    main()
