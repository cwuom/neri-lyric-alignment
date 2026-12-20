"""Shared constants with no PyTorch dependency. The data-synthesis processes import only this."""
from .paths import PACK  # noqa: F401 re-exported, the data processes import only this module

SR, HOP, N_FFT, MELS, FPS = 16000, 160, 512, 80, 50
WIN = 20 * SR
FRAMES = WIN * FPS // SR
TOP = 4                      # how many of the teacher's most likely symbols are stored per frame

# Two special values in the phone labels: someone is singing but we do not say which phone (teaches only "not silence"); unsure (neither taught nor penalised)
VOICED, UNSURE = 254, 255
