"""Image captioning project package (AIAA 2205).

Pipeline: frozen pretrained CNN encoder -> cached visual tokens -> trainable
linear bridge -> trainable Transformer decoder -> caption.
"""

from .config import ExperimentConfig, resolve_data_root
from .model import CaptionModel, VisualBridge

__all__ = ["ExperimentConfig", "resolve_data_root", "CaptionModel", "VisualBridge"]
__version__ = "0.1.0"
