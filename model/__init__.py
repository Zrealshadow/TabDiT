"""
Tabular Diffusion Model

A diffusion model for unconditional tabular data generation,
inspired by the TabICL architecture.
"""

from .tabular_diffusion import (
    TabularDiffusion,
    TabularDiffusionConfig,
)
from .column_encoder import ColumnEncoder
from .row_encoder import RowEncoder
from .diffusion_transformer import DiffusionTransformer
from .decoder import Decoder

__all__ = [
    # Main models
    "TabularDiffusion",
    "TabularDiffusionConfig",
    # Encoders
    "ColumnEncoder",
    "RowEncoder",
    # Diffusion
    "DiffusionTransformer",
    # Decoder
    "Decoder",
]
