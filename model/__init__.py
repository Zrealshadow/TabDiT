"""
Tabular Diffusion Model

A conditional diffusion model for tabular data generation,
inspired by the TabICL architecture.
"""

from .tabular_diffusion import (
    TabularDiffusionConfig,
    ConditionalTabularDiffusion,
)
from .column_encoder import ColumnEncoder
from .row_encoder import RowEncoder
from .diffusion_transformer import DiffusionTransformer
from .decoder import Decoder

__all__ = [
    # Main model
    "TabularDiffusionConfig",
    "ConditionalTabularDiffusion",
    # Encoders
    "ColumnEncoder",
    "RowEncoder",
    # Diffusion
    "DiffusionTransformer",
    # Decoder
    "Decoder",
]
