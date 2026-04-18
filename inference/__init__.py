"""
Inference module for downstream tasks using ConditionalTabularDiffusion.

Downstream tasks are framed as inpainting via the conditional RePaint
algorithm; fully-observed rows are used as the reference condition.

Key components:
- ConditionalRePaintSampler: Core conditional RePaint algorithm
- BaseInference: Base class for all downstream tasks
- ConditionalImputer: Missing value imputation
"""

from .repaint_sampler import ConditionalRePaintSampler, RePaintConfig
from .base import BaseInference, InferenceConfig
from .imputation import (
    ConditionalImputer,
    FastConditionalImputer,
    ImputationConfig,
)

__all__ = [
    # Core
    "ConditionalRePaintSampler",
    "RePaintConfig",
    "BaseInference",
    "InferenceConfig",
    # Imputation
    "ConditionalImputer",
    "FastConditionalImputer",
    "ImputationConfig",
]
