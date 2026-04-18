"""
Base class for downstream inference tasks using ConditionalTabularDiffusion.

All downstream tasks inherit from BaseInference and implement task-specific
input preparation, sampling, and postprocessing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class InferenceConfig:
    """Base configuration for inference tasks."""

    # Diffusion scheduler parameters
    num_timesteps: int = 1000
    schedule: str = "cosine"  # "linear", "cosine", "sigmoid"

    # RePaint parameters
    jump_length: int = 10
    jump_n_sample: int = 10
    use_resampling: bool = True

    # Sampling options
    clip_denoised: bool = True
    clip_range: float = 1.0

    # Normalization
    normalize_data: bool = True

    # Progress
    show_progress: bool = True

    # Device
    device: str = "cuda"


class BaseInference(ABC):
    """
    Base class for downstream inference tasks.

    Provides shared infrastructure: model placement, scheduler setup, and
    data normalization helpers. Subclasses construct their own sampler and
    implement prepare_input / postprocess / __call__.

    Args:
        model: Trained ConditionalTabularDiffusion model
        config: InferenceConfig or None for defaults
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[InferenceConfig] = None,
    ):
        self.model = model
        self.config = config or InferenceConfig()

        # Set device
        self.device = torch.device(self.config.device)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Initialize scheduler
        self._init_scheduler()

        # Normalization stats (computed per call or from training data)
        self.mean: Optional[Tensor] = None
        self.std: Optional[Tensor] = None

    def _init_scheduler(self):
        """Initialize diffusion scheduler."""
        from train.diffusion import DiffusionScheduler

        self.scheduler = DiffusionScheduler(
            num_timesteps=self.config.num_timesteps,
            schedule=self.config.schedule,
            clip_sample=self.config.clip_denoised,
            clip_sample_range=self.config.clip_range,
        ).to(self.device)

    def set_normalization_stats(self, mean: Tensor, std: Tensor):
        """
        Set normalization statistics from training data.

        Args:
            mean: Per-feature mean [C]
            std: Per-feature std [C]
        """
        self.mean = mean.to(self.device)
        self.std = std.to(self.device)

    @abstractmethod
    def prepare_input(self, *args, **kwargs) -> Tuple[Tensor, Tensor]:
        """
        Prepare input for RePaint sampling.

        Returns:
            x_known: Known values (0 where unknown) [B, N, C]
            mask: Binary mask (1=known, 0=unknown) [B, N, C]
        """

    @abstractmethod
    def postprocess(self, x_0: Tensor, *args, **kwargs) -> Any:
        """Postprocess RePaint output into a task-specific result."""

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Any:
        """Run inference end-to-end (prepare → sample → postprocess)."""

    def _normalize(self, x: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Normalize data to zero mean and unit variance.

        Args:
            x: Input data [B, N, C]
            mask: Binary mask [B, N, C]

        Returns:
            x_norm: Normalized data
            mean: Mean used
            std: Std used
        """
        if not self.config.normalize_data:
            return x, torch.zeros(x.shape[-1], device=x.device), torch.ones(x.shape[-1], device=x.device)

        if self.mean is not None and self.std is not None:
            mean, std = self.mean, self.std
        else:
            x_masked = x * mask
            count = mask.sum(dim=(0, 1)).clamp(min=1)
            mean = (x_masked).sum(dim=(0, 1)) / count
            var = ((x_masked - mean * mask) ** 2 * mask).sum(dim=(0, 1)) / count
            std = torch.sqrt(var + 1e-8)

        x_norm = (x - mean) / std.clamp(min=1e-8)
        return x_norm, mean, std

    def _denormalize(self, x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
        return x * std + mean
