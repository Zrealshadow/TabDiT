"""
Missing Value Imputation using RePaint Algorithm.

Imputes missing values in tabular data by treating it as an inpainting problem:
- Known values (non-NaN): mask = 1
- Missing values (NaN): mask = 0

The RePaint algorithm fills in missing values by conditioning on known values
at each denoising step; a set of fully-observed rows is used as the clean
reference condition for ConditionalTabularDiffusion.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
import numpy as np

from .base import BaseInference, InferenceConfig
from .repaint_sampler import ConditionalRePaintSampler, RePaintConfig
from .utils import create_mask_from_nan, fill_nan_with_zero


@dataclass
class ImputationConfig(InferenceConfig):
    """Configuration for imputation task."""

    # Imputation-specific options
    preserve_known: bool = True  # Exactly preserve known values in output
    return_uncertainty: bool = False  # Return uncertainty estimates


class ConditionalImputer(BaseInference):
    """
    Imputer for ConditionalTabularDiffusion.

    Extracts fully-observed rows (no NaN) from the input and passes them
    as the condition tensor x_cond to the conditional RePaint sampler. The
    extracted rows remain in the RePaint target as well — they are clean
    there, so RePaint simply preserves them via the known-value blend.

    If the input has no fully-observed row, x_cond is None and the model
    falls back to its learned null-condition embedding.

    Args:
        model: Trained ConditionalTabularDiffusion
        config: ImputationConfig or None
        max_cond_rows: Optional cap on the number of clean rows used as
            context. If more are available, a random subset is drawn.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ImputationConfig] = None,
        max_cond_rows: Optional[int] = None,
    ):
        if config is None:
            config = ImputationConfig()
        super().__init__(model, config)
        self.imputation_config = config

        repaint_config = RePaintConfig(
            jump_length=config.jump_length,
            jump_n_sample=config.jump_n_sample,
            use_resampling=config.use_resampling,
            clip_denoised=config.clip_denoised,
            clip_range=config.clip_range,
            show_progress=config.show_progress,
        )
        self.sampler = ConditionalRePaintSampler(self.scheduler, repaint_config)
        self.max_cond_rows = max_cond_rows

    def prepare_input(
        self,
        x: Union[Tensor, np.ndarray],
    ) -> Tuple[Tensor, Tensor]:
        """
        Prepare input for imputation.

        Args:
            x: Input data with NaN for missing values [B, N, C] or [N, C]

        Returns:
            x_known: Data with NaN replaced by 0 [B, N, C]
            mask: Binary mask (1=known, 0=missing) [B, N, C]
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()

        if x.dim() == 2:
            x = x.unsqueeze(0)

        mask = create_mask_from_nan(x)
        x_known = fill_nan_with_zero(x)

        return x_known, mask

    def postprocess(
        self,
        x_0: Tensor,
        x: Union[Tensor, np.ndarray],
    ) -> Tensor:
        """
        Postprocess imputed output, optionally preserving known values exactly.
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()

        if x.dim() == 2:
            x = x.unsqueeze(0)

        x = x.to(x_0.device)

        if self.imputation_config.preserve_known:
            mask = create_mask_from_nan(x)
            x_known = fill_nan_with_zero(x)
            return mask * x_known + (1.0 - mask) * x_0
        return x_0

    def _extract_clean_rows(
        self,
        x_known: Tensor,
        mask: Tensor,
    ) -> Optional[Tensor]:
        """
        Pick rows where every feature is observed (mask==1 across columns).

        Assumes batch size 1 (typical for per-table imputation) because
        different tables generally have different numbers of clean rows.

        Returns
        -------
        x_cond : [1, R, C] or None if no clean row exists.
        """
        B = x_known.shape[0]
        if B != 1:
            raise NotImplementedError(
                "ConditionalImputer expects batch size 1; got B=%d" % B
            )

        row_all_observed = mask[0].prod(dim=-1).bool()  # [N]
        clean_idx = row_all_observed.nonzero(as_tuple=False).squeeze(-1)

        if clean_idx.numel() == 0:
            return None

        if self.max_cond_rows is not None and clean_idx.numel() > self.max_cond_rows:
            perm = torch.randperm(clean_idx.numel(), device=clean_idx.device)
            clean_idx = clean_idx[perm[: self.max_cond_rows]]

        return x_known[0, clean_idx].unsqueeze(0)  # [1, R, C]

    @torch.no_grad()
    def __call__(self, x):
        x_known, mask = self.prepare_input(x)

        x_known = x_known.to(self.device)
        mask = mask.to(self.device)

        x_cond = self._extract_clean_rows(x_known, mask)

        x_known_norm, mean, std = self._normalize(x_known, mask)

        x_cond_norm = None
        if x_cond is not None:
            x_cond_norm = (x_cond - mean) / std.clamp(min=1e-8)

        x_0_norm = self.sampler.sample(
            model=self.model,
            x_known=x_known_norm * mask,
            mask=mask,
            x_cond=x_cond_norm,
        )

        x_0 = self._denormalize(x_0_norm, mean, std)
        return self.postprocess(x_0, x)

    def impute(
        self,
        x: Union[Tensor, np.ndarray],
        return_numpy: bool = False,
    ) -> Union[Tensor, np.ndarray]:
        """
        Impute missing values in data.

        Args:
            x: Input data with NaN for missing values [B, N, C] or [N, C]
            return_numpy: If True, return numpy array

        Returns:
            x_imputed: Data with missing values filled
        """
        x_imputed = self(x)

        input_was_2d = (isinstance(x, np.ndarray) and x.ndim == 2) or \
                       (isinstance(x, Tensor) and x.dim() == 2)
        if input_was_2d:
            x_imputed = x_imputed.squeeze(0)

        if return_numpy:
            x_imputed = x_imputed.cpu().numpy()

        return x_imputed

    def impute_with_uncertainty(
        self,
        x: Union[Tensor, np.ndarray],
        n_samples: int = 10,
        return_numpy: bool = False,
    ) -> Tuple[Union[Tensor, np.ndarray], Union[Tensor, np.ndarray]]:
        """
        Impute missing values with uncertainty estimation via multiple samples.

        Returns
        -------
        mean : Mean of imputed samples
        std  : Standard deviation (uncertainty) of imputed samples
        """
        samples = []
        for _ in range(n_samples):
            samples.append(self(x))

        samples = torch.stack(samples, dim=0)

        mean = samples.mean(dim=0)
        std = samples.std(dim=0)

        input_was_2d = (isinstance(x, np.ndarray) and x.ndim == 2) or \
                       (isinstance(x, Tensor) and x.dim() == 2)
        if input_was_2d:
            mean = mean.squeeze(0)
            std = std.squeeze(0)

        if return_numpy:
            mean = mean.cpu().numpy()
            std = std.cpu().numpy()

        return mean, std


class FastConditionalImputer(ConditionalImputer):
    """ConditionalImputer without RePaint resampling (faster, less harmonious)."""

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ImputationConfig] = None,
        max_cond_rows: Optional[int] = None,
    ):
        if config is None:
            config = ImputationConfig()
        config.use_resampling = False
        super().__init__(model, config, max_cond_rows=max_cond_rows)
