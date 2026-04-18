"""
RePaint Sampler for Conditional Diffusion.

Implements the RePaint algorithm (CVPR 2022) for inpainting/conditional
generation on top of ConditionalTabularDiffusion.

Key techniques:
1. Conditioning: At each denoising step, blend noisy ground truth into known regions
2. Resampling: Jump forward and denoise again to improve harmony

Reference:
    Lugmayr et al., "RePaint: Inpainting using Denoising Diffusion Probabilistic Models"
    https://arxiv.org/abs/2201.09865
"""

from __future__ import annotations

from typing import Optional, List, Tuple, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm

from .utils import generate_repaint_schedule, generate_simple_schedule


@dataclass
class RePaintConfig:
    """Configuration for RePaint sampling."""

    # Resampling parameters
    jump_length: int = 10  # Steps to jump forward for resampling
    jump_n_sample: int = 10  # Number of resampling iterations

    # Sampling options
    use_resampling: bool = True  # Whether to use resampling
    clip_denoised: bool = True  # Clip x_0 predictions to [-1, 1]
    clip_range: float = 1.0  # Range for clipping

    # Progress
    show_progress: bool = True


class ConditionalRePaintSampler:
    """
    RePaint sampler for ConditionalTabularDiffusion.

    The model forward signature is (x_t, t, x_cond): the condition tensor
    x_cond (clean reference rows [B, R, C]) is fixed for a given sample()
    call and threaded into every denoising step. The sampler performs
    inpainting by:

    1. At each timestep t, adding t-level noise to known values
    2. Blending noisy known values with generated unknown values
    3. Denoising with the conditional model
    4. Optionally resampling (jumping forward and denoising again)

    Args:
        scheduler: DiffusionScheduler with noise schedule parameters
        config: RePaintConfig or None for defaults
    """

    def __init__(
        self,
        scheduler: nn.Module,  # DiffusionScheduler
        config: Optional[RePaintConfig] = None,
    ):
        self.scheduler = scheduler
        self.config = config or RePaintConfig()

    @property
    def num_timesteps(self) -> int:
        return self.scheduler.num_timesteps

    @property
    def device(self) -> torch.device:
        return self.scheduler.betas.device

    def _get_schedule(self) -> List[Tuple[int, int]]:
        """Get the sampling schedule."""
        if self.config.use_resampling:
            return generate_repaint_schedule(
                self.num_timesteps,
                self.config.jump_length,
                self.config.jump_n_sample,
            )
        else:
            return generate_simple_schedule(self.num_timesteps)

    def _add_noise_to_known(
        self,
        x_known: Tensor,
        t: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Add t-level noise to known values via the scheduler."""
        if noise is None:
            noise = torch.randn_like(x_known)
        return self.scheduler.add_noise(x_known, noise, t)

    def _resample_step(
        self,
        x_t: Tensor,
        t_from: int,
        t_to: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        """Resample step: add noise to jump forward from t_from to t_to (> t_from)."""
        device = x_t.device

        x = x_t
        for t in range(t_from + 1, t_to + 1):
            beta_t = self.scheduler.betas[t]
            noise = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)
            x = torch.sqrt(1.0 - beta_t) * x + torch.sqrt(beta_t) * noise

        return x

    def _denoise_step_cond(
        self,
        model: nn.Module,
        x_t: Tensor,
        x_known: Tensor,
        mask: Tensor,
        x_cond: Optional[Tensor],
        t: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        batch_size = x_t.shape[0]
        device = x_t.device

        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)

        noise_known = torch.randn(x_known.shape, generator=generator, device=device, dtype=x_known.dtype)
        x_t_known = self._add_noise_to_known(x_known, t_tensor, noise_known)

        x_t_input = mask * x_t_known + (1.0 - mask) * x_t

        with torch.no_grad():
            noise_pred = model(x_t_input, t_tensor, x_cond)

        x_t_minus_1 = self.scheduler.step(noise_pred, t_tensor, x_t_input, generator=generator)
        return x_t_minus_1

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        x_known: Tensor,
        mask: Tensor,
        x_cond: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        callback: Optional[Callable[[int, Tensor], None]] = None,
    ) -> Tensor:
        """
        Conditional RePaint sampling.

        Args:
            model: ConditionalTabularDiffusion, forward(x_t, t, x_cond)
            x_known: Known values (0 where unknown) [B, N, C]
            mask: Binary mask (1=known, 0=unknown) [B, N, C]
            x_cond: Clean reference rows [B, R, C], or None for null condition
            generator: Optional random generator
            callback: Optional callback(step, x_t)

        Returns:
            x_0: Final sample with unknown regions filled [B, N, C]
        """
        device = x_known.device
        shape = x_known.shape

        x_t = torch.randn(shape, generator=generator, device=device, dtype=x_known.dtype)

        schedule = self._get_schedule()
        pbar = tqdm(schedule, desc="RePaint(cond) sampling", disable=not self.config.show_progress)

        for t_prev, t_cur in pbar:
            if t_cur < t_prev:
                x_t = self._denoise_step_cond(
                    model=model,
                    x_t=x_t,
                    x_known=x_known,
                    mask=mask,
                    x_cond=x_cond,
                    t=t_prev,
                    generator=generator,
                )
            else:
                x_t = self._resample_step(
                    x_t=x_t,
                    t_from=t_prev,
                    t_to=t_cur,
                    generator=generator,
                )

            if callback is not None:
                callback(t_cur, x_t)

        x_0 = mask * x_known + (1.0 - mask) * x_t
        return x_0

    @torch.no_grad()
    def sample_simple(
        self,
        model: nn.Module,
        x_known: Tensor,
        mask: Tensor,
        x_cond: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        device = x_known.device
        shape = x_known.shape

        x_t = torch.randn(shape, generator=generator, device=device, dtype=x_known.dtype)

        for t in tqdm(
            reversed(range(self.num_timesteps)),
            desc="Sampling(cond)",
            disable=not self.config.show_progress,
        ):
            x_t = self._denoise_step_cond(
                model=model,
                x_t=x_t,
                x_known=x_known,
                mask=mask,
                x_cond=x_cond,
                t=t,
                generator=generator,
            )

        x_0 = mask * x_known + (1.0 - mask) * x_t
        return x_0
