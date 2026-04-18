"""
Stage 3: Diffusion Transformer

Processes row representations with timestep conditioning.
This is the core diffusion component that learns the denoising process.
"""

import torch
import torch.nn as nn
from typing import Optional

from .components import TimestepEmbedder


class DiTBlockWithAdaLNZero(nn.Module):
    """
    DiT block with Adaptive Layer Normalization Zero (adaLN-Zero).

    Uses timestep-conditioned modulation parameters (scale, shift, gate)
    to adaptively normalize activations. The "Zero" refers to initializing
    gates to zero so the block initially acts as identity.

    Reference: "Scalable Diffusion Models with Transformers" (DiT paper)

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)

        # Adaptive LayerNorm modulation from timestep:
        # [shift_msa, scale_msa, gate_msa, shift_ffn, scale_ffn, gate_ffn]
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )

        # adaLN-Zero: gates start at zero → block initially acts as identity
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_embed: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, L, D]
            t_embed: Timestep embedding [B, D]
            attn_mask: Optional attention mask (2D [L, L] or 3D [B*heads, L, L])

        Returns:
            Output tensor [B, L, D]
        """
        modulation = self.adaLN_modulation(t_embed)
        shift_msa, scale_msa, gate_msa, shift_ffn, scale_ffn, gate_ffn = \
            modulation.chunk(6, dim=-1)

        # [B, D] -> [B, 1, D] for broadcasting over sequence
        shift_msa = shift_msa.unsqueeze(1)
        scale_msa = scale_msa.unsqueeze(1)
        gate_msa = gate_msa.unsqueeze(1)
        shift_ffn = shift_ffn.unsqueeze(1)
        scale_ffn = scale_ffn.unsqueeze(1)
        gate_ffn = gate_ffn.unsqueeze(1)

        # Self-attention with adaptive LayerNorm
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale_msa) + shift_msa
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = x + gate_msa * attn_out

        # FFN with adaptive LayerNorm
        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_ffn) + shift_ffn
        x = x + gate_ffn * self.ffn(x_norm)

        return x


class DiTBlockCrossOnly(nn.Module):
    """
    DiT block with cross-attention only (no self-attention over noisy rows).

    Q = noisy [B, N, D], K = V = cond [B, R, D]. Each noisy row denoises
    independently given cond. Per-block attention cost is O(N*R) instead of
    O((N+R)^2).

    Uses adaLN-Zero on the noisy query stream; cond is layer-normed but not
    modulated (it is time-independent ground truth).

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_q = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm_kv = nn.LayerNorm(d_model, eps=1e-6)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)

        # [shift_ca, scale_ca, gate_ca, shift_ffn, scale_ffn, gate_ffn]
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        t_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Noisy tokens [B, N, D]
            cond: Condition tokens [B, R, D]
            t_embed: Timestep embedding [B, D]

        Returns:
            Updated noisy tokens [B, N, D]
        """
        modulation = self.adaLN_modulation(t_embed)
        shift_ca, scale_ca, gate_ca, shift_ffn, scale_ffn, gate_ffn = \
            modulation.chunk(6, dim=-1)

        shift_ca = shift_ca.unsqueeze(1)
        scale_ca = scale_ca.unsqueeze(1)
        gate_ca = gate_ca.unsqueeze(1)
        shift_ffn = shift_ffn.unsqueeze(1)
        scale_ffn = scale_ffn.unsqueeze(1)
        gate_ffn = gate_ffn.unsqueeze(1)

        q_norm = self.norm_q(x)
        q_norm = q_norm * (1 + scale_ca) + shift_ca
        kv_norm = self.norm_kv(cond)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm)
        x = x + gate_ca * attn_out

        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_ffn) + shift_ffn
        x = x + gate_ffn * self.ffn(x_norm)

        return x


class DiffusionTransformer(nn.Module):
    """
    Cross-attention diffusion transformer with adaLN-Zero conditioning.

    Each noisy row denoises independently given cond via cross-attention
    (Q = noisy, K = V = cond) in every block. Per-block attention cost is
    O(N*R) — linear in N, suitable for scaling to large row sets. Requires
    cond at every forward (no unconditional path).

    Args:
        d_model: Model dimension (K * d_feature for CLS)
        num_blocks: Number of transformer blocks
        num_heads: Number of attention heads
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
        max_timesteps: Maximum diffusion timesteps
        elementwise_affine: Applied to the final output LayerNorm only
            (adaLN blocks always use unaffine internal LayerNorms).
    """

    def __init__(
        self,
        d_model: int = 512,
        num_blocks: int = 12,
        num_heads: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        max_timesteps: int = 1000,
        elementwise_affine: bool = False,
    ):
        super().__init__()
        self.d_model = d_model

        self.timestep_embedder = TimestepEmbedder(
            d_out=d_model,
            max_timesteps=max_timesteps,
        )

        self.blocks = nn.ModuleList([
            DiTBlockCrossOnly(
                d_model=d_model,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_blocks)
        ])

        self.out_norm = nn.LayerNorm(d_model, elementwise_affine=elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Noisy CLS representations [B, N, D]
            t: Timesteps [B]
            cond: Condition CLS representations [B, R, D] (required)

        Returns:
            Processed noisy representations [B, N, D]
        """
        if cond is None:
            raise ValueError(
                "DiffusionTransformer requires cond; there is no unconditional path."
            )

        t_embed = self.timestep_embedder(t)              # [B, D]

        for block in self.blocks:
            x = block(x, cond, t_embed)

        return self.out_norm(x)
