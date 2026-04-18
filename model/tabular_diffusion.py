"""
Tabular Diffusion Model

Conditional tabular diffusion model that combines all stages:
1. Column Encoder (Stage 1) — shared between noisy and condition rows
2. Row Encoder (Stage 2)    — shared between noisy and condition rows
3. Diffusion Transformer (Stage 3) — cross-attention on condition CLS
4. Decoder

Conditioning uses a set of clean reference rows x_cond; the DiffusionTransformer
is cross-attention-only and requires cond at every forward.
"""

import torch
import torch.nn as nn
from typing import Optional
from dataclasses import dataclass

from .column_encoder import ColumnEncoder
from .row_encoder import RowEncoder
from .diffusion_transformer import DiffusionTransformer
from .decoder import Decoder


@dataclass
class TabularDiffusionConfig:
    """Configuration for ConditionalTabularDiffusion model."""

    # Dimensions
    d_model: int = 128              # Feature embedding dimension
    num_cls_tokens: int = 4         # CLS tokens (d_context = num_cls * d_model)

    # Stage 1: Column Encoder
    column_blocks: int = 3
    column_heads: int = 4
    num_inducing: int = 128

    # Stage 2: Row Encoder
    row_blocks: int = 3
    row_heads: int = 8
    position_encoding: str = "subspace"  # "subspace" or "rope"
    rope_base: float = 100000.0

    # Stage 3: Diffusion Transformer
    diffusion_blocks: int = 12
    diffusion_heads: int = 4

    # Decoder
    decoder_blocks: int = 3
    decoder_heads: int = 4
    decoder_elementwise_affine: bool = False
    diffusion_elementwise_affine: bool = False

    # Limits
    max_features: int = 50
    max_timesteps: int = 1000

    # General
    dim_feedforward_mult: int = 2
    dropout: float = 0.0

    # Classifier-free guidance: probability of dropping x_cond to null during training
    cond_drop_prob: float = 0.1


class ConditionalTabularDiffusion(nn.Module):
    """
    Conditional Tabular Diffusion Model.

    A set of clean condition rows x_cond guides generation of noisy rows via
    cross-attention in the diffusion transformer, analogous to reference-image
    conditioning.

    Condition rows share the same ColumnEncoder + RowEncoder as noisy rows.
    Only the CLS representations are used for conditioning (skip discarded).

    Supports classifier-free guidance (CFG) via cond_drop_prob: during
    training, the condition is randomly replaced with a learned null embedding.

    Architecture:
        x_cond  [B, R, C] → shared ColumnEncoder + RowEncoder → cond_cls [B, R, K*D]
        x_noisy [B, N, C] → shared ColumnEncoder + RowEncoder → (noisy_cls, skip)
                                                                         ↓
                                       DiffusionTransformer(noisy_cls, t, cond=cond_cls)
                                                                         ↓
                                                    Decoder(context, skip) → [B, N, C]

    Args:
        config: TabularDiffusionConfig or None for defaults
        **kwargs: Override config parameters
    """

    def __init__(
        self,
        config: Optional[TabularDiffusionConfig] = None,
        **kwargs,
    ):
        super().__init__()

        if config is None:
            config = TabularDiffusionConfig()

        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)

        self.config = config
        self.cond_drop_prob = config.cond_drop_prob
        self.d_model = config.d_model
        self.d_context = config.num_cls_tokens * config.d_model

        # Computed dimensions
        dim_ff_column = config.d_model * config.dim_feedforward_mult
        dim_ff_row = config.d_model * config.dim_feedforward_mult
        dim_ff_diffusion = self.d_context * config.dim_feedforward_mult
        dim_ff_decoder = config.d_model * config.dim_feedforward_mult

        # Stage 1: Column Encoder (shared between noisy and condition)
        self.column_encoder = ColumnEncoder(
            d_model=config.d_model,
            num_blocks=config.column_blocks,
            num_heads=config.column_heads,
            num_inducing=config.num_inducing,
            dim_feedforward=dim_ff_column,
            dropout=config.dropout,
        )

        # Stage 2: Row Encoder (shared between noisy and condition)
        self.row_encoder = RowEncoder(
            d_model=config.d_model,
            num_blocks=config.row_blocks,
            num_heads=config.row_heads,
            num_cls_tokens=config.num_cls_tokens,
            dim_feedforward=dim_ff_row,
            dropout=config.dropout,
            max_features=config.max_features,
            position_encoding=config.position_encoding,
            rope_base=config.rope_base,
        )

        # Stage 3: Diffusion Transformer (cross-attention on condition CLS)
        self.diffusion_transformer = DiffusionTransformer(
            d_model=self.d_context,
            num_blocks=config.diffusion_blocks,
            num_heads=config.diffusion_heads,
            dim_feedforward=dim_ff_diffusion,
            dropout=config.dropout,
            max_timesteps=config.max_timesteps,
            elementwise_affine=config.diffusion_elementwise_affine,
        )

        # Decoder
        self.decoder = Decoder(
            d_model=config.d_model,
            num_blocks=config.decoder_blocks,
            num_heads=config.decoder_heads,
            num_inducing=config.num_inducing,
            dim_feedforward=dim_ff_decoder,
            dropout=config.dropout,
            elementwise_affine=config.decoder_elementwise_affine,
        )

        # Null condition embedding for CFG: single learned token [1, 1, K*D]
        # Replaces entire condition sequence when dropped during training
        self.null_cond = nn.Parameter(torch.zeros(1, 1, self.d_context))

    def _encode_condition(self, x_cond: torch.Tensor) -> torch.Tensor:
        """
        Encode condition rows through shared encoder, return CLS only.

        Args:
            x_cond: [B, R, C]

        Returns:
            cond_cls: [B, R, K*D]
        """
        cond_features = self.column_encoder(x_cond)        # [B, R, C, D]
        cond_cls, _ = self.row_encoder(cond_features)      # [B, R, K*D], skip discarded
        return cond_cls

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        x_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for conditional noise prediction.

        Args:
            x: Noisy input [B, N, C]
            t: Timesteps [B]
            x_cond: Condition rows [B, R, C], or None to use null condition

        Returns:
            Predicted noise [B, N, C]
        """
        B = x.shape[0]

        # Stage 1 & 2: Encode noisy input
        features = self.column_encoder(x)                  # [B, N, C, D]
        noisy_cls, skip = self.row_encoder(features)       # [B, N, K*D], [B, N, C, D]

        # Encode condition (or use null)
        if x_cond is not None:
            cond_cls = self._encode_condition(x_cond)      # [B, R, K*D]

            # CFG training: drop condition with cond_drop_prob
            if self.training and self.cond_drop_prob > 0.0:
                drop_mask = torch.rand(B, device=x.device) < self.cond_drop_prob
                null = self.null_cond.expand(B, 1, -1)     # [B, 1, K*D]
                cond_cls = torch.where(
                    drop_mask.view(B, 1, 1),
                    null,
                    cond_cls,
                )
        else:
            cond_cls = self.null_cond.expand(B, 1, -1)    # [B, 1, K*D]

        # Stage 3: Conditional diffusion transformer
        context = self.diffusion_transformer(noisy_cls, t, cond_cls)  # [B, N, K*D]

        # Decoder
        output = self.decoder(context, skip)               # [B, N, C]

        return output

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            if hasattr(self.column_encoder, 'feature_embed'):
                n_params -= self.column_encoder.feature_embed.numel()
            if hasattr(self.decoder, 'feature_pos_embed'):
                n_params -= self.decoder.feature_pos_embed.numel()
        return n_params
