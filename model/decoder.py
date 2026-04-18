"""
Decoder: Feature Reconstruction

Reconstructs full feature tensor [B, N, C] from:
- CLS context [B, N, K*D] from diffusion transformer
- Skip connection [B, N, C, D] from column encoder
"""

import torch
import torch.nn as nn
from typing import Optional

from .components import SetTransformer, InducedSelfAttention


class DecoderBlock(nn.Module):
    """
    Single decoder block with cross-attention and self-attention.

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
        elementwise_affine: bool = False,
    ):
        super().__init__()

        # Cross-attention: features query CLS context
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=elementwise_affine)

        # Self-attention: features attend to each other
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=elementwise_affine)

        # Feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Feature embeddings [B*N, C, D]
            context: CLS context [B*N, K, D]

        Returns:
            Updated feature embeddings [B*N, C, D]
        """
        # Cross-attention: features attend to CLS context
        x_attn, _ = self.cross_attn(
            query=x,
            key=context,
            value=context,
        )
        x = self.norm1(x + x_attn)

        # Self-attention: features attend to each other
        x_self, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
        )
        x = self.norm2(x + x_self)

        # Feed-forward
        x = self.norm3(x + self.ffn(x))

        return x


class HybridDecoderBlock(nn.Module):
    """
    Decoder block with both row-level and column-level attention on [B, N, C, D].

    Three stages per block:
    1. Row-level cross-attention — features query CLS context; reconstructs
       features from the row-level context produced by the diffusion transformer.
    2. Row-level self-attention — features within a row attend to each other;
       captures causal/dependency structure among features within a row.
    3. Column-level self-attention (ISAB) — rows within a column attend to each
       other; constrains column-level distributional expressiveness. Uses
       induced attention for O(N*M) complexity with large row counts, matching
       the convention used in ColumnEncoder / ColumnWiseBlock.

    Args:
        d_model: Feature embedding dimension
        num_heads: Number of attention heads
        num_inducing: Inducing points for column-level ISAB
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
        elementwise_affine: Whether the row-level LayerNorms use affine params
            (ISAB uses its own internal norms with default affine=True)
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        num_inducing: int = 128,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
        elementwise_affine: bool = False,
    ):
        super().__init__()

        # Row-level cross-attention: features query CLS context
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=elementwise_affine)

        # Row-level self-attention: features within a row
        self.row_self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=elementwise_affine)

        # Column-level self-attention via ISAB (includes its own residual + FFN + norm)
        self.col_self_attn = InducedSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_inducing=num_inducing,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Feature embeddings [B, N, C, D]
            context: CLS context [B, N, K, D]

        Returns:
            Updated feature embeddings [B, N, C, D]
        """
        B, N, C, D = x.shape
        K = context.shape[2]

        # Row-level view: fold (B, N) into batch, features (C) as sequence
        x_row = x.reshape(B * N, C, D)
        ctx_row = context.reshape(B * N, K, D)

        # 1. Cross-attention: features query context
        attn_out, _ = self.cross_attn(query=x_row, key=ctx_row, value=ctx_row)
        x_row = self.norm1(x_row + attn_out)

        # 2. Row-level self-attention: features within row
        attn_out, _ = self.row_self_attn(query=x_row, key=x_row, value=x_row)
        x_row = self.norm2(x_row + attn_out)

        # Column-level view: fold (B, C) into batch, rows (N) as sequence
        x_col = x_row.view(B, N, C, D).permute(0, 2, 1, 3).contiguous()
        x_col = x_col.view(B * C, N, D)

        # 3. Column-level self-attention
        x_col = self.col_self_attn(x_col)

        # Back to [B, N, C, D]
        return x_col.view(B, C, N, D).permute(0, 2, 1, 3).contiguous()



class Decoder(nn.Module):
    """
    Feature reconstruction decoder.

    Combines skip connection features with CLS context via cross-attention
    to reconstruct the full feature tensor.

    Note: No feature position embedding here - skip from Row Encoder
    already has FeaturePositionalEmbedding baked in.

    Args:
        d_model: Feature embedding dimension
        num_blocks: Number of decoder blocks
        num_heads: Number of attention heads
        num_inducing: Number of inducing points for column-level ISAB
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_model: int = 128,
        num_blocks: int = 3,
        num_heads: int = 4,
        num_inducing: int = 128,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
        elementwise_affine: bool = False,
    ):
        super().__init__()
        self.d_model = d_model

        # Decoder blocks (HybridDecoderBlock only)
        self.blocks = nn.ModuleList([
            HybridDecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_inducing=num_inducing,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                elementwise_affine=elementwise_affine,
            )
            for _ in range(num_blocks)
        ])

        # Shared linear projection: embedding -> scalar
        self.out_proj = nn.Linear(d_model, 1)

    def forward(
        self,
        context: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            context: CLS representations from diffusion transformer [B, N, K*D]
            skip: Feature embeddings from column encoder [B, N, C, D]

        Returns:
            Reconstructed features [B, N, C]
        """
        B, N, C, D = skip.shape

        # Derive K from context shape
        Z = context.shape[-1]
        assert Z % D == 0, f"Context dim {Z} must be divisible by d_model {D}"
        K = Z // D

        # Reshape context: [B, N, K*D] -> [B, N, K, D]
        context = context.view(B, N, K, D)

        # Apply decoder blocks
        h = skip
        for block in self.blocks:
            h = block(h, context)  # [B, N, C, D]

        # Project to scalars: [B, N, C, D] -> [B, N, C]
        return self.out_proj(h).squeeze(-1)
