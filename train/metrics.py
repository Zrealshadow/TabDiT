"""
Evaluation Metrics for Tabular Diffusion

Standalone metric functions for measuring generation quality.
"""

from __future__ import annotations

import torch
from torch import Tensor


def pearson_correlation(x: Tensor) -> Tensor:
    """Compute pairwise Pearson correlation matrix for a single table.

    Parameters
    ----------
    x : Tensor
        Data matrix [N, C] — N rows, C columns

    Returns
    -------
    Tensor
        Correlation matrix [C, C], values in [-1, 1].
        Columns with zero variance get correlation 0 with all others.
    """
    N, C = x.shape

    # Center each column
    x_centered = x - x.mean(dim=0, keepdim=True)          # [N, C]

    # Column standard deviations (unbiased)
    std = x_centered.std(dim=0, unbiased=True)             # [C]

    # Zero-variance columns: set std to 1 to avoid division by zero,
    # then zero out their rows/cols in the result
    zero_var = std < 1e-8
    std_safe = std.clone()
    std_safe[zero_var] = 1.0

    # Normalise columns to unit variance
    x_norm = x_centered / std_safe.unsqueeze(0)            # [N, C]

    # Pearson correlation = normalised covariance
    corr = (x_norm.T @ x_norm) / max(N - 1, 1)            # [C, C]

    # Zero out rows/cols for constant columns
    if zero_var.any():
        corr[zero_var, :] = 0.0
        corr[:, zero_var] = 0.0

    return corr


def correlation_matrix_score(x_real: Tensor, x_gen: Tensor) -> float:
    """Measure how well the generated data replicates the correlation structure.

    Computes the normalised Frobenius distance between the pairwise Pearson
    correlation matrices of real and generated data, averaged over all tables
    in the batch.

    Score = mean_over_batch( ||C_real - C_gen||_F / C^2 )

    A score of 0 means perfect correlation recovery.
    The diagonal of both matrices is always 1, so the effective range
    is determined by the off-diagonal entries (each in [-1, 1]).

    Parameters
    ----------
    x_real : Tensor
        Real data [B, N, C]
    x_gen : Tensor
        Generated data [B, N, C]

    Returns
    -------
    float
        Average normalised Frobenius distance across the batch.
    """
    assert x_real.shape == x_gen.shape, (
        f"Shape mismatch: x_real {x_real.shape} vs x_gen {x_gen.shape}"
    )

    B, N, C = x_real.shape
    total = 0.0

    for b in range(B):
        c_real = pearson_correlation(x_real[b])             # [C, C]
        c_gen  = pearson_correlation(x_gen[b])              # [C, C]
        diff   = c_real - c_gen                             # [C, C]
        score  = diff.pow(2).sum().sqrt().item() / (C * C)  # scalar
        total += score

    return total / B
