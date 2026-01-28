"""
Test diffusion model imputation - fill missing values using RePaint algorithm.

Usage:
    python scripts/test_imputation.py --checkpoint outputs/tabdit-full_additive_wo_nan_data/checkpoint_step75500.pt
"""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.tabular_diffusion import TabularDiffusion, TabularDiffusionConfig
from inference.imputation import Imputer, ImputationConfig


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load model from checkpoint.

    Returns
    -------
    model : TabularDiffusion
        Loaded model in eval mode
    diffusion_config : dict
        Diffusion config with num_timesteps and schedule from training
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    print(f"  Step: {checkpoint.get('global_step', 'N/A')}")

    config = checkpoint.get("config", None)
    max_features = config.data.max_features if config else 50

    # Extract diffusion config from checkpoint
    diffusion_config = {
        "num_timesteps": config.diffusion.num_timesteps if config else 1000,
        "schedule": config.diffusion.schedule if config else "cosine",
    }
    print(f"  Diffusion: num_timesteps={diffusion_config['num_timesteps']}, schedule={diffusion_config['schedule']}")

    model_config = TabularDiffusionConfig(
        d_model=128,
        num_cls_tokens=4,
        column_blocks=3,
        column_heads=4,
        num_inducing=128,
        row_blocks=3,
        row_heads=8,
        diffusion_blocks=12,
        diffusion_heads=4,
        decoder_blocks=3,
        decoder_heads=4,
        max_features=max_features,
        max_timesteps=diffusion_config["num_timesteps"],
    )

    model = TabularDiffusion(config=model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model, diffusion_config


def create_synthetic_data(batch_size, n_rows, n_cols, seed=42):
    """Create synthetic tabular data with causal structure."""
    torch.manual_seed(seed)

    data = torch.zeros(batch_size, n_rows, n_cols)
    for b in range(batch_size):
        x1 = torch.randn(n_rows)
        x2 = torch.randn(n_rows)
        data[b, :, 0] = x1
        data[b, :, 1] = x2
        data[b, :, 2] = x1 + x2 + 0.1 * torch.randn(n_rows)
        data[b, :, 3] = x1 * 0.5 - x2 * 0.3 + 0.1 * torch.randn(n_rows)
        for c in range(4, n_cols):
            data[b, :, c] = torch.randn(1) * x1 + torch.randn(1) * x2 + 0.2 * torch.randn(n_rows)

    # Normalize
    data = (data - data.mean(dim=1, keepdim=True)) / (data.std(dim=1, keepdim=True) + 1e-6)
    return data


def create_mask(shape, missing_rate=0.2, seed=42):
    """Create MCAR missing mask (1=known, 0=missing)."""
    torch.manual_seed(seed + 1)
    return (torch.rand(shape) > missing_rate).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--n-rows", type=int, default=100)
    parser.add_argument("--n-cols", type=int, default=10)
    parser.add_argument("--missing-rate", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load model and diffusion config from checkpoint
    model, diffusion_config = load_model(args.checkpoint, args.device)

    # Create imputer - use diffusion config from checkpoint to ensure alignment
    # Allow CLI override for num_timesteps if explicitly provided
     
    config = ImputationConfig(
        num_timesteps=diffusion_config["num_timesteps"],
        schedule=diffusion_config["schedule"],
        use_resampling=True,
        show_progress=True,
        device=args.device,
        normalize_data=True,
    )
    imputer = Imputer(model, config)

    # Create synthetic data
    shape = (args.batch_size, args.n_rows, args.n_cols)
    data = create_synthetic_data(*shape, seed=args.seed)
    mask = create_mask(shape, args.missing_rate, seed=args.seed)

    print(f"\nData shape: {data.shape}")
    print(f"Missing rate: {(1 - mask.mean()):.2%}")

    # Create data with NaN for missing values
    data_with_nan = data.clone()
    data_with_nan[mask == 0] = float('nan')

    # Run imputation
    print("\nRunning imputation...")
    with torch.no_grad():
        imputed = imputer.impute(data_with_nan)

    # Results - move imputed to CPU for comparison
    imputed = imputed.cpu()
    print(f"\nImputed shape: {imputed.shape}")
    print(f"Has NaN: {torch.isnan(imputed).any()}")

    # Imputation error (we know ground truth)
    missing_mask = mask == 0
    if missing_mask.any():
        mae = (data[missing_mask] - imputed[missing_mask]).abs().mean()
        mse = ((data[missing_mask] - imputed[missing_mask]) ** 2).mean()
        print(f"Imputation MAE: {mae:.4f}")
        print(f"Imputation MSE: {mse:.4f}")

    # Known value preservation
    known_mask = mask == 1
    if known_mask.any():
        preservation_err = (data[known_mask] - imputed[known_mask]).abs().max()
        print(f"Known value preservation error: {preservation_err:.6f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
