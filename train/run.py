"""
Training Script for Conditional Tabular Diffusion Model

Usage:
    python -m train.run --config default
    python -m train.run --config debug --max_steps 100
    python -m train.run --max_steps 10000 --lr 1e-4
"""

from __future__ import annotations

import argparse
import torch

from .config import TrainConfig, get_default_config, get_debug_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train Conditional Tabular Diffusion Model")

    # Config preset
    parser.add_argument(
        "--config",
        type=str,
        default="default",
        choices=["default", "debug"],
        help="Configuration preset",
    )

    # Training settings
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=None)

    # Batch settings
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--micro_batch_size", type=int, default=None)

    # Data settings
    parser.add_argument("--max_features", type=int, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--prior_type", type=str, default=None)

    # Diffusion settings
    parser.add_argument("--num_timesteps", type=int, default=None)
    parser.add_argument("--schedule", type=str, default=None)

    # Optimization settings
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)

    # Hardware settings
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--mixed_precision", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--detect_anomaly", action="store_true")

    # Output settings
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--project_name", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)

    # Model settings
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_cls_tokens", type=int, default=4)
    parser.add_argument("--diffusion_blocks", type=int, default=8)

    return parser.parse_args()


def _apply_overrides(config: TrainConfig, args) -> TrainConfig:
    """Apply CLI overrides onto a config instance."""
    if args.max_steps is not None:       config.max_steps = args.max_steps
    if args.eval_every is not None:      config.eval_every = args.eval_every
    if args.save_every is not None:      config.save_every = args.save_every
    if args.log_every is not None:       config.log_every = args.log_every
    if args.micro_batch_size is not None: config.micro_batch_size = args.micro_batch_size
    if args.device is not None:          config.device = args.device
    if args.mixed_precision is not None: config.mixed_precision = args.mixed_precision
    if args.seed is not None:            config.seed = args.seed
    if args.detect_anomaly:              config.detect_anomaly = True
    if args.output_dir is not None:      config.output_dir = args.output_dir
    if args.resume_from is not None:     config.resume_from = args.resume_from
    if args.use_wandb:                   config.use_wandb = True
    if args.project_name is not None:    config.project_name = args.project_name
    if args.run_name is not None:        config.run_name = args.run_name

    if args.batch_size is not None:      config.data.batch_size = args.batch_size
    if args.max_features is not None:    config.data.max_features = args.max_features
    if args.max_seq_len is not None:     config.data.max_seq_len = args.max_seq_len
    if args.prior_type is not None:      config.data.prior_type = args.prior_type

    if args.num_timesteps is not None:   config.diffusion.num_timesteps = args.num_timesteps
    if args.schedule is not None:        config.diffusion.schedule = args.schedule

    if args.lr is not None:              config.optim.lr = args.lr
    if args.warmup_steps is not None:    config.optim.warmup_steps = args.warmup_steps
    if args.weight_decay is not None:    config.optim.weight_decay = args.weight_decay

    return config


def build_config(args) -> TrainConfig:
    config = get_default_config() if args.config != "debug" else get_debug_config()
    return _apply_overrides(config, args)


def build_model(args):
    from model.tabular_diffusion import (
        ConditionalTabularDiffusion,
        TabularDiffusionConfig,
    )

    model_config = TabularDiffusionConfig(
        d_model=args.d_model,
        num_cls_tokens=args.num_cls_tokens,
        diffusion_blocks=args.diffusion_blocks,
    )
    return ConditionalTabularDiffusion(config=model_config)


def build_trainer(model, config: TrainConfig):
    from .trainer import ConditionalTabularDiffusionTrainer
    return ConditionalTabularDiffusionTrainer(model=model, config=config)


def main():
    args = parse_args()
    config = build_config(args)

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    print("=" * 60)
    print("Conditional Tabular Diffusion Training")
    print("=" * 60)
    print(f"Device:         {config.device}")
    print(f"Max steps:      {config.max_steps}")
    print(f"Batch size:     {config.data.batch_size}")
    print(f"Max features:   {config.data.max_features}")
    print(f"Max seq len:    {config.data.max_seq_len}")
    print(f"Prior type:     {config.data.prior_type}")
    print(f"Num timesteps:  {config.diffusion.num_timesteps}")
    print(f"Schedule:       {config.diffusion.schedule}")
    print(f"Learning rate:  {config.optim.lr}")
    print("=" * 60)

    model = build_model(args)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = build_trainer(model, config)
    trainer.train()


if __name__ == "__main__":
    main()
