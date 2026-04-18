"""
Trainer for Tabular Diffusion Model

Template Method pattern:
  BaseTrainer                        — shared infrastructure (optimizer,
                                       dataloader, EMA, checkpointing, logging,
                                       train loop)
  ConditionalTabularDiffusionTrainer — conditional training with overlap split
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from .config import TrainConfig
from .diffusion import DiffusionScheduler, DDIMScheduler
from .metrics import correlation_matrix_score


class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        update_after_step: int = 0,
    ):
        self.model = model
        self.decay = decay
        self.update_after_step = update_after_step
        self.step = 0

        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        self.step += 1
        if self.step <= self.update_after_step:
            return
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    self.shadow[name].lerp_(param.data, 1 - self.decay)

    def _swap(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data, self.shadow[name] = self.shadow[name], param.data

    def apply_shadow(self):
        self._swap()

    def restore(self):
        self._swap()

    def state_dict(self):
        return {"shadow": self.shadow, "step": self.step}

    def load_state_dict(self, state_dict):
        self.shadow = state_dict["shadow"]
        self.step = state_dict["step"]


class BaseTrainer(ABC):
    """
    Abstract base trainer.

    Provides all shared infrastructure: device setup, optimizer, LR scheduler,
    dataloader, EMA, mixed precision, checkpointing, logging, and the main
    training loop.

    Subclasses must implement:
      compute_loss(X) -> Tensor
      evaluate()      -> Dict[str, float]
    """

    def __init__(self, model: nn.Module, config: TrainConfig):
        self.config = config
        self.device = torch.device(config.device)

        if config.detect_anomaly:
            torch.autograd.set_detect_anomaly(True)
            print("Anomaly detection enabled")

        model.to(self.device)

        if torch.cuda.device_count() > 1 and config.device == "cuda":
            print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
            self.model = nn.DataParallel(model)
            self.model_unwrapped = model
        else:
            self.model = model
            self.model_unwrapped = model

        self._setup_diffusion()
        self._setup_optimizer()
        self._setup_dataloader()

        self.ema = None
        if config.optim.use_ema:
            self.ema = EMA(
                self.model_unwrapped,
                decay=config.optim.ema_decay,
                update_after_step=config.optim.ema_update_after_step,
            )

        self.scaler = None
        self.autocast_ctx = nullcontext()
        if config.mixed_precision == "fp16":
            self.scaler = GradScaler()
            self.autocast_ctx = autocast(dtype=torch.float16)
        elif config.mixed_precision == "bf16":
            self.autocast_ctx = autocast(dtype=torch.bfloat16)

        self.global_step = 0
        self.epoch = 0
        self.best_eval_metric = float("inf")
        self._saved_best = False

        run_name = config.run_name or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = Path(config.output_dir) / run_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.wandb_run = None
        if config.use_wandb:
            self._setup_wandb()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _setup_diffusion(self):
        cfg = self.config.diffusion
        if cfg.use_ddim:
            self.scheduler = DDIMScheduler(
                num_timesteps=cfg.num_timesteps,
                num_inference_steps=cfg.num_inference_steps,
                eta=cfg.ddim_eta,
                schedule=cfg.schedule,
                beta_start=cfg.beta_start,
                beta_end=cfg.beta_end,
                clip_sample=cfg.clip_sample,
                clip_sample_range=cfg.clip_sample_range,
            )
        else:
            self.scheduler = DiffusionScheduler(
                num_timesteps=cfg.num_timesteps,
                schedule=cfg.schedule,
                beta_start=cfg.beta_start,
                beta_end=cfg.beta_end,
                clip_sample=cfg.clip_sample,
                clip_sample_range=cfg.clip_sample_range,
            )
        self.scheduler.to(self.device)

    def _setup_optimizer(self):
        cfg = self.config.optim
        if cfg.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                betas=cfg.betas,
                eps=cfg.eps,
            )
        elif cfg.optimizer == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=cfg.lr,
                betas=cfg.betas,
                eps=cfg.eps,
            )
        elif cfg.optimizer == "sgd":
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                momentum=0.9,
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

        if cfg.scheduler == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.max_steps - cfg.warmup_steps,
                eta_min=cfg.min_lr,
            )
        elif cfg.scheduler == "linear":
            self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=cfg.min_lr / cfg.lr,
                total_iters=self.config.max_steps - cfg.warmup_steps,
            )
        elif cfg.scheduler == "constant":
            self.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
                self.optimizer,
                factor=1.0,
                total_iters=self.config.max_steps,
            )
        else:
            self.lr_scheduler = None

    def _setup_dataloader(self):
        from prior.dataset import PriorDataset
        cfg = self.config.data
        self.dataset = PriorDataset(
            batch_size=cfg.batch_size,
            batch_size_per_gp=cfg.batch_size_per_gp,
            prior_type=cfg.prior_type,
            min_features=cfg.min_features,
            max_features=cfg.max_features,
            max_classes=cfg.max_classes,
            min_seq_len=cfg.min_seq_len,
            max_seq_len=cfg.max_seq_len,
            log_seq_len=cfg.log_seq_len,
            seq_len_per_gp=cfg.seq_len_per_gp,
            min_train_size=cfg.min_train_size,
            max_train_size=cfg.max_train_size,
            replay_small=cfg.replay_small,
            n_jobs=cfg.n_jobs,
            num_threads_per_generate=cfg.num_threads_per_generate,
            device="cpu",
        )
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=None,
            num_workers=cfg.num_workers,
            prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        )
        self.data_iter = iter(self.dataloader)

    def _setup_wandb(self):
        try:
            import wandb
            self.wandb_run = wandb.init(
                project=self.config.project_name,
                name=self.config.run_name,
                config=self.config.__dict__,
            )
        except ImportError:
            print("wandb not installed, skipping")
            self.config.use_wandb = False

    # ------------------------------------------------------------------
    # Learning rate helpers
    # ------------------------------------------------------------------

    def _get_lr(self) -> float:
        cfg = self.config.optim
        if self.global_step < cfg.warmup_steps:
            return cfg.lr * (self.global_step + 1) / cfg.warmup_steps
        if self.lr_scheduler is not None:
            return self.lr_scheduler.get_last_lr()[0]
        return cfg.lr

    def _set_lr(self, lr: float):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def get_batch(self, max_retries: int = 10):
        for attempt in range(max_retries):
            try:
                batch = next(self.data_iter)
            except StopIteration:
                self.data_iter = iter(self.dataloader)
                batch = next(self.data_iter)

            X, y, d, seq_lens, train_sizes = batch

            if torch.isnan(X).any() or torch.isinf(X).any():
                print(f"NaN/Inf in batch, regenerating (attempt {attempt + 1}/{max_retries})")
                continue

            assert (d[0] == d).all(), f"Inconsistent feature counts: {d.tolist()}"
            X = X[:, :, : d[0].item()]
            X = X.to(self.device)
            return X, y, d, seq_lens, train_sizes

        raise RuntimeError(f"Failed to get valid batch after {max_retries} attempts")

    # ------------------------------------------------------------------
    # Abstract interface — subclasses must implement
    # ------------------------------------------------------------------

    @abstractmethod
    def compute_loss(self, X: torch.Tensor) -> torch.Tensor:
        """Compute training loss from a clean batch X [B, N, C]."""

    @abstractmethod
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on held-out batches, return metrics dict."""

    # ------------------------------------------------------------------
    # Training step — shared, delegates loss to subclass
    # ------------------------------------------------------------------

    def train_step(self) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        cfg = self.config

        for _ in range(cfg.optim.gradient_accumulation_steps):
            X, *_ = self.get_batch()
            loss = self.compute_loss(X) / cfg.optim.gradient_accumulation_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item()

        if math.isnan(total_loss):
            print(f"NaN loss at step {self.global_step + 1}, skipping update.")
            self.optimizer.zero_grad()
            return {"loss": float("nan"), "lr": self._get_lr(), "nan_skipped": True}

        if cfg.optim.max_grad_norm > 0:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.max_grad_norm)

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad()

        if self.ema is not None:
            self.ema.update()

        lr = self._get_lr()
        self._set_lr(lr)
        if self.lr_scheduler is not None and self.global_step >= cfg.optim.warmup_steps:
            self.lr_scheduler.step()

        return {"loss": total_loss * cfg.optim.gradient_accumulation_steps, "lr": lr}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, name: str = "checkpoint"):
        checkpoint = {
            "model_state_dict": self.model_unwrapped.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "config": self.config,
            "model_config": self.model_unwrapped.config,
        }
        if self.lr_scheduler is not None:
            checkpoint["lr_scheduler_state_dict"] = self.lr_scheduler.state_dict()
        if self.ema is not None:
            checkpoint["ema_state_dict"] = self.ema.state_dict()
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        path = self.output_dir / f"{name}_step{self.global_step}.pt"
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

        checkpoints = sorted(
            self.output_dir.glob(f"{name}_step*.pt"),
            key=lambda p: int(p.stem.split("_step")[-1]),
        )
        for ckpt in checkpoints[: -self.config.save_total_limit]:
            ckpt.unlink()

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model_unwrapped.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint.get("epoch", 0)
        if "lr_scheduler_state_dict" in checkpoint and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        if "ema_state_dict" in checkpoint and self.ema is not None:
            self.ema.load_state_dict(checkpoint["ema_state_dict"])
        if "scaler_state_dict" in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        print(f"Loaded checkpoint from {path} at step {self.global_step}")

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self):
        cfg = self.config

        if cfg.resume_from is not None:
            self.load_checkpoint(cfg.resume_from)

        print(f"Starting training from step {self.global_step}")
        print(f"Training for {cfg.max_steps} steps")

        start_time = time.time()
        log_loss = 0.0

        while self.global_step < cfg.max_steps:
            metrics = self.train_step()
            self.global_step += 1

            if metrics.get("nan_skipped"):
                break

            log_loss += metrics["loss"]

            if self.global_step % cfg.log_every == 0:
                avg_loss = log_loss / cfg.log_every
                elapsed = time.time() - start_time
                print(
                    f"Step {self.global_step}/{cfg.max_steps} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"LR: {metrics['lr']:.2e} | "
                    f"Steps/sec: {self.global_step / elapsed:.2f}"
                )
                if self.wandb_run is not None:
                    import wandb
                    wandb.log(
                        {"train/loss": avg_loss, "train/lr": metrics["lr"]},
                        step=self.global_step,
                    )
                log_loss = 0.0

            if self.global_step % cfg.eval_every == 0:
                eval_start = time.time()
                self._saved_best = False
                eval_metrics = self.evaluate()
                eval_time = time.time() - eval_start
                print("  ".join(f"{k}: {v:.4f}" for k, v in eval_metrics.items()) + f"  ({eval_time:.1f}s)")
                if self.wandb_run is not None:
                    import wandb
                    wandb.log(
                        {f"eval/{k}": v for k, v in eval_metrics.items()},
                        step=self.global_step,
                    )

            if self.global_step % cfg.save_every == 0 and not self._saved_best:
                self.save_checkpoint()

        self.save_checkpoint("final")
        print(f"Training completed in {time.time() - start_time:.2f}s")
        if self.wandb_run is not None:
            self.wandb_run.finish()


# ---------------------------------------------------------------------------
# Conditional trainer
# ---------------------------------------------------------------------------

class ConditionalTabularDiffusionTrainer(BaseTrainer):
    """
    Trainer for ConditionalTabularDiffusion.

    Batch split (Option B, small overlap) — adjust class attributes directly:
      cond_size_fraction  fraction of N rows used as clean context
      overlap_fraction    fraction of N rows shared between x_cond and x_noisy
    """

    cond_size_fraction: float = 0.3
    overlap_fraction:   float = 0.1

    def __init__(self, model: nn.Module, config: TrainConfig):
        super().__init__(model, config)

    def _split_batch(self, X: torch.Tensor):
        """
        Split X [B, N, C] into (x_noisy, x_cond) with small overlap.

        Cut with two watermarks idx2 < idx1 (no shuffle needed — SCM rows
        are already unordered):
          x_noisy = X[:, :idx1, :]          — rows to be noised
          x_cond  = X[:, idx2:, :]          — clean context rows
          overlap = X[:, idx2:idx1, :]      — shared rows (small)

        idx2 = N * (1 - cond_size_fraction)   cond starts here
        idx1 = idx2 + N * overlap_fraction    noisy ends here

        Returns
        -------
        x_noisy : [B, idx1, C]
        x_cond  : [B, N - idx2, C]
        """
        _, N, _ = X.shape
        idx2 = int(N * (1 - self.cond_size_fraction))
        idx1 = min(idx2 + max(1, int(N * self.overlap_fraction)), N)

        return X[:, :idx1, :], X[:, idx2:, :]

    def compute_loss(self, X: torch.Tensor) -> torch.Tensor:
        x, x_cond = self._split_batch(X)
        B = x.shape[0]
        t = torch.randint(0, self.scheduler.num_timesteps, (B,), device=self.device)
        noise = torch.randn_like(x)
        x_t = self.scheduler.add_noise(x, noise, t)

        with self.autocast_ctx:
            noise_pred = self.model(x_t, t, x_cond)

        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        if self.ema is not None:
            self.ema.apply_shadow()

        corr_scores = []
        total_loss = 0.0
        num_batches = 5

        for _ in range(num_batches):
            X, *_ = self.get_batch()
            x_noisy, x_cond = self._split_batch(X)
            total_loss += self.compute_loss(X).item()
            model_fn = lambda x_t, t: self.model(x_t, t, x_cond)
            x_gen = self.scheduler.sample(model_fn, x_noisy.shape, self.device)
            corr_scores.append(correlation_matrix_score(x_noisy.cpu(), x_gen.cpu()))

        if self.ema is not None:
            self.ema.restore()

        avg_corr = sum(corr_scores) / len(corr_scores)
        eval_loss = total_loss / num_batches
        if avg_corr < self.best_eval_metric:
            self.best_eval_metric = avg_corr
            self.save_checkpoint("best")
            self._saved_best = True

        return {"eval_loss": eval_loss, "eval_corr_score": avg_corr}
