"""
Training loop for the GPT model.

Features:
  - AdamW optimiser
  - Cosine learning-rate schedule with linear warmup
  - Gradient norm clipping
  - Mixed-precision training (torch.cuda.amp)
  - Checkpoint save / load
  - Per-step loss logging
  - Periodic validation
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ..model.transformer import GPTModel
from ..utils.config import ModelConfig, TrainConfig
from ..utils.visualization import plot_loss_curve


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------

def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float = 1e-5,
) -> float:
    """
    Cosine learning-rate schedule with linear warmup.

    Parameters
    ----------
    step : int
        Current training step (1-indexed).
    warmup_steps : int
        Number of warm-up steps.
    max_steps : int
        Total number of training steps.
    max_lr : float
        Peak learning rate (after warmup).
    min_lr : float
        Minimum (floor) learning rate.

    Returns
    -------
    float
        Learning rate for the given step.
    """
    if step < warmup_steps:
        # Linear ramp from 0 -> max_lr
        return max_lr * step / max_steps
    if step > max_steps:
        return min_lr
    # Cosine decay from max_lr -> min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Manages the full training lifecycle for a GPTModel.

    Parameters
    ----------
    model : GPTModel
        The model to train.
    model_config : ModelConfig
        Architecture configuration.
    train_config : TrainConfig
        Training hyperparameters.
    train_loader : DataLoader
        DataLoader yielding (input_ids, target_ids) batches.
    val_loader : DataLoader | None
        Optional validation DataLoader.
    device : str | torch.device
        Device to train on (e.g. "cuda" or "cpu").
    """

    def __init__(
        self,
        model: GPTModel,
        model_config: ModelConfig,
        train_config: TrainConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.model_config = model_config
        self.cfg = train_config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device)

        self.model.to(self.device)

        # Optimiser — weight decay on all 2-D+ params, no decay on LN / biases
        decay_params, no_decay_params = self._split_params()
        self.optimizer = AdamW(
            [
                {"params": decay_params, "weight_decay": 0.1},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.cfg.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # Mixed precision scaler (used only on CUDA)
        self.use_amp = self.cfg.use_amp and self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        # State
        self.step: int = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.val_steps: List[int] = []

        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        os.makedirs(self.cfg.plot_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop."""
        print(
            f"Training {self.model.num_parameters():,} parameters "
            f"on {self.device} for {self.cfg.max_steps} steps."
        )

        self.model.train()
        data_iter = self._infinite_loader()

        t0 = time.time()
        while self.step < self.cfg.max_steps:
            self.step += 1

            # Update LR
            lr = get_lr(
                self.step,
                self.cfg.warmup_steps,
                self.cfg.max_steps,
                self.cfg.lr,
                self.cfg.min_lr,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            # Fetch batch
            x, y = next(data_iter)
            x, y = x.to(self.device), y.to(self.device)

            # Forward + loss
            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                _, loss = self.model(x, targets=y)

            # Backward
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.train_losses.append(loss.item())

            # Logging
            if self.step % self.cfg.log_interval == 0:
                elapsed = time.time() - t0
                print(
                    f"Step {self.step:>5}/{self.cfg.max_steps} | "
                    f"loss={loss.item():.4f} | "
                    f"lr={lr:.2e} | "
                    f"elapsed={elapsed:.1f}s"
                )

            # Validation
            if self.step % self.cfg.eval_interval == 0:
                val_loss = self._evaluate()
                self.val_losses.append(val_loss)
                self.val_steps.append(self.step)
                print(f"  [Val] step={self.step} val_loss={val_loss:.4f}")
                self.model.train()

            # Checkpoint
            if self.step % self.cfg.save_interval == 0:
                self.save_checkpoint(tag=f"step_{self.step}")

        # Save final checkpoint and loss plot
        self.save_checkpoint(tag="final")
        self._save_loss_plot()
        print("Training complete.")

    def save_checkpoint(self, tag: str = "latest") -> str:
        """
        Save model weights, optimiser state, and training state.

        Returns
        -------
        str
            Path of the saved checkpoint file.
        """
        path = os.path.join(self.cfg.checkpoint_dir, f"ckpt_{tag}.pt")
        torch.save(
            {
                "step": self.step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "val_steps": self.val_steps,
                "model_config": self.model_config,
                "train_config": self.cfg,
            },
            path,
        )
        print(f"  Checkpoint saved: {path}")
        return path

    def load_checkpoint(self, path: str) -> None:
        """
        Load a checkpoint, restoring model weights and optimizer state.

        Parameters
        ----------
        path : str
            Path to a `.pt` checkpoint file produced by save_checkpoint().
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.step = checkpoint["step"]
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.val_steps = checkpoint.get("val_steps", [])
        print(f"  Checkpoint loaded: {path} (step={self.step})")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _evaluate(self) -> float:
        """Run validation for eval_steps batches and return mean loss."""
        if self.val_loader is None:
            return float("nan")

        self.model.eval()
        total_loss = 0.0
        count = 0
        for i, (x, y) in enumerate(self.val_loader):
            if i >= self.cfg.eval_steps:
                break
            x, y = x.to(self.device), y.to(self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                _, loss = self.model(x, targets=y)
            total_loss += loss.item()
            count += 1

        return total_loss / max(count, 1)

    def _infinite_loader(self):
        """Yield batches endlessly by cycling through train_loader."""
        while True:
            for batch in self.train_loader:
                yield batch

    def _split_params(self) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Separate parameters into weight-decay and no-decay groups.

        Rule: apply weight decay to all 2-D+ tensors (weight matrices),
        skip biases, LayerNorm params, and embeddings.
        """
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2 and "embedding" not in name:
                decay.append(param)
            else:
                no_decay.append(param)
        return decay, no_decay

    def _save_loss_plot(self) -> None:
        """Persist a loss-curve PNG to the plot directory."""
        path = os.path.join(self.cfg.plot_dir, "loss_curve.png")
        try:
            plot_loss_curve(
                self.train_losses,
                self.val_losses or None,
                self.val_steps or None,
                output_path=path,
            )
            print(f"  Loss curve saved: {path}")
        except Exception as exc:
            print(f"  Warning: could not save loss plot: {exc}")
