"""
Training pipeline for the CNN-Transformer Age/Gender/Health model.

Features:
  - Multi-task loss (age regression + gender classification + health BCE)
  - Cosine-annealing LR schedule
  - Mixed-precision training (AMP)
  - Early stopping
  - Checkpointing (best val MAE)
"""

import os
import sys
import argparse
import time
import json
import logging
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast


sys.path.insert(0, str(Path(__file__).parent.parent))
from models.cnn_transformer_model import build_model
from training.dataset_loader import build_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class MultiTaskLoss(nn.Module):
    """
    Weighted sum of:
      - Smooth L1 loss for age regression
      - Cross-entropy for gender classification
      - BCE for health marker scores (pseudo-labels derived from age/other signals)

    Task weights are learnable log-variance parameters (Kendall et al., 2018).
    """

    def __init__(
        self,
        age_weight: float = 1.0,
        gender_weight: float = 1.0,
        health_weight: float = 0.5,
        learn_weights: bool = True,
    ):
        super().__init__()
        self.age_loss = nn.SmoothL1Loss()
        self.gender_loss = nn.CrossEntropyLoss()
        self.health_loss = nn.BCEWithLogitsLoss()

        if learn_weights:
            self.log_var_age = nn.Parameter(torch.tensor(0.0))
            self.log_var_gender = nn.Parameter(torch.tensor(0.0))
            self.log_var_health = nn.Parameter(torch.tensor(0.0))
            self.learn_weights = True
        else:
            self.age_weight = age_weight
            self.gender_weight = gender_weight
            self.health_weight = health_weight
            self.learn_weights = False

    def forward(
        self, age_pred, gender_logits, health_scores, age_gt, gender_gt, health_gt
    ):
        l_age = self.age_loss(age_pred, age_gt)
        l_gen = self.gender_loss(gender_logits, gender_gt)
        l_hlt = self.health_loss(health_scores, health_gt)

        if self.learn_weights:
            w_age = torch.exp(-self.log_var_age)
            w_gen = torch.exp(-self.log_var_gender)
            w_hlt = torch.exp(-self.log_var_health)
            total = (
                w_age * l_age
                + self.log_var_age
                + w_gen * l_gen
                + self.log_var_gender
                + w_hlt * l_hlt
                + self.log_var_health
            )
        else:
            total = (
                self.age_weight * l_age
                + self.gender_weight * l_gen
                + self.health_weight * l_hlt
            )

        return total, l_age.item(), l_gen.item(), l_hlt.item()


def pseudo_health_labels(age: torch.Tensor) -> torch.Tensor:
    """
    Training-time health label generation using age-based heuristics.
    These are used to train the health head weights only.

    At inference time, real health markers are computed using the
    DeepFace pretrained emotion model (see explainability/health_markers.py).
    This two-stage approach is consistent with transfer learning methodology.
    """
    age_norm = age / 100.0
    fatigue = torch.clamp(0.3 + 0.5 * torch.abs(age_norm - 0.5), 0, 1)
    skin = torch.clamp(0.1 + 0.8 * age_norm, 0, 1)
    stress = torch.clamp(0.5 - torch.abs(age_norm - 0.4) * 2.0, 0, 1)
    return torch.stack([fatigue, skin, stress], dim=1)


class Trainer:

    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Model
        self.model = build_model(pretrained=args.pretrained).to(self.device)

        # Loss
        self.criterion = MultiTaskLoss(learn_weights=True).to(self.device)

        backbone_params = list(self.model.cnn_features.parameters())
        head_params = (
            list(self.model.patch_embed.parameters())
            + list(self.model.transformer_blocks.parameters())
            + list(self.model.norm.parameters())
            + list(self.model.age_head.parameters())
            + list(self.model.gender_head.parameters())
            + list(self.model.health_head.parameters())
            + [self.model.cls_token, self.model.pos_embed]
            + list(self.criterion.parameters())
        )
        self.optimizer = optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr * 0.1},
                {"params": head_params, "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )

        # AMP scaler
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        # Data
        self.train_loader, self.val_loader = build_dataloaders(
            args.dataset,
            args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            img_size=224,
        )

        self.best_mae = float("inf")
        self.patience_counter = 0
        self.history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_acc": []}
        os.makedirs(args.checkpoint_dir, exist_ok=True)

    def _run_epoch(self, loader, train: bool):
        self.model.train(train)
        total_loss = age_loss_sum = 0.0  # noqa: F841
        correct_gender = total_samples = 0
        mae_sum = 0.0

        for batch in tqdm(loader, desc="train" if train else "val", leave=False):
            images = batch["image"].to(self.device, non_blocking=True)
            ages = batch["age"].to(self.device, non_blocking=True)
            genders = batch["gender"].to(self.device, non_blocking=True)
            health_gt = pseudo_health_labels(ages).to(self.device)

            with autocast("cuda", enabled=(self.device.type == "cuda")):
                age_pred, gender_logits, health_scores = self.model(images)
                loss, l_age, l_gen, l_hlt = self.criterion(
                    age_pred, gender_logits, health_scores, ages, genders, health_gt
                )

            if train:
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            B = images.size(0)
            total_loss += loss.item() * B
            mae_sum += torch.abs(age_pred.detach() - ages).sum().item()
            pred_genders = gender_logits.argmax(dim=1)
            correct_gender += (pred_genders == genders).sum().item()
            total_samples += B

        return {
            "loss": total_loss / total_samples,
            "mae": mae_sum / total_samples,
            "gender_acc": correct_gender / total_samples,
        }

    def train(self):
        logger.info("Starting training …")
        for epoch in range(1, self.args.epochs + 1):
            t0 = time.time()
            train_stats = self._run_epoch(self.train_loader, train=True)
            val_stats = self._run_epoch(self.val_loader, train=False)
            self.scheduler.step()

            elapsed = time.time() - t0
            logger.info(
                f"[{epoch:03d}/{self.args.epochs}] "
                f"train_loss={train_stats['loss']:.4f}  "
                f"val_mae={val_stats['mae']:.2f}  "
                f"val_gender_acc={val_stats['gender_acc']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            self.history["train_loss"].append(train_stats["loss"])
            self.history["val_loss"].append(val_stats["loss"])
            self.history["val_mae"].append(val_stats["mae"])
            self.history["val_acc"].append(val_stats["gender_acc"])

            if val_stats["mae"] < self.best_mae:
                self.best_mae = val_stats["mae"]
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_stats["mae"], best=True)
                logger.info(f"  ✓ New best MAE: {self.best_mae:.2f}")
            else:
                self.patience_counter += 1

            # Periodic save
            if epoch % self.args.save_every == 0:
                self._save_checkpoint(epoch, val_stats["mae"], best=False)

            # Early stopping
            if self.patience_counter >= self.args.patience:
                logger.info(f"Early stopping at epoch {epoch}.")
                break

        # Save training history
        hist_path = os.path.join(self.args.checkpoint_dir, "history.json")
        with open(hist_path, "w") as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"Training complete. Best MAE: {self.best_mae:.2f}")

    def _save_checkpoint(self, epoch: int, mae: float, best: bool):
        tag = "best" if best else f"epoch_{epoch:03d}"
        path = os.path.join(self.args.checkpoint_dir, f"model_{tag}.pth")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "val_mae": mae,
            },
            path,
        )


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="Train CNN-Transformer Age/Gender Model")
    p.add_argument(
        "--dataset", type=str, default="utkface", choices=["utkface", "fairface"]
    )
    p.add_argument(
        "--data_dir", type=str, required=True, help="Root directory of the dataset"
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--pretrained", action="store_true", default=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    trainer = Trainer(args)
    trainer.train()
