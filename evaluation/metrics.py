"""
Evaluation pipeline for the CNN-Transformer model.

Metrics:
  Age     : MAE, RMSE, CS@5 (cumulative score within 5 years)
  Gender  : Accuracy, Precision, Recall, F1-score, Confusion matrix
  Health  : MSE per marker
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.cnn_transformer_model import build_model
from training.dataset_loader import build_dataloaders, get_val_transforms
from training.train import pseudo_health_labels

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run full evaluation loop and return metrics dict.
    """
    model.eval()

    all_age_pred, all_age_gt = [], []
    all_gender_pred, all_gender_gt = [], []
    all_health_pred, all_health_gt = [], []

    with torch.no_grad():
        for batch in loader:
            images  = batch["image"].to(device, non_blocking=True)
            ages    = batch["age"].to(device, non_blocking=True)
            genders = batch["gender"].to(device, non_blocking=True)
            health_gt = pseudo_health_labels(ages).to(device)

            age_pred, gender_logits, health_scores = model(images)
            gender_pred = gender_logits.argmax(dim=1)

            all_age_pred.append(age_pred.cpu())
            all_age_gt.append(ages.cpu())
            all_gender_pred.append(gender_pred.cpu())
            all_gender_gt.append(genders.cpu())
            all_health_pred.append(health_scores.cpu())
            all_health_gt.append(health_gt.cpu())

    age_pred_np   = torch.cat(all_age_pred).numpy()
    age_gt_np     = torch.cat(all_age_gt).numpy()
    gender_pred_np = torch.cat(all_gender_pred).numpy()
    gender_gt_np   = torch.cat(all_gender_gt).numpy()
    health_pred_np = torch.cat(all_health_pred).numpy()
    health_gt_np   = torch.cat(all_health_gt).numpy()

    # ── Age metrics ──────────────────────────────────────────────────────────
    errors = np.abs(age_pred_np - age_gt_np)
    mae  = float(errors.mean())
    rmse = float(np.sqrt(((age_pred_np - age_gt_np) ** 2).mean()))
    cs5  = float((errors <= 5).mean())   # Cumulative score within 5 years

    # ── Gender metrics ────────────────────────────────────────────────────────
    gender_acc  = accuracy_score(gender_gt_np, gender_pred_np)
    gender_prec = precision_score(gender_gt_np, gender_pred_np,
                                  average="binary", zero_division=0)
    gender_rec  = recall_score(gender_gt_np, gender_pred_np,
                               average="binary", zero_division=0)
    gender_f1   = f1_score(gender_gt_np, gender_pred_np,
                           average="binary", zero_division=0)
    gender_cm   = confusion_matrix(gender_gt_np, gender_pred_np).tolist()
    gender_report = classification_report(
        gender_gt_np, gender_pred_np,
        target_names=["male", "female"], zero_division=0
    )

    # ── Health metrics (MSE per marker) ────────────────────────────────────
    health_mse = ((health_pred_np - health_gt_np) ** 2).mean(axis=0)

    results = {
        "age": {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "cs5": round(cs5, 4),
        },
        "gender": {
            "accuracy":  round(gender_acc, 4),
            "precision": round(gender_prec, 4),
            "recall":    round(gender_rec, 4),
            "f1_score":  round(gender_f1, 4),
            "confusion_matrix": gender_cm,
            "report": gender_report,
        },
        "health": {
            "fatigue_mse":        round(float(health_mse[0]), 5),
            "skin_condition_mse": round(float(health_mse[1]), 5),
            "stress_mse":         round(float(health_mse[2]), 5),
        },
    }
    return results


def print_results(results: Dict[str, Any]):
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print("\n── Age Estimation ─────────────────────────────────────────")
    print(f"  MAE   : {results['age']['mae']:.3f} years")
    print(f"  RMSE  : {results['age']['rmse']:.3f} years")
    print(f"  CS@5  : {results['age']['cs5'] * 100:.2f}%")

    print("\n── Gender Classification ──────────────────────────────────")
    g = results["gender"]
    print(f"  Accuracy : {g['accuracy'] * 100:.2f}%")
    print(f"  Precision: {g['precision']:.4f}")
    print(f"  Recall   : {g['recall']:.4f}")
    print(f"  F1 Score : {g['f1_score']:.4f}")
    print(f"\n  Classification Report:\n{g['report']}")

    print("\n── Health Markers (MSE) ───────────────────────────────────")
    h = results["health"]
    print(f"  Fatigue        MSE: {h['fatigue_mse']:.5f}")
    print(f"  Skin Condition MSE: {h['skin_condition_mse']:.5f}")
    print(f"  Stress         MSE: {h['stress_mse']:.5f}")
    print("=" * 60 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Age/Gender model")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to model checkpoint (.pth)")
    p.add_argument("--dataset",    type=str, default="utkface",
                   choices=["utkface", "fairface"])
    p.add_argument("--data_dir",   type=str, required=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers",type=int, default=4)
    p.add_argument("--output_json",type=str, default=None,
                   help="Optional path to save results as JSON")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load model
    model = build_model(pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}, "
                f"val_mae={ckpt.get('val_mae', '?'):.2f}")

    # Data loader (val split only)
    _, val_loader = build_dataloaders(
        args.dataset, args.data_dir,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    results = evaluate(model, val_loader, device)
    print_results(results)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output_json}")
