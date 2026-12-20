"""
Edge deployment utilities.

Exports the trained CNN-Transformer model to ONNX and applies
dynamic quantisation for efficient inference on edge devices.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.cnn_transformer_model import build_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)



def export_onnx(
    model: nn.Module,
    output_path: str,
    img_size: int = 224,
    opset: int = 14,
    dynamic_axes: bool = True,
):
    """
    Export model to ONNX format.

    Args:
        model:       Trained CNNTransformerModel (on CPU).
        output_path: Destination .onnx file path.
        img_size:    Spatial size used during tracing.
        opset:       ONNX opset version (≥14 recommended for transformers).
        dynamic_axes:If True, batch dimension is dynamic.
    """
    import onnx

    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size)

    axes = None
    if dynamic_axes:
        axes = {
            "image":         {0: "batch"},
            "age_pred":      {0: "batch"},
            "gender_logits": {0: "batch"},
            "health_scores": {0: "batch"},
        }

    logger.info(f"Exporting to ONNX → {output_path}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            output_path,
            opset_version=opset,
            input_names=["image"],
            output_names=["age_pred", "gender_logits", "health_scores"],
            dynamic_axes=axes,
            do_constant_folding=True,
        )

    # Verify
    model_onnx = onnx.load(output_path)
    onnx.checker.check_model(model_onnx)
    logger.info("ONNX export verified successfully.")

    size_mb = os.path.getsize(output_path) / 1e6
    logger.info(f"ONNX model size: {size_mb:.1f} MB")


# ── Dynamic Quantisation ──────────────────────────────────────────────────────

def quantise_dynamic(
    model: nn.Module,
    output_path: str,
) -> nn.Module:
    """
    Apply PyTorch dynamic int8 quantisation to Linear layers.

    Reduces model size ~4× with minimal accuracy drop on CPU.
    Quantised model saved as a torch state dict.
    """
    from torch.quantization import quantize_dynamic

    model.eval().cpu()
    quantised = quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    torch.save(quantised.state_dict(), output_path)
    orig_mb  = sum(p.numel() * p.element_size()
                   for p in model.parameters()) / 1e6
    quant_mb = os.path.getsize(output_path) / 1e6
    logger.info(f"Original float32 params: ~{orig_mb:.0f} MB")
    logger.info(f"Quantised model saved: {quant_mb:.1f} MB → {output_path}")
    return quantised


# ── Static Quantisation (calibration-based, better accuracy) ─────────────────

def quantise_static(
    model: nn.Module,
    calibration_data: list,      # list of (3, 224, 224) tensors
    output_path: str,
) -> nn.Module:
    """
    Apply PyTorch static int8 quantisation using calibration data.

    More accurate than dynamic quantisation but requires a small
    representative dataset for calibration.
    """
    import torch.quantization as tq

    model.eval().cpu()

    # Fuse conv-bn-relu modules where possible
    model.fused = True  # mark; actual fusion depends on backbone layers
    model.qconfig = tq.get_default_qconfig("fbgemm")  # x86 CPU
    tq.prepare(model, inplace=True)

    # Calibration pass
    with torch.no_grad():
        for tensor in calibration_data[:50]:
            model(tensor.unsqueeze(0))

    tq.convert(model, inplace=True)
    torch.save(model.state_dict(), output_path)
    logger.info(f"Statically quantised model saved → {output_path}")
    return model


# ── Pruning ───────────────────────────────────────────────────────────────────

def prune_model(
    model: nn.Module,
    amount: float = 0.3,
    output_path: str = None,
) -> nn.Module:
    """
    Apply unstructured L1 magnitude pruning to all Linear and Conv2d layers.

    Args:
        amount: Fraction of weights to prune (0.3 = 30%).
    """
    import torch.nn.utils.prune as prune

    layers_to_prune = [
        (m, "weight")
        for m in model.modules()
        if isinstance(m, (nn.Linear, nn.Conv2d))
    ]

    prune.global_unstructured(
        layers_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    # Make pruning permanent
    for module, name in layers_to_prune:
        prune.remove(module, name)

    total   = sum(p.numel() for p in model.parameters())
    zeroed  = sum((p == 0).sum().item() for p in model.parameters())
    sparsity = zeroed / total * 100
    logger.info(f"Pruning complete. Global sparsity: {sparsity:.1f}%")

    if output_path:
        torch.save(model.state_dict(), output_path)
        logger.info(f"Pruned model saved → {output_path}")

    return model


# ── ONNX Runtime inference helper ─────────────────────────────────────────────

class ONNXPredictor:
    """
    Runs inference using an ONNX model via onnxruntime.
    Suitable for deployment on edge devices.
    """

    def __init__(self, onnx_path: str):
        import onnxruntime as ort

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if ort.get_device() == "GPU" else ["CPUExecutionProvider"])
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        logger.info(f"ONNX model loaded: {onnx_path}")

    def predict(self, image_np: "np.ndarray"):
        """
        image_np: float32 array (1, 3, 224, 224), normalised.
        Returns: (age_pred, gender_logits, health_scores)
        """
        outputs = self.session.run(None, {self.input_name: image_np})
        return outputs   # [age_pred, gender_logits, health_scores]


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Export / quantise model for edge")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="edge_models")
    p.add_argument("--export_onnx", action="store_true", default=True)
    p.add_argument("--quantise",    action="store_true", default=False)
    p.add_argument("--prune",       action="store_true", default=False)
    p.add_argument("--prune_amount",type=float, default=0.3)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cpu")
    model  = build_model(pretrained=False).to(device)
    ckpt   = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.prune:
        prune_model(model, amount=args.prune_amount,
                    output_path=os.path.join(args.output_dir, "model_pruned.pth"))

    if args.quantise:
        quantise_dynamic(model,
                         output_path=os.path.join(args.output_dir, "model_quantised.pth"))

    if args.export_onnx:
        export_onnx(model,
                    output_path=os.path.join(args.output_dir, "model.onnx"))

    logger.info("Edge preparation complete.")
