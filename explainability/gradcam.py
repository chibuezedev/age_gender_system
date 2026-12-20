"""
Grad-CAM explainability for the CNN-Transformer model.

Generates heatmaps showing which spatial regions of the face
influenced each prediction head (age / gender / health).
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Optional, Tuple


class GradCAM:
    """
    Grad-CAM implementation targeting the last CNN feature block.

    Usage:
        gcam = GradCAM(model, target_layer=model.cnn_features[-1])
        heatmap = gcam.generate(image_tensor, target="age")
        overlay = gcam.overlay(original_pil_image, heatmap)
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, __, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks.append(
            self.target_layer.register_forward_hook(forward_hook)
        )
        self._hooks.append(
            self.target_layer.register_full_backward_hook(backward_hook)
        )

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def generate(
        self,
        image_tensor: torch.Tensor,
        target: str = "age",
        gender_class: int = 0,
        health_idx: int = 0,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap.

        Args:
            image_tensor: (1, 3, H, W) preprocessed image tensor.
            target: "age" | "gender" | "health_fatigue" | "health_skin" | "health_stress"
            gender_class: 0=male, 1=female (for gender target)
            health_idx: 0=fatigue, 1=skin, 2=stress (for health target)

        Returns:
            heatmap: np.ndarray (H, W) in [0, 1] float32
        """
        self.model.eval()
        image_tensor = image_tensor.requires_grad_(False)

        # ── Forward pass ──────────────────────────────────────────────────────
        self.model.zero_grad()
        age_pred, gender_logits, health_scores = self.model(image_tensor)

        # ── Select target score ───────────────────────────────────────────────
        if target == "age":
            score = age_pred.sum()
        elif target == "gender":
            score = gender_logits[0, gender_class]
        elif target.startswith("health"):
            score = health_scores[0, health_idx]
        else:
            raise ValueError(f"Unknown target '{target}'.")

        # ── Backward pass ─────────────────────────────────────────────────────
        score.backward()

        # ── Compute weighted activation map ───────────────────────────────────
        grads = self.gradients[0]           # (C, H, W)
        acts  = self.activations[0]         # (C, H, W)

        weights = grads.mean(dim=(-2, -1))  # global average pooling → (C,)
        cam = (weights[:, None, None] * acts).sum(dim=0)  # (H, W)
        cam = F.relu(cam)

        # Normalise
        cam = cam.cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    @staticmethod
    def overlay(
        pil_image: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> Image.Image:
        """
        Overlay Grad-CAM heatmap onto the original PIL image.

        Returns:
            PIL.Image with the coloured heatmap blended in.
        """
        orig = np.array(pil_image.convert("RGB"))
        h, w = orig.shape[:2]

        # Resize heatmap to match image
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, colormap)           # BGR
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

        overlay_np = (alpha * colored + (1 - alpha) * orig).astype(np.uint8)
        return Image.fromarray(overlay_np)


class ClassifierGradCAM(GradCAM):
    """
    Grad-CAM for a plain classifier that returns logits (B, num_classes),
    e.g. the EfficientNet-B3 health models (target: model.backbone.conv_head).
    """

    def generate(self, image_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(image_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[0, class_idx].backward()

        grads = self.gradients[0]
        acts = self.activations[0]
        weights = grads.mean(dim=(-2, -1))
        cam = F.relu((weights[:, None, None] * acts).sum(dim=0)).cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ – improved localisation via second-order gradients.
    Inherits the same hook/overlay interface.
    """

    def generate(
        self,
        image_tensor: torch.Tensor,
        target: str = "age",
        gender_class: int = 0,
        health_idx: int = 0,
    ) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        age_pred, gender_logits, health_scores = self.model(image_tensor)

        if target == "age":
            score = age_pred.sum()
        elif target == "gender":
            score = gender_logits[0, gender_class]
        else:
            score = health_scores[0, health_idx]

        score.backward()

        grads = self.gradients[0]     # (C, H, W)
        acts  = self.activations[0]   # (C, H, W)

        # Grad-CAM++ alphas
        grads_sq = grads ** 2
        grads_cu = grads ** 3
        alpha_numer = grads_sq
        alpha_denom = 2 * grads_sq + (grads_cu * acts).sum(dim=(-2, -1), keepdim=True)
        alpha_denom = torch.where(alpha_denom != 0, alpha_denom,
                                  torch.ones_like(alpha_denom))
        alphas = alpha_numer / alpha_denom

        relu_grads = F.relu(grads)
        weights = (alphas * relu_grads).mean(dim=(-2, -1))

        cam = (weights[:, None, None] * acts).sum(dim=0)
        cam = F.relu(cam).cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam.astype(np.float32)


def attention_map_to_heatmap(
    rollout: torch.Tensor,
    img_size: int = 224,
    patch_grid: int = 7,
) -> np.ndarray:
    """
    Convert attention rollout (B, N, N) to a spatial heatmap resized to img_size.

    The CLS token attends to all patch tokens; we use CLS→patch attention weights
    (index 0 in the first dimension of the N×N matrix).

    Returns:
        heatmap: np.ndarray (img_size, img_size) in [0, 1]
    """
    # rollout: (B, N, N) where N = 1 + patch_grid**2
    cls_attn = rollout[0, 0, 1:]                     # (49,) for 7x7 patches
    attn_map = cls_attn.cpu().float().numpy()
    attn_map = attn_map.reshape(patch_grid, patch_grid)

    attn_map = cv2.resize(attn_map, (img_size, img_size),
                          interpolation=cv2.INTER_CUBIC)
    attn_map -= attn_map.min()
    if attn_map.max() > 1e-8:
        attn_map /= attn_map.max()

    return attn_map.astype(np.float32)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.cnn_transformer_model import build_model
    from torchvision import transforms

    model = build_model(pretrained=False)
    model.eval()

    gcam = GradCAM(model, target_layer=model.cnn_features[-1])

    dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = transform(dummy_img).unsqueeze(0)

    heatmap = gcam.generate(tensor, target="age")
    overlay = gcam.overlay(dummy_img, heatmap)
    print(f"Heatmap shape: {heatmap.shape}, range: [{heatmap.min():.2f}, {heatmap.max():.2f}]")
    gcam.remove_hooks()
