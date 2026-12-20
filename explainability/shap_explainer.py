"""
SHAP-based explainability for the CNN-Transformer model.

Uses SHAP's DeepExplainer (or GradientExplainer as fallback) to compute
feature attributions on the image tensor level.
"""

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from typing import List


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denormalise(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalised image tensor back to uint8 numpy array."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)   # (H, W, 3)
    img = img * _STD + _MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


class AgeWrapper(torch.nn.Module):
    """Wraps the full model so it returns only the age prediction."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        age, _, _ = self.model(x)
        return age.unsqueeze(-1)


class GenderWrapper(torch.nn.Module):
    """Returns gender logits (2-class)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        _, gender, _ = self.model(x)
        return gender


class SHAPExplainer:
    """
    Pixel-level SHAP attribution using shap.GradientExplainer.

    shap.DeepExplainer requires torch<=2.x; GradientExplainer is more
    generally compatible with PyTorch.

    Usage:
        explainer = SHAPExplainer(model, background_images)
        shap_values = explainer.explain(image_tensor, task="age")
        vis = explainer.visualise(image_tensor, shap_values)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        background: torch.Tensor,
        device: str = "cpu",
        task: str = "age",
    ):
        """
        Args:
            model:      Trained CNNTransformerModel.
            background: (N, 3, 224, 224) reference images for SHAP baseline.
            device:     "cpu" or "cuda".
            task:       "age" | "gender"
        """
        try:
            import shap
        except ImportError:
            raise ImportError("Install shap: pip install shap")

        self.shap = shap
        self.device = torch.device(device)
        self.task = task

        model.eval().to(self.device)
        background = background.to(self.device)

        if task == "age":
            wrapped = AgeWrapper(model)
        elif task == "gender":
            wrapped = GenderWrapper(model)
        else:
            raise ValueError(f"task must be 'age' or 'gender', got '{task}'")

        wrapped.eval().to(self.device)
        self.explainer = shap.GradientExplainer(wrapped, background)

    def explain(self, image_tensor: torch.Tensor, nsamples: int = 50) -> np.ndarray:
        """
        Compute SHAP values for the given image.

        Returns:
            shap_values: np.ndarray (1, 3, H, W)  for age (single output)
                         or list of arrays for gender (one per class)
        """
        image_tensor = image_tensor.to(self.device)
        shap_values = self.explainer.shap_values(image_tensor, nsamples=nsamples)
        return shap_values

    def visualise(
        self,
        image_tensor: torch.Tensor,
        shap_values: np.ndarray,
        class_index: int = 0,
    ) -> "np.ndarray":
        """
        Return a coloured SHAP attribution image (H, W, 3) uint8.

        Uses mean absolute SHAP across channels to build a spatial map,
        then maps via a diverging colormap (positive=red, negative=blue).
        """
        import cv2

        img_np = denormalise(image_tensor.squeeze(0))   # (H, W, 3)
        H, W = img_np.shape[:2]

        # shap_values is (1, 3, H, W) for single-output tasks
        if isinstance(shap_values, list):
            sv = shap_values[class_index][0]            # (3, H, W)
        else:
            sv = shap_values[0]                         # (3, H, W)

        # Aggregate channels → spatial importance
        spatial = sv.mean(axis=0)                       # (H, W)

        # Positive and negative contributions
        pos = np.clip(spatial, 0, None)
        neg = np.clip(-spatial, 0, None)

        # Normalise independently
        def _norm(x):
            return x / (x.max() + 1e-8)

        pos_n = _norm(pos)
        neg_n = _norm(neg)

        # Build RGB: red channel = positive, blue = negative
        vis = np.zeros((H, W, 3), dtype=np.float32)
        vis[:, :, 0] = pos_n                    # red = positive attributions
        vis[:, :, 2] = neg_n                    # blue = negative attributions

        vis_uint8 = (vis * 255).astype(np.uint8)

        # Blend with original image
        blend = cv2.addWeighted(img_np, 0.5, vis_uint8, 0.5, 0)
        return blend


def build_background_tensor(
    image_paths: List[str],
    n: int = 20,
    img_size: int = 224,
) -> torch.Tensor:
    """
    Load a list of images and build a background tensor for SHAP.

    Args:
        image_paths: List of image file paths (at least n).
        n:           Number of background samples to use.
        img_size:    Resize target.

    Returns:
        background: (n, 3, img_size, img_size) tensor
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensors = []
    for p in image_paths[:n]:
        try:
            img = Image.open(p).convert("RGB")
            tensors.append(transform(img))
        except Exception:
            continue
    if not tensors:
        return torch.randn(n, 3, img_size, img_size)
    return torch.stack(tensors)


if __name__ == "__main__":
    print("SHAP explainer module loaded.")
    print("Requires: pip install shap opencv-python-headless")
