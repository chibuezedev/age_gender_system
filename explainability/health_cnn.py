"""
Learned health-marker models (Method A): EfficientNet-B3 classifiers for
fatigue, stress and skin (acne severity), each trained with 5-fold
cross-validation. Predictions average the softmax of the selected folds.

Usage:
    hc = HealthCNN()                      # folds from HEALTH_FOLDS (default 5)
    out = hc.predict(pil_image)           # full ensemble on a photo
    out = hc.predict(frame, folds=1, stream=True, face_box=box)   # live video
    hc.reset_stream()                     # call when the face is lost

Each task returns {"label", "confidence", "probs"}. These are screening
estimates, not a medical diagnosis.
"""

import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HEALTH_DIR = PROJECT_ROOT / "models" / "health"
TASKS = ("fatigue", "stress", "skin")
MAX_FOLDS = 5

# Per-task face crop, matching how each model was trained.
#   margin    : extra border around the Haar box, as a fraction of its size
#   grayscale : convert to gray and back to 3 identical channels
CROP = {
    "fatigue": {"margin": 0.0, "grayscale": False},
    "stress": {"margin": 0.0, "grayscale": True},
    "skin": {"margin": 0.25, "grayscale": False},
}
# Tasks smoothed over time in a video stream (skin does not change second to second)
STREAM_TASKS = ("fatigue", "stress")
# Below this cross-validated accuracy a model is flagged as "low reliability"
LOW_RELIABILITY_ACC = 0.65


def default_folds() -> int:
    """Number of folds to ensemble, from the HEALTH_FOLDS env var (1-5, default 5)."""
    try:
        n = int(os.environ.get("HEALTH_FOLDS", MAX_FOLDS))
    except ValueError:
        n = MAX_FOLDS
    return max(1, min(MAX_FOLDS, n))


# ── Face crop ────────────────────────────────────────────────────────────────
_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_face(img_rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Largest Haar face box (x, y, w, h) in an RGB image, or None."""
    h, w = img_rgb.shape[:2]
    scale = 640 / max(h, w) if max(h, w) > 640 else 1.0
    small = cv2.resize(img_rgb, None, fx=scale, fy=scale) if scale != 1.0 else img_rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    faces = _CASCADE.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return tuple(int(v / scale) for v in (x, y, fw, fh))


def crop_face(img_rgb: np.ndarray, box, margin: float) -> np.ndarray:
    """Square crop centred on the face box with the given margin (as in training)."""
    if box is None:
        return img_rgb
    h, w = img_rgb.shape[:2]
    x, y, fw, fh = box
    m = int(margin * max(fw, fh))
    side = max(fw, fh) + 2 * m
    cx, cy = x + fw // 2, y + fh // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    x1, y1 = min(w, x0 + side), min(h, y0 + side)
    face = img_rgb[y0:y1, x0:x1]
    return face if face.size else img_rgb


# ── Validated metrics from the training reports ──────────────────────────────
def load_metrics(task: str) -> Dict:
    """Cross-validated accuracy for a task, read from report.md (fallback cv_summary.json)."""
    task_dir = HEALTH_DIR / task
    mean = std = None
    source = None
    report = task_dir / "report" / "report.md"
    if report.exists():
        m = re.search(
            r"^\|\s*Accuracy\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|",
            report.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if m:
            mean, std = float(m.group(1)), float(m.group(2))
            source = str(report.relative_to(PROJECT_ROOT))
    summary = task_dir / "cv_summary.json"
    n_folds = None
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        n_folds = len(data.get("per_fold", {})) or None
        if mean is None:
            acc = data.get("summary", {}).get("frame_level_accuracy", {})
            if "mean" in acc:
                mean, std = float(acc["mean"]), float(acc.get("std", 0.0))
                source = str(summary.relative_to(PROJECT_ROOT))
    if mean is None:
        return {"available": False}
    return {
        "available": True,
        "accuracy_mean": mean,
        "accuracy_std": std,
        "n_folds": n_folds or MAX_FOLDS,
        "low_reliability": mean < LOW_RELIABILITY_ACC,
        "source": source,
        "text": f"{mean*100:.1f}% ± {std*100:.1f} ({n_folds or MAX_FOLDS}-fold cross-validation)",
    }


# Report figures shown in the app (rebuilt by scripts/build_health_reports.py) -> button label.
# The per-fold Grad-CAM figure cannot be rebuilt without the original images and is not listed.
REPORT_FIGURES = {
    "0_cv_per_fold": "Score per fold",
    "2_confusion_matrix": "Confusion matrix",
    "3_roc_curves": "ROC curves",
    "4_pr_curves": "Precision-recall",
    "5_per_class_metrics": "Per-class scores",
    "6_reliability": "Calibration",
}


def report_figures(task: str) -> List[Tuple[str, Path]]:
    """(label, path) of the report figures available for a task."""
    d = HEALTH_DIR / task / "report"
    return [(label, d / f"{stem}.png") for stem, label in REPORT_FIGURES.items()
            if (d / f"{stem}.png").exists()]


# ── Ensemble ─────────────────────────────────────────────────────────────────
class HealthCNN:
    """Lazy-loading 5-fold EfficientNet-B3 ensemble for fatigue, stress and skin."""

    def __init__(
        self,
        folds: Optional[int] = None,
        device: Optional[str] = None,
        window_seconds: float = 10.0,
        models_dir: Optional[Path] = None,
    ):
        self.folds = folds or default_folds()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.models_dir = Path(models_dir) if models_dir else HEALTH_DIR
        self.window_seconds = window_seconds
        self._models: Dict[Tuple[str, int], torch.nn.Module] = {}
        self._meta: Dict[str, Dict] = {}
        self._lock = threading.RLock()
        self._history = {t: deque() for t in STREAM_TASKS}

    # loading
    def checkpoint_path(self, task: str, fold: int) -> Path:
        return self.models_dir / task / f"fold{fold}" / "best.pt"

    def available(self, task: str) -> bool:
        return self.checkpoint_path(task, 1).exists()

    def _model(self, task: str, fold: int) -> torch.nn.Module:
        key = (task, fold)
        with self._lock:
            if key not in self._models:
                from models.health_model import build_model

                ck = torch.load(
                    self.checkpoint_path(task, fold),
                    map_location=self.device,
                    weights_only=False,
                )
                m = build_model(
                    ck["arch"], len(ck["classes"]), pretrained=False,
                    img_size=ck["img_size"],
                )
                m.load_state_dict(ck["state_dict"])
                self._models[key] = m.to(self.device).eval()
                meta = {k: ck[k] for k in ("arch", "classes", "img_size", "mean", "std", "task")}
                if task in self._meta and self._meta[task]["classes"] != meta["classes"]:
                    raise RuntimeError(f"{task}: fold {fold} has different classes")
                self._meta[task] = meta
            return self._models[key]

    def preload(self, folds: Optional[int] = None):
        """Load the checkpoints ahead of time (e.g. in a background thread)."""
        n = max(1, min(MAX_FOLDS, folds or self.folds))
        for task in TASKS:
            if self.available(task):
                for f in range(1, n + 1):
                    self._model(task, f)

    def meta(self, task: str) -> Dict:
        self._model(task, 1)
        return self._meta[task]

    # preprocessing
    def _tensor(self, face_rgb: np.ndarray, task: str) -> torch.Tensor:
        meta = self._meta[task]
        img = face_rgb
        if CROP[task]["grayscale"]:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = np.stack([g, g, g], axis=-1)
        s = meta["img_size"]
        img = np.asarray(Image.fromarray(img).resize((s, s), Image.BILINEAR), np.float32) / 255.0
        img = (img - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
        return torch.from_numpy(img.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)

    def task_input(self, image, task: str, face_box=None) -> Tuple[torch.Tensor, np.ndarray]:
        """Preprocessed tensor and the face crop used for one task."""
        img_rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image
        self.meta(task)
        face = crop_face(img_rgb, face_box, CROP[task]["margin"])
        return self._tensor(face, task), face

    # inference
    def predict(
        self,
        image,
        folds: Optional[int] = None,
        stream: bool = False,
        face_box=None,
        detect: bool = True,
    ) -> Dict:
        """
        image    : PIL image or RGB numpy array (whole photo or frame)
        folds    : folds to ensemble (default: self.folds)
        stream   : smooth fatigue/stress over the last `window_seconds`
        face_box : (x, y, w, h) if the caller already detected the face
        Returns {task: {"label", "confidence", "probs"}, "_face_found": bool}
        """
        n = max(1, min(MAX_FOLDS, folds or self.folds))
        img_rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image
        box = face_box if face_box is not None else (detect_face(img_rgb) if detect else None)
        out = {"_face_found": box is not None, "_folds": n}
        now = time.monotonic()
        with self._lock, torch.no_grad():
            for task in TASKS:
                if not self.available(task):
                    continue
                self.meta(task)
                x = self._tensor(crop_face(img_rgb, box, CROP[task]["margin"]), task)
                probs = [
                    self._model(task, f)(x).softmax(1)[0].cpu().numpy()
                    for f in range(1, n + 1)
                ]
                p = np.mean(probs, axis=0)
                if stream and task in STREAM_TASKS:
                    hist = self._history[task]
                    hist.append((now, p))
                    while hist and now - hist[0][0] > self.window_seconds:
                        hist.popleft()
                    p = np.mean([q for _, q in hist], axis=0)
                classes = self._meta[task]["classes"]
                k = int(p.argmax())
                out[task] = {
                    "label": classes[k],
                    "confidence": float(p[k]),
                    "probs": {c: float(v) for c, v in zip(classes, p)},
                }
        return out

    def reset_stream(self):
        with self._lock:
            for h in self._history.values():
                h.clear()

    # explainability
    def gradcam(
        self, image, task: str, face_box=None, class_idx: Optional[int] = None,
        detect: bool = True,
    ) -> Image.Image:
        """Grad-CAM overlay on the task's face crop, using the fold-1 model."""
        from explainability.gradcam import ClassifierGradCAM, GradCAM

        img_rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image
        box = face_box if face_box is not None else (detect_face(img_rgb) if detect else None)
        with self._lock:
            model = self._model(task, 1)
            x, face = self.task_input(img_rgb, task, box)
            gcam = ClassifierGradCAM(model, target_layer=model.backbone.conv_head)
            try:
                with torch.enable_grad():
                    heatmap = gcam.generate(x, class_idx=class_idx)
            finally:
                gcam.remove_hooks()
        s = self._meta[task]["img_size"]
        return GradCAM.overlay(Image.fromarray(face).resize((s, s)), heatmap)


_shared: Optional[HealthCNN] = None
_shared_lock = threading.Lock()


def get_health_cnn() -> HealthCNN:
    """Process-wide instance, so models are loaded only once."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = HealthCNN()
        return _shared
