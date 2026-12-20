"""
Shared face crop for photo analysis.

Camera captures and uploaded photos go through this same code, so every
model (age/gender, learned health models, facial geometry) sees the same face:
OpenCV Haar detector, largest face, 20% padding, clamped to the image.
If no face is found, the whole image is analysed.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5
MIN_SIZE = (80, 80)
PAD_FRACTION = 0.2

NO_FACE_MESSAGE = "No face detected – analysing full image"
FACE_FOUND_MESSAGE = "Face detected – analysing the cropped face"

Box = Tuple[int, int, int, int]


@dataclass
class FaceCrop:
    """The image the models analyse, and where the face is."""

    image: Image.Image                         # padded face crop, or the full image
    found: bool                                # was a face detected?
    face_box: Optional[Box] = None             # (x, y, w, h) of the face inside `image`
    crop_box: Optional[Box] = None             # (x1, y1, x2, y2) of `image` in the source
    source_size: Optional[Tuple[int, int]] = None  # (width, height) of the source

    @property
    def message(self) -> str:
        return FACE_FOUND_MESSAGE if self.found else NO_FACE_MESSAGE


def detect_largest_face(img: np.ndarray, is_bgr: bool = False) -> Optional[Box]:
    """Largest Haar face (x, y, w, h) in an RGB (or BGR) uint8 image, or None."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=SCALE_FACTOR, minNeighbors=MIN_NEIGHBORS, minSize=MIN_SIZE
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


def padded_box(box: Box, shape, pad_fraction: float = PAD_FRACTION) -> Box:
    """Face box grown by `pad_fraction` of its smaller side, clamped to the image."""
    x, y, w, h = box
    pad = int(min(w, h) * pad_fraction)
    fh, fw = shape[:2]
    return max(0, x - pad), max(0, y - pad), min(fw, x + w + pad), min(fh, y + h + pad)


def crop_from_box(img: np.ndarray, box: Optional[Box], is_bgr: bool = False) -> FaceCrop:
    """Crop an already-detected face; the whole image if `box` is None."""
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if is_bgr else img
    if box is None:
        return FaceCrop(Image.fromarray(rgb), False, None, None, (w, h))
    x1, y1, x2, y2 = padded_box(box, img.shape)
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return FaceCrop(Image.fromarray(rgb), False, None, None, (w, h))
    bx, by, bw, bh = box
    return FaceCrop(
        Image.fromarray(np.ascontiguousarray(crop)),
        True,
        (bx - x1, by - y1, bw, bh),
        (x1, y1, x2, y2),
        (w, h),
    )


def crop_face(image, is_bgr: bool = False) -> FaceCrop:
    """Detect the largest face in a PIL image or numpy array and crop it with padding."""
    if isinstance(image, Image.Image):
        img = np.asarray(image.convert("RGB"))
        is_bgr = False
    else:
        img = image
    return crop_from_box(img, detect_largest_face(img, is_bgr=is_bgr), is_bgr=is_bgr)


def outline(face: FaceCrop, source: Image.Image, color=(0, 255, 100)) -> Image.Image:
    """Copy of the source image with the analysed region outlined."""
    img = np.array(source.convert("RGB"))
    if face.found and face.crop_box is not None:
        x1, y1, x2, y2 = face.crop_box
        thick = max(2, int(round(max(img.shape[:2]) / 200)))
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), color, thick)
    return Image.fromarray(img)
