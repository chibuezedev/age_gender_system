"""
Health Marker Detection using Facial Landmarks.

Rule-based indicators using MediaPipe Face Mesh + OpenCV only.
No TensorFlow or DeepFace required.

Health Markers Detected:
1. Fatigue           - Eye Aspect Ratio (EAR) + mouth opening (yawn)
2. Stress            - Brow lowering (brow to upper eyelid) + lip thinning
3. Skin Condition    - Texture, redness, uniformity, dark circles on landmark-placed
                       cheek / forehead / under-eye patches
4. Eye Strain        - Eye closure + left/right eye asymmetry (higher = worse)
5. Facial Symmetry   - Distances of paired landmarks to the facial midline
                       (None when the head is turned)
6. Wellness Score    - Composite of the five markers above
7. Mood (expression) - P(happy) from the FER+ emotion model
8. Hypertension Risk - Experimental: redness + face proportions + predicted age.
                       Not a blood pressure measurement.

No face found -> every marker is None (see `_unavailable` for the reason).

Several "no change" points are the median of neutral, relaxed, frontal faces
(see NEUTRAL CALIBRATION below). They describe deviation from a typical
neutral face; they have not been validated against stressed, ill or
hypertensive subjects.

References:
- Soukupova & Cech (2016): Real-Time Eye Blink Detection using Facial Landmarks
- Barsoum et al. (2016): Training Deep Networks for Facial Expression
  Recognition with Crowd-Sourced Label Distribution (FER+)
"""

from typing import Dict, Optional

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from explainability.health_schema import score_band

# ── NEUTRAL CALIBRATION ──────────────────────────────────────────────────────
# Median and robust SD (1.4826 x MAD) over 81 neutral, relaxed, frontal adult
# faces (age 18-75) from UTKFace. Faces were selected independently of these
# measures: MediaPipe blendshapes (jaw, smile, brow, blink, squint, press,
# pucker all low), MediaPipe head pose (|yaw| < 5 deg, |pitch| < 12 deg,
# |roll| < 10 deg), FER+ P(neutral) > 0.6, then checked by eye.
# Redness uses the 76 colour photos only (5 were greyscale).
# A term is 0 at or beyond the neutral median and reaches 1.0 at
# SPAN_SDS robust SDs past it.
SPAN_SDS = 3.0
BROW_GAP_NEUTRAL, BROW_GAP_SD = 0.1682, 0.0339    # brow-to-upper-lid / eye distance
LIP_THICK_NEUTRAL, LIP_THICK_SD = 0.3328, 0.0596  # (|0-13| + |14-17|) / |61-291|
REDNESS_NEUTRAL, REDNESS_SD = 15.21, 5.91         # mean LAB A on cheek+forehead - 128
FACE_RATIO_NEUTRAL, FACE_RATIO_SD = 0.8646, 0.0427  # |234-454| / |10-152|
# symmetry = 1 - gain * asymmetry; gain puts the 95th-percentile frontal
# calibration face (asymmetry 0.074) at 0.8
SYMMETRY_GAIN = 2.70
MAX_HEAD_TURN = 0.08     # nose-tip offset / face width above which symmetry is None
                         # (2 of the 81 frontal calibration faces exceed it)

# Reason codes for markers that cannot be computed (texts in health_schema)
NO_FACE, FACE_TURNED, AGE_UNKNOWN, UNAVAILABLE, NO_LANDMARK_MODEL = (
    "no_face", "face_turned", "age_unknown", "unavailable", "landmarks_unavailable")

MARKER_KEYS = ("fatigue", "stress", "skin_condition", "eye_strain", "facial_symmetry",
               "wellness_score", "mood_score", "top_emotion",
               "hypertension_risk", "hypertension_risk_label")


def _span(neutral_sd: float) -> float:
    return SPAN_SDS * neutral_sd


class FacialLandmarkAnalyzer:
    """Analyzes facial landmarks using MediaPipe Face Mesh."""

    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    LEFT_BROW = [336, 296, 334, 293, 300]
    RIGHT_BROW = [70, 63, 105, 66, 107]
    # Upper-eyelid centre of the same eye as each brow list
    LEFT_UPPER_LID = 386   # eye 362-263, under LEFT_BROW
    RIGHT_UPPER_LID = 159  # eye 33-133, under RIGHT_BROW
    # Inner-lip vertical pairs (13-14, 82-87, 312-317), then corners (61, 291)
    MOUTH = [13, 14, 82, 87, 312, 317, 61, 291]
    SYMMETRY_PAIRS = [(33, 263), (130, 359), (70, 300), (61, 291), (234, 454)]

    def __init__(self):
        self._mp_available = False

        try:
            import os
            import urllib.request

            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = "face_landmarker.task"
            if not os.path.exists(model_path):
                print("[MediaPipe] Downloading face landmarker model...")
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                    model_path,
                )

            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
                num_faces=1,
            )
            self._detector = vision.FaceLandmarker.create_from_options(options)
            self._mp_available = True
            self._mp = mp
            self._vision = vision
            print("[MediaPipe] Face Landmarker ready.")
        except Exception as e:
            print(f"[MediaPipe] Not available: {e}. Facial-landmark markers disabled.")

    def get_landmarks(self, img_np: np.ndarray) -> Optional[list]:

        if not self._mp_available:
            return None
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
            result = self._detector.detect(mp_image)
            if not result.face_landmarks:
                return None
            H, W = img_np.shape[:2]
            lms = result.face_landmarks[0]
            return [(lm.x * W, lm.y * H) for lm in lms]
        except Exception as e:
            print(f"[MediaPipe] Detection error: {e}")
            return None

    @staticmethod
    def level(landmarks) -> np.ndarray:
        """Landmarks rotated so the eye-corner line 33-263 is horizontal (origin at 33)."""
        pts = np.asarray(landmarks, dtype=np.float64)
        d = pts[263] - pts[33]
        a = -np.arctan2(d[1], d[0])
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return (pts - pts[33]) @ rot.T

    @staticmethod
    def eye_distance(landmarks) -> float:
        """Outer eye-corner distance |33-263|, the scale for brow, symmetry and patches."""
        pts = np.asarray(landmarks, dtype=np.float64)
        return max(float(np.linalg.norm(pts[263] - pts[33])), 1e-6)

    @staticmethod
    def eye_aspect_ratio(landmarks, eye_indices):
        pts = [np.array(landmarks[i]) for i in eye_indices]
        A = np.linalg.norm(pts[1] - pts[5])
        B = np.linalg.norm(pts[2] - pts[4])
        C = np.linalg.norm(pts[0] - pts[3])
        return (A + B) / (2.0 * C) if C > 1e-6 else 0.3

    @staticmethod
    def mouth_aspect_ratio(landmarks, mouth_indices):
        pts = [np.array(landmarks[i]) for i in mouth_indices]
        v = (
            np.linalg.norm(pts[0] - pts[1])
            + np.linalg.norm(pts[2] - pts[3])
            + np.linalg.norm(pts[4] - pts[5])
        ) / 3.0
        h = np.linalg.norm(pts[6] - pts[7])
        return v / h if h > 1e-6 else 0.0

    @classmethod
    def brow_lid_gap(cls, landmarks) -> float:
        """Mean vertical brow-to-upper-eyelid distance (eyes level) / eye distance."""
        p = cls.level(landmarks)
        left = p[cls.LEFT_UPPER_LID][1] - np.mean(p[cls.LEFT_BROW][:, 1])
        right = p[cls.RIGHT_UPPER_LID][1] - np.mean(p[cls.RIGHT_BROW][:, 1])
        return float((left + right) / 2.0) / cls.eye_distance(landmarks)

    @staticmethod
    def lip_thickness(landmarks) -> float:
        """(upper lip |0-13| + lower lip |14-17|) / mouth width |61-291|."""
        p = np.asarray(landmarks, dtype=np.float64)
        width = max(float(np.linalg.norm(p[61] - p[291])), 1e-6)
        upper = np.linalg.norm(p[0] - p[13])
        lower = np.linalg.norm(p[14] - p[17])
        return float(upper + lower) / width

    @classmethod
    def head_turn(cls, landmarks) -> float:
        """Nose-tip (4) offset from the midpoint of 234-454, / face width (eyes level)."""
        p = cls.level(landmarks)
        width = max(abs(p[454][0] - p[234][0]), 1e-6)
        return float(abs(p[4][0] - (p[234][0] + p[454][0]) / 2.0) / width)

    @classmethod
    def symmetry_asymmetry(cls, landmarks) -> float:
        """Mean |left - right| distance to the 168-152 midline, / eye distance."""
        p = cls.level(landmarks)
        top, chin = p[168], p[152]
        dy = chin[1] - top[1]
        slope = (chin[0] - top[0]) / dy if abs(dy) > 1e-6 else 0.0

        def to_midline(q):
            return abs(q[0] - (top[0] + (q[1] - top[1]) * slope))

        iod = cls.eye_distance(landmarks)
        diffs = [abs(to_midline(p[a]) - to_midline(p[b])) / iod for a, b in cls.SYMMETRY_PAIRS]
        return float(np.mean(diffs))

    @classmethod
    def facial_symmetry(cls, landmarks) -> Optional[float]:
        """0-1 symmetry, or None when the head is turned more than MAX_HEAD_TURN."""
        if cls.head_turn(landmarks) > MAX_HEAD_TURN:
            return None
        asym = cls.symmetry_asymmetry(landmarks)
        return float(np.clip(1.0 - SYMMETRY_GAIN * asym, 0.0, 1.0))

    @classmethod
    def face_ratio(cls, landmarks) -> float:
        """Face width |234-454| / face height |10-152|, eyes level."""
        p = cls.level(landmarks)
        return float(abs(p[454][0] - p[234][0]) / max(abs(p[152][1] - p[10][1]), 1.0))


class SkinAnalyzer:
    """Skin measures on small landmark-placed patches only.

    Patches (square, sized by the eye distance |33-263|):
      cheeks     centred on 50 (right) and 280 (left), half-size 0.10 x eye distance
      forehead   centred on 151, half-size 0.12 x eye distance
      under-eye  0.12 x eye distance below lower-lid points 145 / 374, half-size 0.05
    Eyes, brows, nostrils and lips fall outside every patch.
    """

    CHEEKS = (50, 280)
    FOREHEAD = 151
    LOWER_LIDS = (145, 374)   # same side as CHEEKS

    @staticmethod
    def _patch(arr, centre, half):
        H, W = arr.shape[:2]
        x0, x1 = int(round(centre[0] - half)), int(round(centre[0] + half))
        y0, y1 = int(round(centre[1] - half)), int(round(centre[1] + half))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        return arr[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None

    @classmethod
    def patch_boxes(cls, landmarks):
        """{name: (centre, half)} for every patch, in image coordinates."""
        p = np.asarray(landmarks, dtype=np.float64)
        iod = FacialLandmarkAnalyzer.eye_distance(landmarks)
        u = (p[263] - p[33]) / iod
        down = np.array([-u[1], u[0]])
        boxes = {
            "cheek_r": (p[cls.CHEEKS[0]], 0.10 * iod),
            "cheek_l": (p[cls.CHEEKS[1]], 0.10 * iod),
            "forehead": (p[cls.FOREHEAD], 0.12 * iod),
            "undereye_r": (p[cls.LOWER_LIDS[0]] + down * 0.12 * iod, 0.05 * iod),
            "undereye_l": (p[cls.LOWER_LIDS[1]] + down * 0.12 * iod, 0.05 * iod),
        }
        return boxes

    @classmethod
    def raw(cls, img_np: np.ndarray, landmarks) -> Optional[Dict[str, float]]:
        """Uncalibrated patch measures: redness (A - 128), texture, L std, dark-circle gap."""
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB).astype(np.float32)
        L, A = lab[:, :, 0], lab[:, :, 1]
        detail = np.abs(L - cv2.GaussianBlur(L, (5, 5), 0))
        boxes = cls.patch_boxes(landmarks)
        skin = [b for k, b in boxes.items() if not k.startswith("undereye")]

        a_px, tex, stds = [], [], []
        for c, h in skin:
            pa, pl, pd = cls._patch(A, c, h), cls._patch(L, c, h), cls._patch(detail, c, h)
            if pa is None or pa.size < 4:
                continue
            a_px.append(pa.ravel())
            tex.append(float(pd.mean()))
            stds.append(float(pl.std()))
        if not a_px:
            return None

        gaps = []
        for cheek, under in (("cheek_r", "undereye_r"), ("cheek_l", "undereye_l")):
            pc, pu = cls._patch(L, *boxes[cheek]), cls._patch(L, *boxes[under])
            if pc is not None and pu is not None and pc.size and pu.size:
                gaps.append(float(pc.mean()) - float(pu.mean()))

        return {
            "redness_a": float(np.concatenate(a_px).mean()) - 128.0,
            "texture": float(np.mean(tex)),
            "l_std": float(np.mean(stds)),
            "dark_gap": float(np.mean(gaps)) if gaps else 0.0,
        }

    @classmethod
    def analyze(cls, img_np: np.ndarray, landmarks) -> Optional[Dict[str, float]]:
        r = cls.raw(img_np, landmarks)
        if r is None:
            return None
        texture = r["texture"] / 30.0
        redness = (r["redness_a"] - REDNESS_NEUTRAL) / _span(REDNESS_SD)
        uniformity = 1.0 - min(r["l_std"] / 50.0, 1.0)
        dark_circles = max(0.0, r["dark_gap"] / 50.0)
        return {
            "texture": float(np.clip(texture, 0, 1)),
            "redness": float(np.clip(redness, 0, 1)),
            "uniformity": float(np.clip(uniformity, 0, 1)),
            "dark_circles": float(np.clip(dark_circles, 0, 1)),
        }


class MoodDetector:
    """
    Facial-expression model: FER+ (emotion-ferplus-8.onnx) run with OpenCV DNN.
    8 classes: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt.
    Downloads the ONNX model (~35MB) on first use.

    Reports the expression only: mood_score = P(happy). It is not a measure
    of how the person feels.

    Reference: Barsoum et al. 2016, FER+ relabelling of FER2013.
    """

    EMOTIONS = [
        "neutral",
        "happy",
        "surprise",
        "sad",
        "angry",
        "disgust",
        "fear",
        "contempt",
    ]
    MODEL_URL = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
    MODEL_PATH = "emotion_model.onnx"

    def __init__(self):
        self._available = False
        try:
            import os
            import urllib.request

            import cv2

            if not os.path.exists(self.MODEL_PATH):
                print("[MoodDetector] Downloading emotion model...")
                urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)
                print("[MoodDetector] Download complete.")
            self._net = cv2.dnn.readNetFromONNX(self.MODEL_PATH)
            self._available = True
            print("[MoodDetector] Emotion model loaded.")
        except Exception as e:
            print(f"[MoodDetector] Not available: {e}")

    def predict(self, img_np) -> Optional[dict]:
        """{"mood_score", "top_emotion", "_emotions"}, or None if the model is unavailable."""
        if not self._available:
            return None
        try:
            import cv2

            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            resized = cv2.resize(gray, (64, 64))
            img_array = resized.astype(np.float32)
            img_array = img_array.reshape(1, 1, 64, 64)
            self._net.setInput(img_array)

            output = self._net.forward()  # shape (1, 8)
            scores = output[0]

            scores = scores - scores.max()
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum()

            emotions = {name: float(probs[i]) for i, name in enumerate(self.EMOTIONS)}
            return {
                "mood_score": round(float(np.clip(emotions["happy"], 0, 1)), 4),
                "top_emotion": max(emotions, key=emotions.get),
                "_emotions": emotions,
            }
        except Exception as e:
            print(f"[MoodDetector] Prediction error: {e}")
            return None


class HypertensionRiskAnalyzer:
    """
    EXPERIMENTAL – not a blood pressure measurement.

    risk = 0.45 x redness + 0.30 x puffiness + 0.25 x age term
      redness    the calibrated skin redness from SkinAnalyzer
      puffiness  face width/height above the neutral median
      age term   (predicted age - 20) / 80
    Banded with health_schema.score_band (Low < 0.4 <= Moderate < 0.7 <= High).
    """

    @staticmethod
    def analyze(landmarks, redness: float, age: Optional[float]) -> Optional[dict]:
        if age is None:
            return None
        ratio = FacialLandmarkAnalyzer.face_ratio(landmarks)
        puffiness = float(np.clip((ratio - FACE_RATIO_NEUTRAL) / _span(FACE_RATIO_SD), 0, 1))
        age_risk = float(np.clip((age - 20) / 80.0, 0, 1))
        risk_score = float(
            np.clip(0.45 * redness + 0.30 * puffiness + 0.25 * age_risk, 0.0, 1.0)
        )
        return {
            "hypertension_risk": round(risk_score, 4),
            "hypertension_risk_label": score_band(risk_score),
            "_puffiness": round(puffiness, 3),
        }


class HealthMarkerDetector:
    """
    Facial-landmark health markers from one face image.
    Every marker is None when no face (or no landmark model) is available.
    """

    # Wellness weights; a marker that is None is left out and the rest re-weighted
    WELLNESS_WEIGHTS = {"fatigue": 0.3, "stress": 0.3, "skin_condition": 0.2,
                        "eye_strain": 0.1, "asymmetry": 0.1}

    def __init__(self):
        self.lm_analyzer = FacialLandmarkAnalyzer()
        self.skin_analyzer = SkinAnalyzer()
        self.mood_detector = MoodDetector()
        self.bp_analyzer = HypertensionRiskAnalyzer()

        if not self.lm_analyzer._mp_available:
            print("[HealthMarkerDetector] MediaPipe not found. Facial-landmark markers disabled.")
            print("Install with: pip install mediapipe")

    def predict(self, pil_image: Image.Image, age: Optional[float] = None) -> Dict:
        """age: the app's predicted age, used only by the hypertension estimate."""
        img_np = np.array(pil_image.convert("RGB"))
        landmarks = self.lm_analyzer.get_landmarks(img_np)
        if landmarks and len(landmarks) >= 468:
            return self._with_landmarks(img_np, landmarks, age)
        reason = NO_FACE if self.lm_analyzer._mp_available else NO_LANDMARK_MODEL
        return self.unavailable(reason)

    @staticmethod
    def unavailable(reason: str) -> Dict:
        out = {k: None for k in MARKER_KEYS}
        out.update({"_ear": None, "_mar": None, "_dark_circles": None, "_skin_redness": None,
                    "_unavailable": {k: reason for k in MARKER_KEYS}, "_method": reason})
        return out

    def _with_landmarks(self, img_np, landmarks, age):
        lm = self.lm_analyzer
        missing = {}

        # Fatigue — EAR
        left_ear = lm.eye_aspect_ratio(landmarks, lm.LEFT_EYE)
        right_ear = lm.eye_aspect_ratio(landmarks, lm.RIGHT_EYE)
        avg_ear = (left_ear + right_ear) / 2.0
        fatigue_ear = float(np.clip((0.35 - avg_ear) / 0.20, 0.0, 1.0))
        mar = lm.mouth_aspect_ratio(landmarks, lm.MOUTH)
        yawn = float(np.clip((mar - 0.40) / 0.15, 0.0, 1.0))
        fatigue = float(np.clip(0.7 * fatigue_ear + 0.3 * yawn, 0.0, 1.0))

        # Stress — brow lowered towards the upper eyelid + lips thinner than neutral
        brow_gap = lm.brow_lid_gap(landmarks)
        stress_brow = float(np.clip((BROW_GAP_NEUTRAL - brow_gap) / _span(BROW_GAP_SD), 0.0, 1.0))
        lip_thick = lm.lip_thickness(landmarks)
        stress_lip = float(np.clip((LIP_THICK_NEUTRAL - lip_thick) / _span(LIP_THICK_SD), 0.0, 1.0))
        stress = float(np.clip(0.6 * stress_brow + 0.4 * stress_lip, 0.0, 1.0))

        # Skin — landmark-placed patches only
        skin = self.skin_analyzer.analyze(img_np, landmarks)
        if skin is None:
            skin_condition = None
            missing["skin_condition"] = UNAVAILABLE
        else:
            skin_condition = float(
                np.clip(
                    0.4 * skin["texture"]
                    + 0.3 * skin["redness"]
                    + 0.2 * (1 - skin["uniformity"])
                    + 0.1 * skin["dark_circles"],
                    0.0,
                    1.0,
                )
            )

        # Eye strain (higher = worse)
        ear_asym = abs(left_ear - right_ear) / max(avg_ear, 0.01)
        eye_strain = float(
            np.clip(0.6 * fatigue_ear + 0.4 * min(ear_asym * 2, 1.0), 0.0, 1.0)
        )

        # Symmetry — None when the head is turned
        turn = lm.head_turn(landmarks)
        symmetry = lm.facial_symmetry(landmarks)
        if symmetry is None:
            missing["facial_symmetry"] = FACE_TURNED

        # Wellness — weighted over the markers that exist
        parts = {"fatigue": fatigue, "stress": stress, "skin_condition": skin_condition,
                 "eye_strain": eye_strain,
                 "asymmetry": None if symmetry is None else 1.0 - symmetry}
        used = {k: v for k, v in parts.items() if v is not None}
        total_w = sum(self.WELLNESS_WEIGHTS[k] for k in used)
        wellness = float(np.clip(
            1.0 - sum(self.WELLNESS_WEIGHTS[k] * v for k, v in used.items()) / total_w, 0.0, 1.0))

        mood = self.mood_detector.predict(img_np)
        if mood is None:
            missing["mood_score"] = missing["top_emotion"] = UNAVAILABLE

        bp = None if skin is None else self.bp_analyzer.analyze(landmarks, skin["redness"], age)
        if bp is None:
            reason = AGE_UNKNOWN if age is None else UNAVAILABLE
            missing["hypertension_risk"] = missing["hypertension_risk_label"] = reason

        def r(v, n=4):
            return None if v is None else round(v, n)

        return {
            "fatigue": r(fatigue),
            "stress": r(stress),
            "skin_condition": r(skin_condition),
            "eye_strain": r(eye_strain),
            "facial_symmetry": r(symmetry),
            "wellness_score": r(wellness),
            "mood_score": mood["mood_score"] if mood else None,
            "top_emotion": mood["top_emotion"] if mood else None,
            "hypertension_risk": bp["hypertension_risk"] if bp else None,
            "hypertension_risk_label": bp["hypertension_risk_label"] if bp else None,
            "_ear": round(avg_ear, 3),
            "_mar": round(mar, 3),
            "_dark_circles": r(skin["dark_circles"], 3) if skin else None,
            "_skin_redness": r(skin["redness"], 3) if skin else None,
            "_stress_brow": round(stress_brow, 3),
            "_stress_lip": round(stress_lip, 3),
            "_head_turn": round(turn, 3),
            "_unavailable": missing,
            "_method": "landmarks",
        }


if __name__ == "__main__":
    detector = HealthMarkerDetector()
    dummy = Image.fromarray(np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8))
    scores = detector.predict(dummy, age=35.0)
    for k, v in scores.items():
        if not k.startswith("_"):
            print(f"  {k:<24}: {v}")
