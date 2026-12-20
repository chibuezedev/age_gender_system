"""
Common output schema for the two health methods shown side by side:

  A. "cnn"      – learned EfficientNet-B3 models (explainability/health_cnn.py)
  B. "geometry" – MediaPipe landmark rules (explainability/health_markers.py)

    {"fatigue": {"cnn": {...}, "geometry": {...}},
     "stress":  {"cnn": {...}, "geometry": {...}},
     "skin":    {"cnn": {...}, "geometry": {...}}}

Internal keys ("fatigue", "stress", "skin") and model class names
("drowsy", "very_severe", ...) are unchanged; everything shown to the user
goes through the display names below.
"""

from typing import Dict, Optional

MEDICAL_NOTICE = (
    "Not a medical diagnosis. These are experimental estimates from a face "
    "image and must not be used for clinical decisions."
)

# ── Display names (the only condition wording the user sees) ─────────────────
CONDITION_TITLES = {"fatigue": "Fatigue", "stress": "Stress", "skin": "Skin Condition"}
METHOD_NAMES = {"cnn": "Learned model", "geometry": "Facial landmarks"}

# Hover text, skin only: the two skin methods measure different things
METHOD_TOOLTIPS = {
    "skin": {
        "cnn": "Learned model: graded on acne severity",
        "geometry": "Facial landmarks: skin texture and redness",
    },
}

# Learned-model class name -> display label
LABEL_NAMES = {
    "fatigue": {"non_drowsy": "Not fatigued", "drowsy": "Fatigued"},
    "stress": {"not_stressed": "Not stressed", "stressed": "Stressed"},
    "skin": {"mild": "Mild", "moderate": "Moderate", "severe": "Severe",
             "very_severe": "Very severe"},
}

# Raw landmark measures shown under a geometry score (others are not shown)
MEASURE_LABELS = {
    "eye_aspect_ratio": "eye openness",
    "mouth_aspect_ratio": "mouth openness",
    "dark_circles": "dark circles",
}


def display_label(task: str, label: str) -> str:
    """User-facing name of a learned-model class, e.g. ("fatigue", "drowsy") -> "Fatigued"."""
    return LABEL_NAMES.get(task, {}).get(label, label.replace("_", " ").capitalize())

# Geometry values -> schema key and the raw measures behind each score
_GEOMETRY_KEYS = {
    "fatigue": ("fatigue", {"eye_aspect_ratio": "_ear", "mouth_aspect_ratio": "_mar"}),
    "stress": ("stress", {}),
    "skin": ("skin_condition", {"redness": "_skin_redness", "dark_circles": "_dark_circles"}),
}

# Extra geometry indicators kept below the three conditions:
# (key, display label, higher_is_better)
OTHER_GEOMETRY = [
    ("eye_strain", "Eye strain", False),
    ("facial_symmetry", "Facial Symmetry", True),
    ("wellness_score", "Wellness Score", True),
    ("mood_score", "Mood (expression)", True),
    ("hypertension_risk", "Hypertension Risk", False),
]

HYPERTENSION_NOTE = "Experimental – not a blood pressure measurement"

# Why a geometry marker is None (reason codes from health_markers)
UNAVAILABLE_TEXT = {
    "no_face": "Not available – no face detected",
    "face_turned": "Not measurable – face turned",
    "age_unknown": "Not available – age unknown",
    "landmarks_unavailable": "Not available – landmark model not loaded",
    "unavailable": "Not available",
}


def unavailable_text(geometry: Optional[Dict], key: str) -> str:
    """Display text for a geometry marker that has no value."""
    if not geometry:
        return UNAVAILABLE_TEXT["unavailable"]
    code = (geometry.get("_unavailable") or {}).get(key, "unavailable")
    return UNAVAILABLE_TEXT.get(code, UNAVAILABLE_TEXT["unavailable"])


def score_band(score: float) -> str:
    return "Low" if score < 0.4 else "Moderate" if score < 0.7 else "High"


def build_health(
    cnn: Optional[Dict], geometry: Optional[Dict], metrics: Optional[Dict] = None
) -> Dict:
    """Combine CNN predictions, geometry scores and CV metrics into the common schema."""
    metrics = metrics or {}
    out = {}
    for task in ("fatigue", "stress", "skin"):
        entry = {"cnn": None, "geometry": None}

        if cnn and task in cnn:
            c = cnn[task]
            m = metrics.get(task, {})
            entry["cnn"] = {
                "label": c["label"],
                "display_label": display_label(task, c["label"]),
                "confidence": round(float(c["confidence"]), 4),
                "probs": {k: round(float(v), 4) for k, v in c["probs"].items()},
                "method": METHOD_NAMES["cnn"],
                "validated_accuracy": m.get("text"),
                "low_reliability": bool(m.get("low_reliability", False)),
                "face_found": bool(cnn.get("_face_found", True)),
                "folds": cnn.get("_folds"),
            }

        if geometry:
            key, raw = _GEOMETRY_KEYS[task]
            score = geometry.get(key)
            entry["geometry"] = {
                "label_or_score": None if score is None else round(float(score), 4),
                "band": None if score is None else score_band(float(score)),
                "unavailable": None if score is not None else unavailable_text(geometry, key),
                "method_name": METHOD_NAMES["geometry"],
                "measures": {name: geometry.get(src) for name, src in raw.items()},
                "method": geometry.get("_method", "landmarks"),
            }
        out[task] = entry
    return out


def other_geometry(geometry: Optional[Dict]) -> Dict:
    """Extra geometry indicators as percentages (None when not available),
    plus emotion, risk label and a display note for each missing marker."""
    g = geometry or {}
    out, notes = {}, {}
    for key, _, _ in OTHER_GEOMETRY:
        v = g.get(key)
        out[key] = None if v is None else round(float(v) * 100, 1)
        if v is None:
            notes[key] = unavailable_text(geometry, key)
    out["top_emotion"] = g.get("top_emotion")
    out["hypertension_risk_label"] = g.get("hypertension_risk_label")
    out["notes"] = notes
    # Set when the whole facial-landmark method has no result (e.g. no face detected)
    method = g.get("_method")
    out["unavailable_all"] = (
        None if method == "landmarks"
        else UNAVAILABLE_TEXT.get(method, UNAVAILABLE_TEXT["unavailable"])
    )
    return out


def cnn_text(c: Optional[Dict]) -> str:
    """Short one-line description of a CNN result, e.g. 'Fatigued (81%)'."""
    if not c:
        return "unavailable"
    return f"{c['display_label']} ({c['confidence']*100:.0f}%)"


def probs_text(task: str, c: Optional[Dict]) -> str:
    """Class probabilities with display labels, e.g. 'Not fatigued 0.56, Fatigued 0.44'."""
    if not c:
        return ""
    return ", ".join(f"{display_label(task, k)} {v:.2f}" for k, v in c["probs"].items())


def measures_text(g: Optional[Dict]) -> str:
    """Landmark measures behind a geometry score, e.g. 'eye openness 0.30'."""
    if not g:
        return ""
    return " · ".join(
        f"{MEASURE_LABELS[k]} {v:.2f}" for k, v in g.get("measures", {}).items()
        if k in MEASURE_LABELS and isinstance(v, (int, float))
    )


def geometry_text(g: Optional[Dict]) -> str:
    if not g:
        return "unavailable"
    if g.get("label_or_score") is None:
        return g.get("unavailable") or UNAVAILABLE_TEXT["unavailable"]
    return f"{g['band']} ({g['label_or_score']*100:.0f}%)"


def other_marker_text(other: Dict, key: str) -> str:
    """One 'other' indicator for text output, e.g. '82%' or 'Not measurable – face turned'."""
    v = other.get(key)
    if v is None:
        return other.get("notes", {}).get(key, UNAVAILABLE_TEXT["unavailable"])
    if key == "hypertension_risk":
        return f"{other.get('hypertension_risk_label')} ({v:.0f}%) – {HYPERTENSION_NOTE}"
    return f"{v:.0f}%"
