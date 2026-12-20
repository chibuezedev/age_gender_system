"""
Desktop GUI for Age/Gender/Health Prediction System.

Features:
  - Upload or capture facial image
  - Run CNN-Transformer predictions
  - Display age, gender, health markers
  - Grad-CAM and attention heatmap visualisation
  - Exportable results
"""

import json
import os
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).parent.parent))

from explainability.health_schema import (  # noqa: E402
    CONDITION_TITLES,
    HYPERTENSION_NOTE,
    MEDICAL_NOTICE,
    METHOD_TOOLTIPS,
    METHOD_NAMES,
    OTHER_GEOMETRY,
    build_health,
    measures_text,
    other_geometry,
)
from gui.narrator import LLMExplainer, VoiceNarrator  # noqa: E402


WINDOW_TITLE = "Age & Gender Prediction System"
WINDOW_BG = "#1A1A2E"
CARD_BG = "#16213E"
ACCENT = "#0F3460"
HIGHLIGHT = "#E94560"
TEXT_LIGHT = "#EAEAEA"
TEXT_DIM = "#9CA3AF"
FONT_TITLE = ("Segoe UI", 18, "bold")
FONT_LABEL = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI", 11, "bold")
FONT_RESULT = ("Segoe UI", 14, "bold")
IMG_SIZE = (200, 200)
CONFIG_FILE = Path(__file__).parent.parent / "config.json"


class ModelBackend:
    """Handles model loading and inference."""

    def __init__(self):
        self.model = None
        self.device = None
        self.transform = None
        self._loaded = False
        self._geometry = None

    def load(self, checkpoint_path: str) -> bool:
        """Load model from checkpoint. Returns True on success."""
        import torch
        from torchvision import transforms

        from models.cnn_transformer_model import build_model

        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = build_model(pretrained=False).to(self.device)
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            self._loaded = True
            return True
        except Exception as exc:
            print(f"[ModelBackend] Load error: {exc}")
            return False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def predict(self, image) -> dict:
        """
        Run full inference on a face.

        image: a FaceCrop (from face_crop.crop_face or a camera capture), or a
               PIL image, which is face-cropped here first. Every model
               (age/gender, learned health models, geometry) sees the same crop.
        Returns dict with age, gender, health, gradcam_overlay.
        """
        import torch

        from explainability.face_crop import FaceCrop, crop_face
        from explainability.gradcam import GradCAM, attention_map_to_heatmap

        face = image if isinstance(image, FaceCrop) else crop_face(image)
        img_rgb = face.image.convert("RGB")
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)

        gcam = GradCAM(self.model, target_layer=self.model.cnn_features[-1])
        heatmap = gcam.generate(tensor.clone(), target="age")
        overlay_age = gcam.overlay(img_rgb.resize((224, 224)), heatmap)
        gcam.remove_hooks()

        gcam2 = GradCAM(self.model, target_layer=self.model.cnn_features[-1])
        heatmap2 = gcam2.generate(tensor.clone(), target="gender", gender_class=0)
        overlay_gen = gcam2.overlay(img_rgb.resize((224, 224)), heatmap2)
        gcam2.remove_hooks()

        with torch.no_grad():
            # The model's third output (pseudo-health head, trained on labels
            # derived from age) is deliberately ignored.
            age_pred, gender_logits, _ = self.model(tensor)

        age = float(age_pred.item())
        gender_idx = int(gender_logits.argmax(dim=1).item())
        gender_label = "Female" if gender_idx == 1 else "Male"
        gender_conf = float(torch.softmax(gender_logits, dim=1)[0, gender_idx].item())

        rollout = self.model.get_attention_rollout()
        attn_map = attention_map_to_heatmap(rollout)
        attn_overlay = GradCAM.overlay(img_rgb.resize((224, 224)), attn_map, alpha=0.5)

        # Method B: facial geometry (MediaPipe landmarks)
        geometry = None
        try:
            geometry = self.geometry_detector().predict(img_rgb, age=age)
        except Exception as e:
            print(f"[Geometry] Health marker error: {e}")

        # Method A: learned EfficientNet-B3 models (full fold ensemble)
        cnn, gradcam_health = None, {}
        try:
            from explainability.health_cnn import TASKS, get_health_cnn

            hc = get_health_cnn()
            # Same crop and face box as the other models; no second detection
            box = face.face_box
            cnn = hc.predict(img_rgb, face_box=box, detect=False)
            for task in TASKS:
                if task in cnn:
                    gradcam_health[task] = hc.gradcam(img_rgb, task, face_box=box, detect=False)
        except Exception as e:
            print(f"[HealthCNN] Error: {e}")

        return {
            "face_found": face.found,
            "face_message": face.message,
            "age": round(age, 1),
            "gender": gender_label,
            "gender_confidence": round(gender_conf * 100, 1),
            "health": build_health(cnn, geometry, self.health_metrics()),
            "other_markers": other_geometry(geometry),
            "gradcam_age": overlay_age,
            "gradcam_gender": overlay_gen,
            "attn_overlay": attn_overlay,
            "gradcam_health": gradcam_health,
        }

    def geometry_detector(self):
        if self._geometry is None:
            from explainability.health_markers import HealthMarkerDetector

            self._geometry = HealthMarkerDetector()
        return self._geometry

    @staticmethod
    def health_metrics() -> dict:
        from explainability.health_cnn import TASKS, load_metrics

        return {t: load_metrics(t) for t in TASKS}


class HealthBar(tk.Frame):
    """Animated progress bar for a health marker."""

    def __init__(self, parent, label: str, higher_is_better: bool = False,
                 caption: str = "", **kwargs):
        super().__init__(parent, bg=CARD_BG, **kwargs)
        self.label_text = label
        self.higher_is_better = higher_is_better
        self.caption = caption
        self._build()

    def _build(self):
        tk.Label(
            self,
            text=self.label_text,
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            anchor="w",
        ).pack(fill="x")
        row = tk.Frame(self, bg=CARD_BG)
        row.pack(fill="x")
        self.bar_bg = tk.Canvas(row, height=8, bg="#2D3748", highlightthickness=0)
        self.bar_bg.pack(side="left", fill="x", expand=True, pady=2)
        self.bar_fg = None
        self.val_label = tk.Label(
            row, text="—", font=FONT_LABEL, bg=CARD_BG, fg=TEXT_LIGHT, width=5
        )
        self.val_label.pack(side="right", padx=(6, 0))
        self.note_label = tk.Label(
            self, text=self.caption, font=("Segoe UI", 8), bg=CARD_BG, fg=TEXT_DIM,
            anchor="w", justify="left", wraplength=380,
        )
        self.note_label.pack(fill="x")

    def set_value(self, pct: Optional[float], note: str = ""):
        """pct: 0-100, or None with a note saying why the marker is not available."""
        self.bar_bg.delete("all")
        if pct is None:
            self.val_label.config(text="—")
            self.note_label.config(text=note or "Not available")
            return
        self.bar_bg.update_idletasks()
        w = self.bar_bg.winfo_width()
        bad = 100 - pct if self.higher_is_better else pct
        color = "#48BB78" if bad < 40 else "#F6AD55" if bad < 70 else "#FC8181"
        self.bar_bg.create_rectangle(
            0, 0, int(w * pct / 100), 8, fill=color, outline=""
        )
        self.val_label.config(text=f"{pct:.0f}%")
        self.note_label.config(text=self.caption)


class Tooltip:
    """Small hover tooltip for a frame (and everything inside it)."""

    def __init__(self, widget: tk.Widget, text: str):
        self.widget, self.text, self.tip = widget, text, None
        self._bind(widget)

    def _bind(self, w):
        w.bind("<Enter>", self._show, add="+")
        w.bind("<Leave>", self._leave, add="+")
        for child in w.winfo_children():
            self._bind(child)

    def _inside(self) -> bool:
        x, y = self.widget.winfo_pointerxy()
        w = self.widget.winfo_containing(x, y)
        while w is not None:
            if w is self.widget:
                return True
            w = w.master
        return False

    def _show(self, _event=None):
        if self.tip is not None:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, font=("Segoe UI", 9), bg="#FFFBE6", fg="#1A1A1A",
                 relief="solid", bd=1, padx=6, pady=3).pack()

    def _leave(self, _event=None):
        # Moving between child widgets fires <Leave>; hide only once the pointer is outside
        self.widget.after(30, lambda: None if self._inside() else self.hide())

    def hide(self):
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class ConditionCard(tk.Frame):
    """One condition with both methods side by side: learned model | geometry."""

    WARN = "#F6AD55"

    def __init__(self, parent, task: str, metrics: dict, **kwargs):
        super().__init__(parent, bg=CARD_BG, **kwargs)
        self.task = task
        tk.Label(
            self, text=CONDITION_TITLES[task], font=FONT_BOLD, bg=CARD_BG,
            fg=TEXT_LIGHT, anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="ew")
        self.columnconfigure(0, weight=1, uniform="m")
        self.columnconfigure(1, weight=1, uniform="m")

        # Method A: learned model
        left = tk.Frame(self, bg="#1B2A4A", padx=8, pady=6)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 3))
        tk.Label(left, text=METHOD_NAMES["cnn"], font=("Segoe UI", 9, "bold"),
                 bg="#1B2A4A", fg=TEXT_DIM, anchor="w").pack(fill="x")
        self.cnn_value = tk.Label(left, text="—", font=FONT_BOLD, bg="#1B2A4A",
                                  fg=TEXT_LIGHT, anchor="w")
        self.cnn_value.pack(fill="x", pady=(2, 0))
        self.cnn_note = tk.Label(left, text="", font=("Segoe UI", 8), bg="#1B2A4A",
                                 fg=TEXT_DIM, anchor="w", wraplength=190, justify="left")
        self.cnn_note.pack(fill="x")
        acc = metrics.get("text") if metrics.get("available") else "not available"
        tk.Label(left, text=f"Validated accuracy: {acc}", font=("Segoe UI", 8),
                 bg="#1B2A4A", fg=TEXT_DIM, anchor="w", wraplength=190,
                 justify="left").pack(fill="x")
        if metrics.get("low_reliability"):
            tk.Label(left, text="⚠ Low reliability", font=("Segoe UI", 8, "bold"),
                     bg="#1B2A4A", fg=self.WARN, anchor="w").pack(fill="x")

        # Method B: facial geometry
        right = tk.Frame(self, bg="#1B2A4A", padx=8, pady=6)
        right.grid(row=1, column=1, sticky="nsew", padx=(3, 0))
        tk.Label(right, text=METHOD_NAMES["geometry"], font=("Segoe UI", 9, "bold"),
                 bg="#1B2A4A", fg=TEXT_DIM, anchor="w").pack(fill="x")
        self.geo_value = tk.Label(right, text="—", font=FONT_BOLD, bg="#1B2A4A",
                                  fg=TEXT_LIGHT, anchor="w")
        self.geo_value.pack(fill="x", pady=(2, 0))
        self.geo_bar = tk.Canvas(right, height=8, bg="#2D3748", highlightthickness=0)
        self.geo_bar.pack(fill="x", pady=(2, 0))
        self.geo_note = tk.Label(right, text="", font=("Segoe UI", 8), bg="#1B2A4A",
                                 fg=TEXT_DIM, anchor="w", wraplength=190, justify="left")
        self.geo_note.pack(fill="x")

        # The two skin methods measure different things: say so on hover only
        tips = METHOD_TOOLTIPS.get(task, {})
        self.tooltips = [Tooltip(frame, tips[m]) for frame, m in ((left, "cnn"), (right, "geometry"))
                         if m in tips]

    def set_result(self, entry: dict):
        c = entry.get("cnn")
        if c:
            self.cnn_value.config(
                text=f"{c['display_label']} — {c['confidence']*100:.0f}%"
            )
            note = f"{c.get('folds') or ''}-fold ensemble".lstrip("-")
            if not c.get("face_found", True):
                note += " · no face found, whole image used"
            self.cnn_note.config(text=note)
        else:
            self.cnn_value.config(text="unavailable")
            self.cnn_note.config(text="")

        g = entry.get("geometry")
        self.geo_bar.delete("all")
        if g and g.get("label_or_score") is None:
            self.geo_value.config(text=g.get("unavailable") or "Not available")
            self.geo_note.config(text="")
        elif g:
            score = g["label_or_score"]
            self.geo_value.config(text=f"{g['band']} — {score*100:.0f}%")
            self.geo_bar.update_idletasks()
            w = self.geo_bar.winfo_width()
            color = "#48BB78" if score < 0.4 else "#F6AD55" if score < 0.7 else "#FC8181"
            self.geo_bar.create_rectangle(0, 0, int(w * score), 8, fill=color, outline="")
            self.geo_note.config(text=measures_text(g))
        else:
            self.geo_value.config(text="unavailable")
            self.geo_note.config(text="")


def open_path(path: Path):
    """Open a file or folder with the OS default application."""
    try:
        os.startfile(str(path))  # Windows
    except AttributeError:
        webbrowser.open(Path(path).resolve().as_uri())


class ReportsWindow(tk.Toplevel):
    """Validated accuracy and report figures of the learned health models."""

    def __init__(self, parent):
        super().__init__(parent)
        from explainability.health_cnn import HEALTH_DIR, TASKS, load_metrics, report_figures

        self.title("Model Reports")
        self.configure(bg=WINDOW_BG)
        self.geometry("800x460")
        tk.Label(self, text="Learned models: 5-fold cross-validation",
                 font=FONT_BOLD, bg=WINDOW_BG, fg=TEXT_LIGHT).pack(anchor="w", padx=12, pady=(10, 2))
        tk.Label(self, text=MEDICAL_NOTICE, font=FONT_LABEL, bg=WINDOW_BG, fg="#F6AD55",
                 wraplength=520, justify="left").pack(anchor="w", padx=12, pady=(0, 8))
        for task in TASKS:
            m = load_metrics(task)
            box = tk.LabelFrame(self, text=f" {CONDITION_TITLES[task]} ", font=FONT_LABEL,
                                bg=CARD_BG, fg=TEXT_DIM, bd=1, relief="solid")
            box.pack(fill="x", padx=12, pady=4)
            acc = m.get("text", "not available")
            if m.get("low_reliability"):
                acc += "   ⚠ low reliability"
            tk.Label(box, text=f"Accuracy: {acc}", font=FONT_LABEL, bg=CARD_BG,
                     fg=TEXT_LIGHT, anchor="w").pack(fill="x", padx=8, pady=(4, 2))
            row = tk.Frame(box, bg=CARD_BG)
            row.pack(fill="x", padx=8, pady=(0, 6))
            report_dir = HEALTH_DIR / task / "report"
            if (report_dir / "report.md").exists():
                tk.Button(row, text="report.md", font=("Segoe UI", 8), bg=ACCENT, fg=TEXT_LIGHT,
                          relief="flat", command=lambda p=report_dir / "report.md": open_path(p)
                          ).pack(side="left", padx=(0, 4), pady=2)
            for name, fig in report_figures(task):
                tk.Button(row, text=name, font=("Segoe UI", 8), bg=ACCENT, fg=TEXT_LIGHT,
                          relief="flat", command=lambda p=fig: open_path(p)
                          ).pack(side="left", padx=(0, 4), pady=2)
            if report_dir.exists():
                tk.Button(row, text="folder", font=("Segoe UI", 8), bg=ACCENT, fg=TEXT_LIGHT,
                          relief="flat", command=lambda p=report_dir: open_path(p)
                          ).pack(side="left", pady=2)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(WINDOW_TITLE)
        self.configure(bg=WINDOW_BG)
        self.geometry("1120x760")
        self.minsize(900, 600)
        self.resizable(True, True)

        self.backend = ModelBackend()
        self.narrator = VoiceNarrator()
        self.explainer = LLMExplainer()
        self._explanation_text = tk.StringVar()
        self._orig_img: Optional[Image.Image] = None
        self._face = None  # FaceCrop actually analysed (see explainability/face_crop.py)
        self._face_status = tk.StringVar(value="")
        self._results: Optional[dict] = None

        self._build_ui()
        self._set_status("Load a model checkpoint to begin.", color=TEXT_DIM)
        self.after(500, self._load_config)
        threading.Thread(target=self._preload_health_models, daemon=True).start()

    @staticmethod
    def _preload_health_models():
        """Load the learned health models in the background so the first analysis is quicker."""
        try:
            from explainability.health_cnn import get_health_cnn

            get_health_cnn().preload()
        except Exception as e:
            print(f"[HealthCNN] Preload failed: {e}")

    def _build_ui(self):
        topbar = tk.Frame(self, bg=ACCENT, pady=10, padx=16)
        topbar.pack(fill="x")
        tk.Label(
            topbar,
            text="⬡ AGE, GENDER, HEALTH ANALYSIS",
            font=FONT_TITLE,
            bg=ACCENT,
            fg=TEXT_LIGHT,
        ).pack(side="left")
        tk.Button(
            topbar,
            text="Load Model",
            font=FONT_LABEL,
            bg=HIGHLIGHT,
            fg="white",
            relief="flat",
            padx=12,
            command=self._load_model,
        ).pack(side="right", padx=4)
        tk.Button(
            topbar,
            text="Model Reports",
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_LIGHT,
            relief="flat",
            padx=12,
            command=lambda: ReportsWindow(self),
        ).pack(side="right", padx=4)

        self.status_var = tk.StringVar()
        status_bar = tk.Label(
            self,
            textvariable=self.status_var,
            font=FONT_LABEL,
            bg=WINDOW_BG,
            anchor="w",
            padx=12,
        )
        status_bar.pack(fill="x")
        self._status_label = status_bar

        content = tk.Frame(self, bg=WINDOW_BG)
        content.pack(fill="both", expand=True, padx=12, pady=6)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=4)
        content.rowconfigure(0, weight=1)

        self._build_left_panel(content)
        self._build_right_panel(content)

    def _build_left_panel(self, parent):
        panel = tk.Frame(parent, bg=CARD_BG, bd=0)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        # Image display
        self.img_canvas = tk.Canvas(
            panel, width=220, height=100, bg="#0D1117", highlightthickness=0
        )
        self.img_canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.img_canvas.create_text(
            150,
            150,
            text="No image loaded",
            fill=TEXT_DIM,
            font=FONT_LABEL,
            tags="placeholder",
        )
        # What the preview shows: the detected face crop, or the full image
        self._face_status_label = tk.Label(
            panel,
            textvariable=self._face_status,
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            wraplength=220,
            justify="left",
        )
        self._face_status_label.pack(fill="x", padx=10, pady=(0, 6))

        # Buttons
        btn_row = tk.Frame(panel, bg=CARD_BG)
        btn_row.pack(fill="x", padx=10, pady=(0, 8))
        self._btn_style = dict(font=FONT_LABEL, relief="flat", padx=14, pady=6)
        tk.Button(
            btn_row,
            text="📁 Upload Image",
            bg=ACCENT,
            fg=TEXT_LIGHT,
            command=self._upload_image,
            **self._btn_style,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(
            btn_row,
            text="📷 Camera",
            bg=ACCENT,
            fg=TEXT_LIGHT,
            command=self._capture_camera,
            **self._btn_style,
        ).pack(side="right", fill="x", expand=True)

        # Predict button
        self.predict_btn = tk.Button(
            panel,
            text="▶ Analyse Face",
            font=FONT_BOLD,
            bg=HIGHLIGHT,
            fg="white",
            relief="flat",
            pady=10,
            command=self._run_prediction,
        )
        self.predict_btn.pack(fill="x", padx=10, pady=(0, 10))

    def _build_right_panel(self, parent):
        panel = tk.Frame(parent, bg=WINDOW_BG)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        panel.rowconfigure(1, weight=1)

        top_row = tk.Frame(panel, bg=WINDOW_BG)
        top_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        self._age_card = self._result_card(top_row, "Age", "—", "years")
        self._age_card.pack(side="left", fill="both", expand=True, padx=(0, 4))
        self._gen_card = self._result_card(top_row, "Gender", "—", "")
        self._gen_card.pack(side="left", fill="both", expand=True)

        health_outer = tk.LabelFrame(
            panel,
            text=" Health Markers ",
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            bd=1,
            relief="solid",
        )
        health_outer.grid(row=1, column=0, sticky="nsew", padx=(0, 4))

        hm_canvas = tk.Canvas(health_outer, bg=CARD_BG, highlightthickness=0)
        hm_scroll = ttk.Scrollbar(
            health_outer, orient="vertical", command=hm_canvas.yview
        )
        hm_canvas.configure(yscrollcommand=hm_scroll.set)
        hm_scroll.pack(side="right", fill="y")
        hm_canvas.pack(side="left", fill="both", expand=True)

        health_frame = tk.Frame(hm_canvas, bg=CARD_BG)
        hm_canvas_window = hm_canvas.create_window(
            (0, 0), window=health_frame, anchor="nw"
        )

        def _on_frame_configure(event):
            hm_canvas.configure(scrollregion=hm_canvas.bbox("all"))

        def _on_canvas_configure(event):
            hm_canvas.itemconfig(hm_canvas_window, width=event.width)

        def _on_mousewheel(event):
            hm_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        health_frame.bind("<Configure>", _on_frame_configure)
        hm_canvas.bind("<Configure>", _on_canvas_configure)
        hm_canvas.bind("<MouseWheel>", _on_mousewheel)
        health_frame.bind("<MouseWheel>", _on_mousewheel)

        # Not-a-diagnosis notice
        tk.Label(
            health_frame,
            text="⚠ " + MEDICAL_NOTICE,
            font=("Segoe UI", 9, "bold"),
            bg=CARD_BG,
            fg="#F6AD55",
            wraplength=400,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=10, pady=(6, 2))

        # Three conditions: learned model | facial geometry
        from explainability.health_cnn import TASKS, load_metrics

        self._condition_cards = {}
        for task in TASKS:
            card = ConditionCard(health_frame, task, load_metrics(task))
            card.pack(fill="x", padx=10, pady=5)
            self._condition_cards[task] = card

        # Other facial-geometry indicators
        tk.Label(
            health_frame,
            text="Other facial-landmark indicators",
            font=FONT_BOLD,
            bg=CARD_BG,
            fg=TEXT_LIGHT,
            anchor="w",
        ).pack(fill="x", padx=10, pady=(10, 0))
        self._other_bars = {}
        for key, label, higher_is_better in OTHER_GEOMETRY:
            caption = HYPERTENSION_NOTE if key == "hypertension_risk" else ""
            bar = HealthBar(health_frame, label, higher_is_better, caption)
            bar.pack(fill="x", padx=10, pady=4)
            self._other_bars[key] = bar

        def _bind_wheel(widget):
            widget.bind("<MouseWheel>", _on_mousewheel)
            for child in widget.winfo_children():
                _bind_wheel(child)

        _bind_wheel(health_frame)

        xai_frame = tk.LabelFrame(
            panel,
            text=" Explainability (Grad-CAM) ",
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            bd=1,
            relief="solid",
        )
        xai_frame.grid(row=1, column=1, sticky="nsew")

        self._xai_notebook = ttk.Notebook(xai_frame)
        self._xai_notebook.pack(fill="both", expand=True, padx=6, pady=6)

        self._cam_age_canvas = self._xai_tab("Age Focus")
        self._cam_gen_canvas = self._xai_tab("Gender Focus")
        self._attn_canvas = self._xai_tab("Attention")
        self._cam_health_canvases = {
            task: self._xai_tab(f"{CONDITION_TITLES[task]} Focus")
            for task in ("fatigue", "stress", "skin")
        }

        tk.Button(
            panel,
            text="💾 Export Results",
            font=FONT_LABEL,
            bg=ACCENT,
            fg=TEXT_LIGHT,
            relief="flat",
            pady=8,
            command=self._export_results,
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        explain_frame = tk.LabelFrame(
            panel,
            text=" Explanation ",
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            bd=1,
            relief="solid",
        )
        explain_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        self._explain_label = tk.Label(
            explain_frame,
            textvariable=self._explanation_text,
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_LIGHT,
            wraplength=500,
            justify="left",
            pady=8,
            padx=10,
        )
        self._explain_label.pack(fill="x")

        self._voice_btn = tk.Button(
            explain_frame,
            text="🔊 Read Aloud",
            font=FONT_LABEL,
            bg=ACCENT,
            fg=TEXT_LIGHT,
            relief="flat",
            padx=10,
            pady=4,
            command=self._read_aloud,
        )
        self._voice_btn.pack(anchor="e", padx=10, pady=(0, 8))

    def _result_card(self, parent, title: str, value: str, unit: str) -> tk.Frame:
        card = tk.Frame(parent, bg=CARD_BG, padx=12, pady=10)
        tk.Label(card, text=title, font=FONT_LABEL, bg=CARD_BG, fg=TEXT_DIM).pack(
            anchor="w"
        )
        lbl = tk.Label(card, text=value, font=FONT_RESULT, bg=CARD_BG, fg=TEXT_LIGHT)
        lbl.pack(anchor="w")
        unit_lbl = tk.Label(card, text=unit, font=FONT_LABEL, bg=CARD_BG, fg=TEXT_DIM)
        unit_lbl.pack(anchor="w")
        card._value_label = lbl
        return card

    def _xai_tab(self, name: str) -> tk.Canvas:
        frame = tk.Frame(self._xai_notebook, bg=CARD_BG)
        self._xai_notebook.add(frame, text=name)
        canvas = tk.Canvas(frame, bg="#0D1117", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        canvas.create_text(
            10,
            10,
            anchor="nw",
            text="Run analysis to view",
            fill=TEXT_DIM,
            font=FONT_LABEL,
        )
        return canvas

    def _load_model(self):
        path = filedialog.askopenfilename(
            title="Select Model Checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pth"), ("All files", "*.*")],
        )
        if not path:
            return
        self._set_status("Loading model…", color=TEXT_DIM)
        self.update_idletasks()
        ok = self.backend.load(path)
        if ok:
            self._set_status(f"Model loaded: {Path(path).name}", color="#48BB78")
            self._save_config(path)
        else:
            messagebox.showerror("Error", "Failed to load model. Check console.")
            self._set_status("Model load failed.", color="#FC8181")

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Select Facial Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._load_image(Image.open(path))

    def _capture_camera(self):
        """Launch live camera window with real-time analysis."""

        try:
            from explainability.health_markers import HealthMarkerDetector

            detector = HealthMarkerDetector()
        except Exception:
            detector = None

        from gui.camera_window import LiveCameraWindow

        def on_capture(face):
            """Called when user captures — load the (already cropped) face into the app."""
            self._load_image(face.image, face=face)
            self._set_status(
                "Image captured! Click 'Analyse Face' for full analysis.",
                color="#48BB78",
            )

        LiveCameraWindow(self, on_capture=on_capture, health_detector=detector)

    def _load_image(self, img: Image.Image, face=None):
        """
        Load a photo. Uploads are face-cropped here with the same code the
        camera uses for captures; captures arrive already cropped (`face`).
        The preview shows exactly what the models will analyse.
        """
        from explainability.face_crop import crop_face

        self._orig_img = img
        self._face = face if face is not None else crop_face(img)
        self._results = None
        display = self._face.image.copy()
        display.thumbnail(IMG_SIZE)
        self._show_on_canvas(self.img_canvas, display)
        self._face_status.set(self._face.message)
        self._face_status_label.config(fg="#48BB78" if self._face.found else "#F6AD55")
        self._set_status("Image loaded. Click 'Analyse Face'.", color=TEXT_DIM)

    def _run_prediction(self):
        if self._orig_img is None:
            messagebox.showwarning(
                "No image", "Please upload or capture an image first."
            )
            return
        if not self.backend.loaded:
            messagebox.showwarning("No model", "Please load a model checkpoint first.")
            return

        self.predict_btn.config(state="disabled", text="Analysing…")
        self._set_status("Running inference…", color=TEXT_DIM)
        threading.Thread(target=self._inference_thread, daemon=True).start()

    def _inference_thread(self):
        try:
            results = self.backend.predict(self._face)
            self._results = results
            self.after(0, lambda: self._display_results(results))
        except Exception as exc:
            self.after(
                0, lambda exc=exc: messagebox.showerror("Inference error", str(exc))
            )
            self.after(
                0, lambda: self._set_status("Inference failed.", color="#FC8181")
            )
        finally:
            self.after(
                0,
                lambda: self.predict_btn.config(state="normal", text="▶ Analyse Face"),
            )

    def _display_results(self, r: dict):
        self._age_card._value_label.config(text=str(r["age"]))
        self._gen_card._value_label.config(
            text=f"{r['gender']} ({r['gender_confidence']}%)"
        )

        h = r["health"]
        for task, card in self._condition_cards.items():
            card.set_result(h.get(task, {}))
        other = r.get("other_markers", {})
        for key, bar in self._other_bars.items():
            bar.set_value(other.get(key), other.get("notes", {}).get(key, ""))

        self._show_on_canvas(self._cam_age_canvas, r["gradcam_age"].resize(IMG_SIZE))
        self._show_on_canvas(self._cam_gen_canvas, r["gradcam_gender"].resize(IMG_SIZE))
        self._show_on_canvas(self._attn_canvas, r["attn_overlay"].resize(IMG_SIZE))
        for task, canvas in self._cam_health_canvases.items():
            overlay = r.get("gradcam_health", {}).get(task)
            if overlay is not None:
                self._show_on_canvas(canvas, overlay.resize(IMG_SIZE))

        explanation = self.explainer.explain(r)
        self._explanation_text.set(explanation)

        report = self.narrator.generate_report(r)
        self.after(1000, lambda: self.narrator.speak(report))

        from explainability.health_schema import cnn_text

        self._set_status(
            f"Prediction: Age {r['age']} yrs | Gender: {r['gender']} | "
            + " | ".join(
                f"{CONDITION_TITLES[t]}: {cnn_text(h[t]['cnn'])}"
                for t in ("fatigue", "stress", "skin")
            )
            + ("" if r.get("face_found", True) else f" | {r['face_message']}"),
            color="#48BB78" if r.get("face_found", True) else "#F6AD55",
        )

    def _read_aloud(self):
        """Re-read the current explanation aloud."""
        if self._results:
            report = self.narrator.generate_report(self._results)
            explanation = self._explanation_text.get()
            self.narrator.speak(report + " " + explanation)

    def _show_on_canvas(self, canvas: tk.Canvas, img: Image.Image):
        canvas.delete("all")
        photo = ImageTk.PhotoImage(img)
        canvas._photo_ref = photo
        canvas.create_image(0, 0, anchor="nw", image=photo)

    def _export_results(self):
        if self._results is None:
            messagebox.showinfo("No results", "Run a prediction first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text report", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        from explainability.health_schema import (
            cnn_text, geometry_text, other_marker_text, probs_text,
        )

        r = self._results
        with open(path, "w", encoding="utf-8") as f:
            f.write("AGE & GENDER PREDICTION REPORT\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Age Estimate   : {r['age']} years\n")
            f.write(
                f"Gender         : {r['gender']} ({r['gender_confidence']}% confidence)\n"
            )
            f.write(f"Analysed image : {r.get('face_message', '—')}\n\n")
            f.write("Health Markers (two methods):\n")
            for task, entry in r["health"].items():
                c, g = entry.get("cnn"), entry.get("geometry")
                f.write(f"  {CONDITION_TITLES[task]}\n")
                f.write(f"    {METHOD_NAMES['cnn']:<18}: {cnn_text(c)}")
                if c and c.get("validated_accuracy"):
                    f.write(f"  [validated accuracy {c['validated_accuracy']}"
                            f"{', low reliability' if c.get('low_reliability') else ''}]")
                f.write("\n")
                if c:
                    f.write(f"    {'':<18}  probabilities: {probs_text(task, c)}\n")
                f.write(f"    {METHOD_NAMES['geometry']:<18}: {geometry_text(g)}\n")
            f.write("\nOther facial-landmark indicators:\n")
            other = r.get("other_markers", {})
            for key, label, _ in OTHER_GEOMETRY:
                f.write(f"  {label:<20}: {other_marker_text(other, key)}\n")
            f.write(f"  {'Top emotion':<20}: {other.get('top_emotion') or '—'}\n")
            f.write(f"\n{MEDICAL_NOTICE}\n")
        self._set_status(f"Results exported to {Path(path).name}", color="#48BB78")

    def _set_status(self, msg: str, color: str = TEXT_LIGHT):
        self.status_var.set(msg)
        self._status_label.config(fg=color)

    def _save_config(self, model_path: str):
        """Save last used model path to config file."""
        try:
            with open(CONFIG_FILE, "w") as f:
                json.dump({"last_model_path": model_path}, f)
        except Exception:
            pass

    def _load_config(self):
        """Load and auto-apply last used model path on startup."""
        try:
            if not CONFIG_FILE.exists():
                return
            with open(CONFIG_FILE) as f:
                config = json.load(f)
            path = config.get("last_model_path", "")
            if path and Path(path).exists():
                self._set_status("Auto-loading last model...", color=TEXT_DIM)
                self.update_idletasks()
                ok = self.backend.load(path)
                if ok:
                    self._set_status(
                        f"Model auto-loaded: {Path(path).name}", color="#48BB78"
                    )
                    # self.narrator.speak("Model loaded automatically.")
        except Exception:
            pass


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
