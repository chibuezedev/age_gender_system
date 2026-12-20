"""
Live Camera Window with Real-Time Face Analysis.

Features:
  - Live webcam feed with face detection overlay
  - Real-time health markers (mood, fatigue, stress) updated every second
  - Countdown timer before capture
  - Face detection box drawn on preview
  - Capture button to send frame to main analysis
"""

import threading
import tkinter as tk
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from explainability.face_crop import crop_from_box, detect_largest_face
from explainability.health_schema import (
    CONDITION_TITLES, METHOD_NAMES, UNAVAILABLE_TEXT, display_label,
)


WINDOW_BG = "#1A1A2E"
CARD_BG = "#16213E"
ACCENT = "#0F3460"
HIGHLIGHT = "#E94560"
TEXT_LIGHT = "#EAEAEA"
TEXT_DIM = "#9CA3AF"
FONT_LABEL = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI", 12, "bold")
FONT_LARGE = ("Segoe UI", 24, "bold")


class LiveCameraWindow(tk.Toplevel):
    """
    Live camera window with real-time face analysis overlay.

    Args:
        parent:       Parent tkinter window
        on_capture:   Callback(FaceCrop) called when user captures a frame;
                      FaceCrop.image is the padded face crop (or the full frame)
        health_detector: HealthMarkerDetector instance for real-time analysis
    """

    REALTIME_INTERVAL_MS = 800
    LIVE_FOLDS = 1          # live view uses fold 1 only, for speed
    SMOOTH_SECONDS = 10.0   # fatigue/stress averaged over the last ~10 s

    def __init__(self, parent, on_capture: Callable, health_detector=None):
        super().__init__(parent)
        self.on_capture = on_capture
        self.health_detector = health_detector

        self.title("📷 Live Camera — Face Analysis")
        self.configure(bg=WINDOW_BG)
        self.geometry("980x700")
        self.resizable(True, True)

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._current_frame: Optional[np.ndarray] = None
        self._face_box = None
        self._countdown = 0
        self._health_data = {}
        self._analysis_thread = None
        self._analysis_busy = False
        self._health_cnn = None
        try:
            from explainability.health_cnn import get_health_cnn

            self._health_cnn = get_health_cnn()
            self._health_cnn.window_seconds = self.SMOOTH_SECONDS
            self._health_cnn.reset_stream()
        except Exception as e:
            print(f"[LiveCamera] Health CNN unavailable: {e}")

        self._build_ui()
        self._start_camera()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        # Top bar
        top = tk.Frame(self, bg=ACCENT, pady=8, padx=12)
        top.pack(fill="x")
        tk.Label(
            top, text="📷 Live Face Analysis", font=FONT_BOLD, bg=ACCENT, fg=TEXT_LIGHT
        ).pack(side="left")
        tk.Label(
            top,
            text="Position your face in the frame",
            font=FONT_LABEL,
            bg=ACCENT,
            fg=TEXT_DIM,
        ).pack(side="left", padx=16)

        # Main content
        content = tk.Frame(self, bg=WINDOW_BG)
        content.pack(fill="both", expand=True, padx=10, pady=8)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)

        cam_frame = tk.Frame(content, bg=CARD_BG)
        cam_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.cam_canvas = tk.Canvas(cam_frame, bg="#0D1117", highlightthickness=0)
        self.cam_canvas.pack(fill="both", expand=True, padx=6, pady=6)

        # Status overlay label
        self.face_status_var = tk.StringVar(value="Detecting face...")
        tk.Label(
            cam_frame,
            textvariable=self.face_status_var,
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
        ).pack(pady=(0, 4))

        right = tk.Frame(content, bg=WINDOW_BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)

        # Real-time health panel
        health_frame = tk.LabelFrame(
            right,
            text=" Real-Time Analysis ",
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            bd=1,
            relief="solid",
        )
        health_frame.pack(fill="both", expand=True, pady=(0, 8))

        self._rt_bars = {}
        # Learned models (fold 1; fatigue/stress smoothed over ~10 s)
        tk.Label(
            health_frame,
            text=METHOD_NAMES["cnn"],
            font=("Segoe UI", 9, "bold"),
            bg=CARD_BG,
            fg=TEXT_LIGHT,
            anchor="w",
        ).pack(fill="x", padx=8, pady=(4, 0))
        self._cnn_vars = {}
        for key, label in [
            ("fatigue", f"{CONDITION_TITLES['fatigue']} ({self.SMOOTH_SECONDS:.0f} s avg)"),
            ("stress", f"{CONDITION_TITLES['stress']} ({self.SMOOTH_SECONDS:.0f} s avg)"),
            ("skin", CONDITION_TITLES["skin"]),
        ]:
            row = tk.Frame(health_frame, bg=CARD_BG)
            row.pack(fill="x", padx=8, pady=1)
            tk.Label(row, text=label, font=FONT_LABEL, bg=CARD_BG, fg=TEXT_DIM,
                     width=20, anchor="w").pack(side="left")
            var = tk.StringVar(value="—")
            tk.Label(row, textvariable=var, font=FONT_LABEL, bg=CARD_BG,
                     fg=TEXT_LIGHT, anchor="w").pack(side="left")
            self._cnn_vars[key] = var
        tk.Label(
            health_frame,
            text="Live view: fold 1 only. Fatigue/stress models have low reliability.",
            font=("Segoe UI", 8),
            bg=CARD_BG,
            fg="#F6AD55",
            wraplength=320,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 4))

        tk.Label(
            health_frame,
            text=METHOD_NAMES["geometry"],
            font=("Segoe UI", 9, "bold"),
            bg=CARD_BG,
            fg=TEXT_LIGHT,
            anchor="w",
        ).pack(fill="x", padx=8, pady=(4, 0))
        rt_markers = [
            ("mood", "Mood (expression)", False),
            ("fatigue", CONDITION_TITLES["fatigue"], True),
            ("stress", CONDITION_TITLES["stress"], True),
            ("eye", "Eye strain", True),
            ("skin", CONDITION_TITLES["skin"], True),
        ]
        for key, label, invert in rt_markers:
            row = tk.Frame(health_frame, bg=CARD_BG)
            row.pack(fill="x", padx=8, pady=3)
            tk.Label(
                row,
                text=label,
                font=FONT_LABEL,
                bg=CARD_BG,
                fg=TEXT_DIM,
                width=18,
                anchor="w",
            ).pack(side="left")
            bar = tk.Canvas(row, height=10, bg="#2D3748", highlightthickness=0)
            bar.pack(side="left", fill="x", expand=True, padx=4)
            val_lbl = tk.Label(
                row, text="—", font=FONT_LABEL, bg=CARD_BG, fg=TEXT_LIGHT, width=5
            )
            val_lbl.pack(side="right")
            self._rt_bars[key] = (bar, val_lbl, invert)

        # Emotion label
        self.emotion_var = tk.StringVar(value="Emotion: —")
        tk.Label(
            health_frame,
            textvariable=self.emotion_var,
            font=FONT_BOLD,
            bg=CARD_BG,
            fg=TEXT_LIGHT,
            pady=6,
        ).pack(fill="x", padx=8)

        # Wellness score
        self.wellness_var = tk.StringVar(value="Wellness: —")
        tk.Label(
            health_frame,
            textvariable=self.wellness_var,
            font=FONT_LABEL,
            bg=CARD_BG,
            fg=TEXT_DIM,
            pady=2,
        ).pack(fill="x", padx=8)
        tk.Label(
            health_frame,
            text="Not a medical diagnosis.",
            font=("Segoe UI", 8, "bold"),
            bg=CARD_BG,
            fg="#F6AD55",
        ).pack(fill="x", padx=8, pady=(0, 4))

        ctrl_frame = tk.Frame(right, bg=WINDOW_BG)
        ctrl_frame.pack(fill="x")

        self.countdown_var = tk.StringVar(value="")
        self.countdown_label = tk.Label(
            ctrl_frame,
            textvariable=self.countdown_var,
            font=FONT_LARGE,
            bg=WINDOW_BG,
            fg=HIGHLIGHT,
        )
        self.countdown_label.pack(pady=4)

        self.capture_btn = tk.Button(
            ctrl_frame,
            text="📸 Capture & Analyse",
            font=FONT_BOLD,
            bg=HIGHLIGHT,
            fg="white",
            relief="flat",
            pady=12,
            padx=20,
            command=self._start_countdown,
        )
        self.capture_btn.pack(fill="x", pady=4)

        tk.Button(
            ctrl_frame,
            text="✕ Close",
            font=FONT_LABEL,
            bg=ACCENT,
            fg=TEXT_LIGHT,
            relief="flat",
            pady=6,
            command=self._on_close,
        ).pack(fill="x")

    def _start_camera(self):
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            self.face_status_var.set("❌ Camera not found")
            return
        self._running = True
        threading.Thread(target=self._camera_loop, daemon=True).start()
        self._schedule_realtime_analysis()

    def _camera_loop(self):
        """Continuously read frames and display on canvas."""
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)  # mirror
            self._current_frame = frame.copy()

            box = detect_largest_face(frame, is_bgr=True)

            display = frame.copy()

            if box is not None:
                x, y, w, h = box
                self._face_box = box

                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 100), 2)

                bracket = 20
                thick = 3
                color = (0, 255, 100)
                for bx, by in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
                    sx = 1 if bx == x else -1
                    sy = 1 if by == y else -1
                    cv2.line(display, (bx, by), (bx + sx * bracket, by), color, thick)
                    cv2.line(display, (bx, by), (bx, by + sy * bracket), color, thick)

                self.after(0, lambda: self.face_status_var.set("✅ Face detected"))
            else:
                self._face_box = None
                self.after(
                    0,
                    lambda: self.face_status_var.set(
                        "⚠ No face detected — adjust position"
                    ),
                )

            # Resize for display
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            self.after(0, lambda f=rgb: self._update_canvas(f))

    def _update_canvas(self, frame_rgb: np.ndarray):
        """Update camera canvas with new frame."""
        self.cam_canvas.update_idletasks()
        w = self.cam_canvas.winfo_width()
        h = self.cam_canvas.winfo_height()
        if w < 10 or h < 10:
            return
        img = Image.fromarray(frame_rgb)
        img.thumbnail((w, h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.cam_canvas._photo = photo
        self.cam_canvas.delete("all")
        self.cam_canvas.create_image(w // 2, h // 2, anchor="center", image=photo)

    def _schedule_realtime_analysis(self):
        """Schedule periodic health analysis on current frame."""
        if self._running:
            threading.Thread(target=self._run_realtime_analysis, daemon=True).start()
            self.after(self.REALTIME_INTERVAL_MS, self._schedule_realtime_analysis)

    def _run_realtime_analysis(self):
        """Run health detection on current frame (background thread)."""
        if self._analysis_busy or self._current_frame is None:
            return
        box = self._face_box
        if box is None:
            # Face lost: start the rolling average afresh when it returns
            if self._health_cnn is not None:
                self._health_cnn.reset_stream()
            return

        self._analysis_busy = True
        try:
            frame = self._current_frame
            x, y, w, h = box

            if self.health_detector is not None:
                try:
                    face_crop = frame[y : y + h, x : x + w]
                    if face_crop.size:
                        rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                        pil_face = Image.fromarray(rgb).resize((224, 224))
                        scores = self.health_detector.predict(pil_face)
                        self.after(0, lambda s=scores: self._update_rt_bars(s))
                except Exception as e:
                    print(f"[LiveCamera] Geometry error: {e}")

            if self._health_cnn is not None:
                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    cnn = self._health_cnn.predict(
                        rgb_frame, folds=self.LIVE_FOLDS, stream=True, face_box=box
                    )
                    self.after(0, lambda c=cnn: self._update_cnn(c))
                except Exception as e:
                    print(f"[LiveCamera] Health CNN error: {e}")
        finally:
            self._analysis_busy = False

    def _update_cnn(self, cnn: dict):
        for key, var in self._cnn_vars.items():
            r = cnn.get(key)
            if r:
                var.set(f"{display_label(key, r['label'])} ({r['confidence']*100:.0f}%)")

    def _update_rt_bars(self, scores: dict):
        """Update real-time health bars in UI thread."""
        mapping = {
            "mood": scores.get("mood_score"),
            "fatigue": scores.get("fatigue"),
            "stress": scores.get("stress"),
            "eye": scores.get("eye_strain"),
            "skin": scores.get("skin_condition"),
        }

        for key, val in mapping.items():
            bar, lbl, invert = self._rt_bars[key]
            if val is None:
                bar.delete("all")
                lbl.config(text="—")
                continue
            pct = val * 100
            bar.update_idletasks()
            w = bar.winfo_width()
            if w < 5:
                continue

            if invert:
                color = "#48BB78" if pct < 40 else "#F6AD55" if pct < 70 else "#FC8181"
            else:
                color = "#FC8181" if pct < 40 else "#F6AD55" if pct < 70 else "#48BB78"

            bar.delete("all")
            bar.create_rectangle(0, 0, int(w * pct / 100), 10, fill=color, outline="")
            lbl.config(text=f"{pct:.0f}%")

        if scores.get("_method") != "landmarks":
            text = UNAVAILABLE_TEXT.get(scores.get("_method"), UNAVAILABLE_TEXT["unavailable"])
            self.emotion_var.set(f"Facial landmarks: {text}")
            self.wellness_var.set("Wellness: —")
            return
        emotion = scores.get("top_emotion")
        wellness = scores.get("wellness_score")
        self.emotion_var.set(f"Emotion: {emotion.capitalize() if emotion else '—'}")
        self.wellness_var.set(
            "Wellness: —" if wellness is None else f"Wellness: {wellness * 100:.0f}%")

    def _start_countdown(self):
        if self._face_box is None:
            self.face_status_var.set("⚠ No face detected — cannot capture")
            return
        self.capture_btn.config(state="disabled")
        self._countdown = 3
        self._tick_countdown()

    def _tick_countdown(self):
        if self._countdown > 0:
            self.countdown_var.set(str(self._countdown))
            self._countdown -= 1
            self.after(1000, self._tick_countdown)
        else:
            self.countdown_var.set("📸")
            self.after(200, self._do_capture)

    def _do_capture(self):
        """Capture current frame and send to main analysis."""
        self.countdown_var.set("")
        self.capture_btn.config(state="normal")

        if self._current_frame is None:
            return

        frame = self._current_frame.copy()
        # Same crop as uploaded photos (shared code): 20% padding around the face
        face = crop_from_box(frame, self._face_box, is_bgr=True)

        self._on_close()
        self.on_capture(face)

    def _on_close(self):
        self._running = False
        if self._health_cnn is not None:
            self._health_cnn.reset_stream()
        if self._cap:
            self._cap.release()
        self.destroy()
