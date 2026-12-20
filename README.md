# Age, Gender & Health Prediction System
### CNN-Transformer Model for Facial Image Analysis

A desktop application that analyses facial images to predict age, gender, and
nine health indicators in real time. Built as part of a research project on
improving generalisation of age and gender estimation models.

**Trained on:** UTKFace (23,000+ images) · **GPU:** Kaggle T4 · **Epochs:** 20

---

## What it does

Upload or capture a face photo and the system returns:

- **Age estimate** — within ~4.7 years on average
- **Gender prediction** — 94% accuracy, balanced across male and female
- **8 health markers** — fatigue, stress, skin condition, eye strain, facial
  symmetry, wellness score, mood (expression), hypertension risk (experimental)
- **Grad-CAM heatmaps** — showing which facial regions influenced each prediction
- **Voice narration** — results are read aloud automatically after each analysis
- **AI explanation** — natural language summary of the predictions

---

## Results

| Task | Metric | Score |
|------|--------|-------|
| Age estimation | MAE | 4.673 years |
| Age estimation | RMSE | 6.739 years |
| Age estimation | CS@5 | 65.6% |
| Gender classification | Accuracy | 94.01% |
| Gender classification | F1 Score | 0.9391 |
| Gender classification | Precision | 0.9410 |
| Gender classification | Recall | 0.9372 |

CS@5 = percentage of predictions within 5 years of true age.
Male and female accuracy are equal at 0.94, meaning no gender bias.

---

## Project layout

```
age_gender_system/
├── models/
│   └── cnn_transformer_model.py    EfficientNet-B3 + Transformer architecture
├── training/
│   ├── train.py                    Training loop, loss functions, checkpointing
│   └── dataset_loader.py           UTKFace and FairFace data pipelines
├── explainability/
│   ├── gradcam.py                  Grad-CAM and Grad-CAM++ heatmaps
│   ├── shap_explainer.py           SHAP pixel-level attribution
│   └── health_markers.py           9-marker health detection system
├── evaluation/
│   └── metrics.py                  MAE, RMSE, F1, confusion matrix
├── edge/
│   └── onnx_export.py              ONNX export, quantisation, pruning
├── gui/
│   ├── tkinter_app.py              Main desktop interface
│   ├── camera_window.py            Live camera with real-time analysis
│   └── narrator.py                 Voice output and AI explanation
├── main.py
└── requirements.txt
```

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

venv\Scripts\activate 
python main.py --gui

For GPU training (CUDA):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Additional dependencies used by the health marker system:
```bash
pip install mediapipe pyttsx3
```

---

## Dataset

This project uses **UTKFace** — download from Kaggle:
```
https://www.kaggle.com/datasets/jangedoo/utkface-new
```

Extract to `data/UTKFace/`. Filenames should follow the format:
`age_gender_race_timestamp.jpg.chip.jpg`

FairFace is also supported. Download from:
```
https://github.com/joojs/fairface
```

Place CSV labels and image folders in `data/FairFace/`.

---

## Training

```bash
python training/train.py \
  --dataset utkface \
  --data_dir data\UTKFace \
  --epochs 20 \
  --batch_size 16 \
  --num_workers 0
```

Training on CPU takes roughly 9 hours per epoch. For practical use,
run on a free Kaggle GPU (T4) which reduces this to about 2-3 minutes per epoch.

Checkpoints are saved to `checkpoints/`:
- `model_best.pth` — lowest validation MAE
- `history.json` — loss and accuracy per epoch

---

## Evaluation

```bash
python evaluation/metrics.py \
  --checkpoint checkpoints\model_best.pth \
  --dataset utkface \
  --data_dir data\UTKFace \
  --batch_size 16 \
  --num_workers 0 \
  --output_json results\eval_results.json
```

---

## Running the GUI

```bash
python main.py --gui
```

The model path is saved automatically after the first load — subsequent launches
will load it without being prompted.

**Using the camera:**
Click the camera button to open the live analysis window. It shows
real-time mood (expression), fatigue, stress, eye strain and skin readings while you
position your face. A 3-second countdown gives you time before capture.

**Exporting results:**
Click Export Results to save a plain text report with all predictions
and health marker scores.

---

## CLI prediction

```bash
python main.py --image path\to\face.jpg --checkpoint checkpoints\model_best.pth
```

Prints all predictions to the console and saves a Grad-CAM overlay
as `face_gradcam.jpg`.

---

## Edge deployment

Export to ONNX for deployment on edge devices:

```bash
python edge/onnx_export.py \
  --checkpoint checkpoints\model_best.pth \
  --output_dir edge_models \
  --export_onnx
```

Optional compression:
```bash
# Dynamic int8 quantisation (~4x size reduction)
python edge/onnx_export.py --checkpoint checkpoints\model_best.pth \
  --output_dir edge_models --quantise

# L1 magnitude pruning (30% of weights zeroed)
python edge/onnx_export.py --checkpoint checkpoints\model_best.pth \
  --output_dir edge_models --prune --prune_amount 0.3
```

---

## Model architecture

```
Input image (3 x 224 x 224)
        |
        v
EfficientNet-B3 backbone
  extracts spatial features -> (B, 1536, 7, 7)
        |
        v
Patch embedding -> 49 tokens of size 512
CLS token prepended -> 50 tokens total
        |
        v
Transformer encoder — 4 layers, 8 attention heads
  captures global facial relationships
        |
        v
CLS token output (B, 512)
        |
   -----+-----
   |    |    |
   v    v    v
  Age Gender Health
  head  head  head
```

The CNN backbone handles local texture and shape features.
The Transformer layers capture long-range dependencies across
the face — linking eye region features to forehead features
when estimating age, for example.

---

## Health marker system

Eight indicators computed from a single face image:

| Marker | Method |
|--------|--------|
| Fatigue | Eye Aspect Ratio + mouth opening (yawn) via MediaPipe landmarks |
| Stress | Brow lowered towards the upper eyelid + lip thinning |
| Skin condition | Texture, redness, uniformity and dark circles on cheek, forehead and under-eye patches placed by landmarks |
| Eye strain | Eye closure + left/right EAR asymmetry (higher = worse) |
| Facial symmetry | Paired landmark distances to the nose-bridge–chin midline; not measured when the head is turned |
| Wellness score | Composite of the five markers above |
| Mood (expression) | P(happy) from the FER+ ONNX emotion model via OpenCV DNN |
| Hypertension risk | Experimental – not a blood pressure measurement. Redness + face proportions + predicted age |

Stress, redness and face proportions are scored as deviation from the median
of neutral, relaxed, frontal faces; see the calibration notes at the top of
`explainability/health_markers.py`.

If MediaPipe finds no face, every marker is reported as
"Not available – no face detected".

### Learned health models (shown next to the geometry method)

Fatigue, stress and skin are also predicted by three EfficientNet-B3
classifiers (`explainability/health_cnn.py`), each a 5-fold cross-validation
ensemble stored in `models/health/<task>/fold1..5/best.pt` (not in git).
The app shows both methods side by side for each condition:

| Condition | Learned model (classes) | Input | Facial geometry |
|-----------|-------------------------|-------|-----------------|
| Fatigue | non_drowsy / drowsy | tight face crop, 224 px | eye/mouth openness |
| Stress | not_stressed / stressed | tight face crop, grayscale, 160 px | brow/lip tension |
| Skin | acne severity: mild … very_severe | face + 25% margin, 300 px | texture/redness (a different measure) |

- Validated accuracy is read from `models/health/<task>/report/report.md`
  (fatigue and stress are flagged as low reliability). Open the figures with
  **Model Reports** in the GUI.
- `HEALTH_FOLDS` (1–5, default 5) or `--health-folds` sets the ensemble size
  for photos. The live camera always uses fold 1 and averages fatigue/stress
  over the last ~10 seconds.
- The age/gender model's built-in health head was trained on labels derived
  from age, so its output is no longer used.
- Check the models with `python scripts/test_health_models.py`.
- Uploaded photos, camera captures and the CLI all use the same face crop
  (`explainability/face_crop.py`: Haar detector, largest face, 20% padding),
  and every model analyses that crop. If no face is found the full image is
  analysed and the app says so.

These are experimental estimates, **not a medical diagnosis**.

---

## References

- Zhang et al. — UTKFace dataset
- Kärkkäinen & Joo — FairFace: Face Attribute Dataset for Balanced Race
- Tan & Le — EfficientNet: Rethinking Model Scaling for CNNs
- Vaswani et al. — Attention Is All You Need
- Selvaraju et al. — Grad-CAM: Visual Explanations from Deep Networks
- Soukupova & Cech — Real-Time Eye Blink Detection using Facial Landmarks
- Abnar & Zuidema — Quantifying Attention Flow in Transformers
- Kendall et al. — Multi-Task Learning Using Uncertainty to Weigh Losses
- Goodfellow et al. — Challenges in Representation Learning (FER2013)