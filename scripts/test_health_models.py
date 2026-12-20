"""
Smoke test for the learned health models.

  python scripts/test_health_models.py [image ...]

Loads all 15 checkpoints (3 tasks × 5 folds), runs every task on sample face
images, checks that probabilities sum to 1 and labels are valid, and prints
the per-image time for the 5-fold ensemble and for 1 fold.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from explainability.health_cnn import (  # noqa: E402
    MAX_FOLDS, TASKS, HealthCNN, load_metrics,
)

EXPECTED_CLASSES = {
    "fatigue": ["non_drowsy", "drowsy"],
    "stress": ["not_stressed", "stressed"],
    "skin": ["mild", "moderate", "severe", "very_severe"],
}
EXPECTED_SIZE = {"fatigue": 224, "stress": 160, "skin": 300}


def sample_images(args):
    if args:
        return [Path(a) for a in args]
    utk = ROOT / "data" / "UTKFace"
    imgs = sorted(utk.glob("*.jpg"))[:3] if utk.exists() else []
    if not imgs:
        sys.exit("No sample images: pass image paths as arguments.")
    return imgs


def main():
    hc = HealthCNN(folds=MAX_FOLDS)
    print(f"Device: {hc.device}")

    # 1. load all 15 checkpoints
    t0 = time.perf_counter()
    for task in TASKS:
        for fold in range(1, MAX_FOLDS + 1):
            assert hc.checkpoint_path(task, fold).exists(), f"missing {task} fold{fold}"
            hc._model(task, fold)
        meta = hc.meta(task)
        assert meta["classes"] == EXPECTED_CLASSES[task], (task, meta["classes"])
        assert meta["img_size"] == EXPECTED_SIZE[task], (task, meta["img_size"])
        m = load_metrics(task)
        assert m["available"], f"no metrics for {task}"
        flag = "  [LOW RELIABILITY]" if m["low_reliability"] else ""
        print(f"  {task:<8} classes={meta['classes']} img={meta['img_size']} "
              f"acc={m['text'].replace('±', '+/-')}{flag}")
    print(f"Loaded {len(hc._models)} checkpoints in {time.perf_counter()-t0:.1f}s")
    assert len(hc._models) == len(TASKS) * MAX_FOLDS

    # 2. predict on sample faces
    images = sample_images(sys.argv[1:])
    hc.predict(Image.open(images[0]), folds=1)  # warm-up
    times = {MAX_FOLDS: [], 1: []}
    for path in images:
        img = Image.open(path).convert("RGB")
        for n in (MAX_FOLDS, 1):
            t = time.perf_counter()
            out = hc.predict(img, folds=n)
            times[n].append(time.perf_counter() - t)
            for task in TASKS:
                r = out[task]
                total = sum(r["probs"].values())
                assert abs(total - 1.0) < 1e-4, f"{task} probs sum {total}"
                assert r["label"] in EXPECTED_CLASSES[task], r["label"]
                assert r["label"] == max(r["probs"], key=r["probs"].get)
                assert 0.0 <= r["confidence"] <= 1.0
            if n == MAX_FOLDS:
                summary = ", ".join(
                    f"{t}={out[t]['label']} ({out[t]['confidence']:.2f})" for t in TASKS
                )
                print(f"  {path.name}: face={out['_face_found']}  {summary}")

    # 3. streaming smoothing + Grad-CAM
    hc.reset_stream()
    for _ in range(3):
        hc.predict(Image.open(images[0]), folds=1, stream=True)
    assert len(hc._history["fatigue"]) == 3 and len(hc._history["skin"] if "skin" in hc._history else []) == 0
    hc.reset_stream()
    for task in TASKS:
        overlay = hc.gradcam(Image.open(images[0]), task)
        assert overlay.size == (EXPECTED_SIZE[task],) * 2
        assert np.asarray(overlay).std() > 0

    print(f"\nPer-image time, {MAX_FOLDS} folds x 3 tasks: {np.mean(times[MAX_FOLDS])*1000:.0f} ms")
    print(f"Per-image time, 1 fold  x 3 tasks: {np.mean(times[1])*1000:.0f} ms")
    print("\nAll health-model checks passed.")


if __name__ == "__main__":
    main()
