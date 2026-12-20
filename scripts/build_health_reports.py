"""
Rebuild the health models' cross-validation reports with the app's display names.

  python scripts/build_health_reports.py [--downloads DIR]

Uses the plotting/metric functions of make_report.py (from health_models (2).zip)
on the saved per-fold predictions.csv and test_metrics.json inside the three
results zips. No model is loaded, no image is read and no training code is run:
make_report.py's `train` and `model` imports are replaced by small stand-ins.

Writes into models/health/<task>/report/:
  0_cv_per_fold, 2_confusion_matrix, 3_roc_curves, 4_pr_curves,
  5_per_class_metrics, 6_reliability (.png + .pdf) and report.md, plus the
  report CSVs (copied from the zips with display task and class names)
The per-fold Grad-CAM figure needs the original test images and is not rebuilt.
"""

import argparse
import csv
import importlib.util
import io
import json
import sys
import tempfile
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from explainability.health_schema import CONDITION_TITLES, LABEL_NAMES  # noqa: E402

RESULTS = {  # task -> (results zip, run folder inside it)
    "fatigue": ("fatigue_results.zip", "runs/fatigue_cv"),
    "stress": ("stress_results.zip", "runs/stress_cv2"),
    "skin": ("skin_results.zip", "runs/skin_cv"),
}
HEALTH_ZIP = "health_models (2).zip"


def video_level(df, probs):
    """Clip-level labels/probabilities (frames of a video averaged), as in make_report's input."""
    d = pd.DataFrame(probs).assign(video=df["video"].values, label=df["label"].values)
    agg = d.groupby("video").mean(numeric_only=True)
    return agg["label"].round().astype(int).values, agg.drop(columns="label").values


def load_make_report(downloads: Path):
    """Import make_report.py from the zip with stand-ins for its training-code imports."""
    def _unused(*a, **k):
        raise RuntimeError("not available: reports are rebuilt from saved predictions")

    sys.modules["train"] = types.SimpleNamespace(FrameDS=_unused, make_tf=_unused, video_level=video_level)
    sys.modules["model"] = types.SimpleNamespace(build_model=_unused)
    src = zipfile.ZipFile(downloads / HEALTH_ZIP).read("health_models/make_report.py")
    spec = importlib.util.spec_from_loader("make_report", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, "make_report.py", "exec"), mod.__dict__)
    return mod


def read_folds(downloads: Path, task: str):
    zname, run = RESULTS[task]
    with zipfile.ZipFile(downloads / zname) as z:
        names = z.namelist()
        folds = sorted({n.split("/")[2] for n in names
                        if n.startswith(run + "/fold") and n.endswith("/report/predictions.csv")})
        out = []
        for f in folds:
            preds = pd.read_csv(io.BytesIO(z.read(f"{run}/{f}/report/predictions.csv")))
            tm = json.loads(z.read(f"{run}/{f}/test_metrics.json"))
            out.append((f, preds, tm))
    return out


def build(task: str, downloads: Path, mr):
    folds = read_folds(downloads, task)
    classes = folds[0][2]["classes"]
    names = [LABEL_NAMES[task][c] for c in classes]          # display names, same order
    title = CONDITION_TITLES[task]
    out = ROOT / "models" / "health" / task / "report"
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp())

    rows, all_preds = [], []
    for fold, preds, tm in folds:
        p = preds[[f"p_{c}" for c in classes]].values
        y = preds["label"].values
        m, _ = mr.compute_metrics(y, p, names)
        if preds["video"].nunique() < len(preds):
            vy, vp = video_level(preds, p)
            vm, _ = mr.compute_metrics(vy, vp, names)
            m.update({f"clip_{k}": v for k, v in vm.items()})
        m["ece"] = mr.fig_reliability(y, p, scratch, title)    # per-fold ECE (figure discarded)
        m["test_people"] = int(tm["test_people"])
        rows.append(m)
        all_preds.append(preds)
    per_fold = pd.DataFrame(rows, index=[f for f, _, _ in folds])

    preds = pd.concat(all_preds, ignore_index=True)
    p = preds[[f"p_{c}" for c in classes]].values
    y = preds["label"].values
    _, per_class = mr.compute_metrics(y, p, names)
    vy = vp = None
    if preds["video"].nunique() < len(preds):
        vy, vp = video_level(preds, p)

    mr.fig_cv_folds(per_fold, out, title)
    mr.fig_confusion(y, p, names, out, title, vy, vp)
    mr.fig_roc(y, p, names, out, title)
    mr.fig_pr(y, p, names, out, title)
    mr.fig_per_class(per_class, out, title)
    mr.fig_reliability(y, p, out, title)

    num = per_fold.select_dtypes("number").drop(columns=["n_samples", "test_people"], errors="ignore")
    summ = pd.DataFrame({"mean": num.mean(), "std": num.std(ddof=1), "min": num.min(), "max": num.max()})
    lines = [f"# {title}: evaluation report", "",
             f"{len(folds)} folds; every one of {int(per_fold['test_people'].sum())} people is tested "
             f"exactly once, by a model that never saw them ({len(preds):,} test images in total).", "",
             "## Mean ± standard deviation across folds", "",
             "| Metric | Mean | Std | Min | Max |", "|---|---|---|---|---|"]
    for k in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro", "cohen_kappa",
              "quadratic_kappa", "ece", "clip_accuracy", "clip_macro_f1"]:
        if k in summ.index and summ.loc[k, "mean"] == summ.loc[k, "mean"]:
            r = summ.loc[k]
            lines.append(f"| {mr.pretty(k)} | {r['mean']:.4f} | {r['std']:.4f} | {r['min']:.4f} | {r['max']:.4f} |")
    lines += ["", "## Pooled over all folds (per class)", "", mr._md_table(per_class.round(4)), "",
              "## Figures", ""] + [f"![{f.stem}]({f.name})" for f in sorted(out.glob("[0-6]_*.png"))]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    acc = summ.loc["accuracy"]
    print(f"{title:<15} accuracy {acc['mean']*100:.1f}% +/- {acc['std']*100:.1f}  -> {out}")


REPORT_CSVS = ("metrics.csv", "cv_summary_metrics.csv", "cv_per_fold_metrics.csv",
               "per_class_metrics_pooled.csv")


def relabel_csvs(task: str, downloads: Path):
    """
    Copy the original report CSVs from the results zip with display names:
    the `task` column becomes the condition title and the `class` column the
    display label. Only those cells change; every other cell is copied as text,
    so all numbers stay byte-for-byte identical.
    """
    zname, run = RESULTS[task]
    out = ROOT / "models" / "health" / task / "report"
    title = CONDITION_TITLES[task]
    with zipfile.ZipFile(downloads / zname) as z:
        for name in REPORT_CSVS:
            text = z.read(f"{run}/report/{name}").decode("utf-8")
            rows = list(csv.reader(io.StringIO(text)))
            header = rows[0]
            cols = {i: c for i, c in enumerate(header) if c in ("task", "class")}
            for row in rows[1:]:
                for i, col in cols.items():
                    row[i] = title if col == "task" else LABEL_NAMES[task].get(row[i], row[i])
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(rows)
            (out / name).write_text(buf.getvalue(), encoding="utf-8", newline="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--downloads", type=Path, default=Path.home() / "Downloads",
                    help="folder holding the results zips and health_models (2).zip")
    a = ap.parse_args()
    mr = load_make_report(a.downloads)
    for task in RESULTS:
        build(task, a.downloads, mr)
        relabel_csvs(task, a.downloads)


if __name__ == "__main__":
    main()
