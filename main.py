
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s"
)
logger = logging.getLogger(__name__)


def run_gui():
    from gui.tkinter_app import main as gui_main

    logger.info("Launching Tkinter GUI …")
    gui_main()


def run_single_inference(image_path: str, checkpoint_path: str):
    """CLI mode: predict on one image, print results, save heatmap."""
    import torch
    from PIL import Image
    from torchvision import transforms
    from models.cnn_transformer_model import build_model
    from explainability.gradcam import GradCAM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    model = build_model(pretrained=False).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(f"Model loaded (epoch {ckpt.get('epoch','?')})")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    # Same face crop as the GUI and camera capture (Haar, largest face, 20% padding)
    from explainability.face_crop import crop_face

    face = crop_face(Image.open(image_path).convert("RGB"))
    img = face.image
    if face.found:
        logger.info(f"Face detected – analysing crop {face.crop_box} of {face.source_size}")
    else:
        logger.warning(face.message)
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        # Third output (pseudo-health head, trained on age-derived labels) is ignored.
        age_pred, gender_logits, _ = model(tensor)

    age = float(age_pred.item())
    gender = "Female" if gender_logits.argmax(dim=1).item() == 1 else "Male"

    from explainability.health_schema import (
        CONDITION_TITLES, MEDICAL_NOTICE, METHOD_NAMES, build_health,
        cnn_text, geometry_text,
    )

    # Method B: facial geometry
    geometry = None
    try:
        from explainability.health_markers import HealthMarkerDetector

        geometry = HealthMarkerDetector().predict(img, age=age)
    except Exception as e:
        logger.warning(f"Geometry health markers unavailable: {e}")

    # Method A: learned EfficientNet-B3 models
    cnn, hc, metrics = None, None, {}
    try:
        from explainability.health_cnn import TASKS, get_health_cnn, load_metrics

        hc = get_health_cnn()
        cnn = hc.predict(img, face_box=face.face_box, detect=False)
        metrics = {t: load_metrics(t) for t in TASKS}
    except Exception as e:
        logger.warning(f"Learned health models unavailable: {e}")

    health = build_health(cnn, geometry, metrics)

    print("\n─── Prediction Results ─────────────────────────────────")
    print(f"  Age    : {age:.1f} years")
    print(f"  Gender : {gender}")
    if not face.found:
        print(f"  ({face.message})")
    for task, entry in health.items():
        c = entry["cnn"]
        print(f"  {CONDITION_TITLES[task]}")
        acc = ""
        if c and c.get("validated_accuracy"):
            acc = f"   [validated accuracy {c['validated_accuracy']}" + (
                ", LOW RELIABILITY]" if c["low_reliability"] else "]")
        print(f"    {METHOD_NAMES['cnn']:<18}: {cnn_text(c)}{acc}")
        print(f"    {METHOD_NAMES['geometry']:<18}: {geometry_text(entry['geometry'])}")
    if cnn is not None:
        print(f"  ({cnn['_folds']}-fold ensemble)")
    print(f"  {MEDICAL_NOTICE}")
    print("────────────────────────────────────────────────────────\n")

    # Save Grad-CAM
    gcam = GradCAM(model, target_layer=model.cnn_features[-1])
    heatmap = gcam.generate(tensor.clone(), target="age")
    overlay = gcam.overlay(img.resize((224, 224)), heatmap)
    out = Path(image_path).stem + "_gradcam.jpg"
    overlay.save(out)
    logger.info(f"Grad-CAM saved → {out}")
    gcam.remove_hooks()

    # Grad-CAM for the learned health models (fold 1)
    if hc is not None:
        for task in TASKS:
            if task in cnn:
                out = Path(image_path).stem + f"_gradcam_{task}.jpg"
                hc.gradcam(img, task, face_box=face.face_box, detect=False).save(out)
                logger.info(f"Grad-CAM ({task}) saved → {out}")


def run_evaluation(args):
    from evaluation.metrics import evaluate, print_results
    import torch
    from models.cnn_transformer_model import build_model
    from training.dataset_loader import build_dataloaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, val_loader = build_dataloaders(
        args.dataset,
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=4,
    )
    results = evaluate(model, val_loader, device)
    print_results(results)


def parse_args():
    p = argparse.ArgumentParser(description="Age & Gender Prediction System")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gui", action="store_true", help="Launch desktop GUI")
    mode.add_argument("--image", type=str, help="Path to image for CLI inference")
    mode.add_argument("--evaluate", action="store_true", help="Run evaluation pipeline")

    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument(
        "--dataset", type=str, default="utkface", choices=["utkface", "fairface"]
    )
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument(
        "--health-folds",
        type=int,
        default=None,
        choices=range(1, 6),
        help="Folds to ensemble for the health CNNs (default: HEALTH_FOLDS env var or 5)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.health_folds:
        import os

        os.environ["HEALTH_FOLDS"] = str(args.health_folds)

    if args.gui:
        run_gui()
    elif args.image:
        if not args.checkpoint:
            print("Error: --checkpoint required for --image mode.")
            sys.exit(1)
        run_single_inference(args.image, args.checkpoint)
    elif args.evaluate:
        if not (args.checkpoint and args.data_dir):
            print("Error: --checkpoint and --data_dir required for --evaluate mode.")
            sys.exit(1)
        run_evaluation(args)
