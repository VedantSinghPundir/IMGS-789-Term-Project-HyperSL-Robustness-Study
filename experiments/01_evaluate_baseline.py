
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
)

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    IndianPinesDataset,
)
from src.model import load_hypersl
from src.wavelengths import make_wavelength_tensor


ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 8
CHECKPOINT = ROOT / "checkpoints/indian_pines_baseline_best.pt"
RESULTS = ROOT / "results/baseline"


def main():

    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset.
    image, labels = load_indian_pines()
    image = normalize_image(image)

    _, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    # 2. Load the original fixed split.
    split = np.load(
        ROOT / "data/indian_pines_split_seed42.npz"
    )

    # 3. Load the trained checkpoint.
    saved = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    print("Selected epoch:", saved["epoch"])
    print("Validation accuracy:", saved["val_accuracy"])

    patch_size = saved["patch_size"]

    test_dataset = IndianPinesDataset(
        image,
        targets,
        coordinates,
        split["test_idx"],
        patch_size=patch_size,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # 4. Create the official classifier.
    model = load_hypersl(device=DEVICE)

    # Replace initial weights with our trained classifier.
    model.load_state_dict(
        saved["model_state_dict"],
        strict=True,
    )

    model.eval()

    all_true = []
    all_pred = []

    # 5. Evaluate without updating parameters.
    with torch.no_grad():

        for patches, batch_labels in test_loader:

            patches = patches.to(DEVICE)

            wavelengths = make_wavelength_tensor(
                patches.size(0),
                device=DEVICE,
            )

            logits = model(patches, wavelengths)

            predictions = logits.argmax(dim=1)

            all_true.extend(batch_labels.numpy())
            all_pred.extend(predictions.cpu().numpy())

    y_true = np.asarray(all_true)
    y_pred = np.asarray(all_pred)

    # 6. Calculate metrics.
    oa = accuracy_score(y_true, y_pred)
    aa = balanced_accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    cm = confusion_matrix(
        y_true, y_pred, labels=np.arange(16)
    )

    class_counts = cm.sum(axis=1)

    per_class = np.divide(
        np.diag(cm),
        class_counts,
        out=np.zeros(16, dtype=float),
        where=class_counts > 0,
    )

    print("\n=== Clean Test Results ===")
    print(f"Test samples: {len(y_true)}")
    print(f"Overall Accuracy: {oa:.2%}")
    print(f"Average Accuracy: {aa:.2%}")
    print(f"Cohen's Kappa: {kappa:.4f}")

    print("\n=== Per-Class Accuracy ===")

    for i, acc in enumerate(per_class):
        print(
            f"Class {i + 1:2d}: "
            f"{acc:.2%} ({class_counts[i]} pixels)"
        )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(16),
            zero_division=0,
        )
    )

    # 7. Save results.
    metrics = {
        "checkpoint_epoch": int(saved["epoch"]),
        "test_samples": int(len(y_true)),
        "overall_accuracy": float(oa),
        "average_accuracy": float(aa),
        "kappa": float(kappa),
        "per_class_accuracy": per_class.tolist(),
    }

    with open(RESULTS / "clean_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    np.savez(
        RESULTS / "clean_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        confusion_matrix=cm,
        test_idx=split["test_idx"],
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()
