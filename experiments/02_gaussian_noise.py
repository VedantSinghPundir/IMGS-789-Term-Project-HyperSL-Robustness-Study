
import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    IndianPinesDataset,
)
from src.model import load_hypersl
from src.split import create_v2_split, SEED
from src.wavelengths import load_indian_pines_wavelengths
from src.noise import gaussian_noise_perturb, make_generator
from src.evaluate import run_inference
from src.metrics import (
    overall_accuracy,
    average_accuracy,
    kappa_score,
    per_class_accuracy,
    robust_accuracy,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NOISE_SIGMAS = [0.001, 0.005, 0.01, 0.05, 0.1]
TEST_BATCH_SIZE = 64


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained HyperSL checkpoint's robustness to "
            "additive Gaussian spectral noise at several standard "
            "deviations (objective 2 of the robustness project)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            PROJECT_ROOT / "results" / "baseline_paper_5" / "final_checkpoint.pt"
        ),
        help="Checkpoint saved by 02_baseline_paper_protocol.py "
        "(or 04_adversarial_finetune.py).",
    )
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=NOISE_SIGMAS,
        help="Gaussian noise standard deviations to evaluate.",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    results_dir = checkpoint_path.parent / "gaussian_noise"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Checkpoint:", checkpoint_path)

    # 1. Load dataset and the paper-protocol test split the
    #    checkpoint was trained/evaluated against.
    image, labels = load_indian_pines()
    image = normalize_image(image)

    _, targets, coordinates = get_labeled_pixels(image, labels)

    _, _, test_idx = create_v2_split(targets, seed=SEED)

    # 2. Load the trained checkpoint.
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    patch_size = saved["patch_size"]

    print("Checkpoint epoch:", saved["epoch"])
    print("Checkpoint patch size:", patch_size)

    test_dataset = IndianPinesDataset(
        image, targets, coordinates, test_idx, patch_size=patch_size
    )
    test_loader = DataLoader(
        test_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False, num_workers=0
    )

    # 3. Build the model and load the trained weights.
    model = load_hypersl(device=DEVICE)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()

    wavelengths = torch.tensor(
        load_indian_pines_wavelengths(), dtype=torch.float32, device=DEVICE
    ).unsqueeze(0)

    # 4. Clean baseline, for reference / accuracy-drop computation.
    clean_result = run_inference(model, test_loader, wavelengths, DEVICE)

    clean_oa = overall_accuracy(clean_result["y_true"], clean_result["y_pred"])
    clean_aa = average_accuracy(clean_result["y_true"], clean_result["y_pred"])
    clean_kappa = kappa_score(clean_result["y_true"], clean_result["y_pred"])

    print("\n=== Clean Test Results ===")
    print(f"Overall Accuracy: {clean_oa:.2%}")
    print(f"Average Accuracy: {clean_aa:.2%}")
    print(f"Cohen's Kappa: {clean_kappa:.4f}")

    all_results = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(saved["epoch"]),
        "clean": {
            "overall_accuracy": float(clean_oa),
            "average_accuracy": float(clean_aa),
            "kappa": float(clean_kappa),
        },
        "noise": [],
    }

    # 5. Evaluate under each Gaussian noise level.
    print("\n=== Gaussian Noise Robustness ===")

    for sigma in args.sigmas:

        perturb_fn = partial(
            gaussian_noise_perturb, sigma=sigma, generator=make_generator(SEED)
        )

        result = run_inference(
            model, test_loader, wavelengths, DEVICE, perturb_fn=perturb_fn
        )

        noisy_oa = robust_accuracy(result["y_true"], result["y_pred"])
        noisy_aa = average_accuracy(result["y_true"], result["y_pred"])
        noisy_kappa = kappa_score(result["y_true"], result["y_pred"])
        per_class_acc, class_counts = per_class_accuracy(
            result["y_true"], result["y_pred"]
        )

        print(
            f"sigma={sigma:<6} | "
            f"Overall Acc: {noisy_oa:.2%} | "
            f"Average Acc: {noisy_aa:.2%} | "
            f"Kappa: {noisy_kappa:.4f} | "
            f"Accuracy Drop: {clean_oa - noisy_oa:+.2%}"
        )

        all_results["noise"].append(
            {
                "sigma": sigma,
                "overall_accuracy": float(noisy_oa),
                "average_accuracy": float(noisy_aa),
                "kappa": float(noisy_kappa),
                "accuracy_drop": float(clean_oa - noisy_oa),
                "per_class_accuracy": per_class_acc.tolist(),
                "spectral_distortion": result["distortion"],
            }
        )

    output_path = results_dir / "gaussian_noise_results.json"

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
