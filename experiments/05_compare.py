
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
from src.attacks import fgsm_attack, pgd_attack
from src.evaluate import run_inference
from src.metrics import (
    overall_accuracy,
    average_accuracy,
    kappa_score,
    per_class_accuracy,
    robust_accuracy,
    attack_success_rate,
    expected_calibration_error,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NOISE_SIGMAS = [0.001, 0.005, 0.01, 0.05, 0.1]
ATTACK_EPSILONS = [0.001, 0.005, 0.01]
# A single representative PGD iteration count is used here
# (rather than the full 10/20/30 sweep from 03_adversarial_attacks.py)
# to keep the final head-to-head comparison tractable; the full
# sweep for each model individually can still be produced by
# running 03_adversarial_attacks.py --checkpoint <path> directly.
PGD_ITERATIONS = 20

# NOTE: same reasoning as 03_adversarial_attacks.py and
# 04_adversarial_finetune.py -- this loader is used for FGSM/PGD
# too, which need gradients w.r.t. the input, not just plain
# forward-only inference, so it needs a small batch size like 16,
# not the inference-only-safe 64 used by 02_gaussian_noise.py.
TEST_BATCH_SIZE = 16


def load_model(checkpoint_path):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = load_hypersl(device=DEVICE)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    return model, saved["patch_size"]


def evaluate_model(name, model, test_loader, wavelengths):
    """
    Run the full clean / Gaussian-noise / FGSM / PGD evaluation
    suite for one model and return a single summary dict
    covering every metric the project's trade-off analysis
    (objective 5) needs: clean accuracy, robust accuracy, attack
    success rate, per-class accuracy, confidence calibration,
    and spectral distortion.
    """
    summary = {"name": name}

    clean_result = run_inference(model, test_loader, wavelengths, DEVICE)

    clean_oa = overall_accuracy(clean_result["y_true"], clean_result["y_pred"])
    clean_aa = average_accuracy(clean_result["y_true"], clean_result["y_pred"])
    clean_kappa = kappa_score(clean_result["y_true"], clean_result["y_pred"])
    clean_per_class, _ = per_class_accuracy(
        clean_result["y_true"], clean_result["y_pred"]
    )
    clean_ece = expected_calibration_error(
        clean_result["confidence"], clean_result["y_true"], clean_result["y_pred"]
    )

    summary["clean"] = {
        "overall_accuracy": float(clean_oa),
        "average_accuracy": float(clean_aa),
        "kappa": float(clean_kappa),
        "per_class_accuracy": clean_per_class.tolist(),
        "ece": float(clean_ece),
    }

    summary["noise"] = []
    for sigma in NOISE_SIGMAS:

        perturb_fn = partial(
            gaussian_noise_perturb, sigma=sigma, generator=make_generator(SEED)
        )
        result = run_inference(
            model, test_loader, wavelengths, DEVICE, perturb_fn=perturb_fn
        )

        oa = robust_accuracy(result["y_true"], result["y_pred"])
        ece = expected_calibration_error(
            result["confidence"], result["y_true"], result["y_pred"]
        )

        summary["noise"].append(
            {
                "sigma": sigma,
                "overall_accuracy": float(oa),
                "accuracy_drop": float(clean_oa - oa),
                "ece": float(ece),
                "spectral_distortion": result["distortion"],
            }
        )

    summary["fgsm"] = []
    for eps in ATTACK_EPSILONS:

        perturb_fn = partial(fgsm_attack, eps=eps)
        result = run_inference(
            model, test_loader, wavelengths, DEVICE, perturb_fn=perturb_fn
        )

        oa = robust_accuracy(result["y_true"], result["y_pred"])
        asr = attack_success_rate(
            result["y_true"], clean_result["y_pred"], result["y_pred"]
        )

        summary["fgsm"].append(
            {
                "eps": eps,
                "robust_accuracy": float(oa),
                "attack_success_rate": float(asr),
                "spectral_distortion": result["distortion"],
            }
        )

    summary["pgd"] = []
    for eps in ATTACK_EPSILONS:

        perturb_fn = partial(pgd_attack, eps=eps, num_iterations=PGD_ITERATIONS)
        result = run_inference(
            model, test_loader, wavelengths, DEVICE, perturb_fn=perturb_fn
        )

        oa = robust_accuracy(result["y_true"], result["y_pred"])
        asr = attack_success_rate(
            result["y_true"], clean_result["y_pred"], result["y_pred"]
        )

        summary["pgd"].append(
            {
                "eps": eps,
                "num_iterations": PGD_ITERATIONS,
                "robust_accuracy": float(oa),
                "attack_success_rate": float(asr),
                "spectral_distortion": result["distortion"],
            }
        )

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare the clean baseline HyperSL checkpoint against an "
            "adversarially fine-tuned checkpoint across clean accuracy, "
            "Gaussian noise robustness, FGSM/PGD robustness, attack "
            "success rate, per-class accuracy, and calibration "
            "(objective 5: the clean-vs-robust trade-off analysis)."
        )
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=str,
        default=str(
            PROJECT_ROOT / "results" / "baseline_paper_5" / "final_checkpoint.pt"
        ),
    )
    parser.add_argument(
        "--finetuned-checkpoint",
        type=str,
        required=True,
        help="Checkpoint produced by 04_adversarial_finetune.py.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TEST_BATCH_SIZE,
        help="Batch size for the eval loader. FGSM/PGD need gradients "
        "w.r.t. the input, which uses much more GPU memory per "
        "sample than plain inference -- lower this if you hit a "
        "CUDA OOM.",
    )
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / "results" / "comparison"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)

    image, labels = load_indian_pines()
    image = normalize_image(image)
    _, targets, coordinates = get_labeled_pixels(image, labels)
    _, _, test_idx = create_v2_split(targets, seed=SEED)

    wavelengths = torch.tensor(
        load_indian_pines_wavelengths(), dtype=torch.float32, device=DEVICE
    ).unsqueeze(0)

    baseline_model, baseline_patch_size = load_model(args.baseline_checkpoint)
    finetuned_model, finetuned_patch_size = load_model(args.finetuned_checkpoint)

    assert baseline_patch_size == finetuned_patch_size, (
        "Baseline and fine-tuned checkpoints use different patch sizes; "
        "the comparison requires matching patch sizes so both models "
        "see identical inputs."
    )

    test_dataset = IndianPinesDataset(
        image, targets, coordinates, test_idx, patch_size=baseline_patch_size
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    print("\nEvaluating clean baseline model...")
    baseline_summary = evaluate_model(
        "clean_baseline", baseline_model, test_loader, wavelengths
    )

    print("\nEvaluating adversarially fine-tuned model...")
    finetuned_summary = evaluate_model(
        "adversarially_finetuned", finetuned_model, test_loader, wavelengths
    )

    print("\n=== Trade-off Summary ===")
    print(f"{'Metric':<32} {'Baseline':>12} {'Adv Fine-tuned':>16}")

    print(
        f"{'Clean OA':<32} "
        f"{baseline_summary['clean']['overall_accuracy']:>12.2%} "
        f"{finetuned_summary['clean']['overall_accuracy']:>16.2%}"
    )
    print(
        f"{'Clean AA':<32} "
        f"{baseline_summary['clean']['average_accuracy']:>12.2%} "
        f"{finetuned_summary['clean']['average_accuracy']:>16.2%}"
    )
    print(
        f"{'Clean ECE':<32} "
        f"{baseline_summary['clean']['ece']:>12.4f} "
        f"{finetuned_summary['clean']['ece']:>16.4f}"
    )

    for b_entry, f_entry in zip(baseline_summary["noise"], finetuned_summary["noise"]):
        label = f"Noise sigma={b_entry['sigma']} acc"
        print(
            f"{label:<32} "
            f"{b_entry['overall_accuracy']:>12.2%} "
            f"{f_entry['overall_accuracy']:>16.2%}"
        )

    for b_entry, f_entry in zip(baseline_summary["pgd"], finetuned_summary["pgd"]):
        label = f"PGD eps={b_entry['eps']} robust acc"
        print(
            f"{label:<32} "
            f"{b_entry['robust_accuracy']:>12.2%} "
            f"{f_entry['robust_accuracy']:>16.2%}"
        )

    output = {
        "baseline_checkpoint": str(args.baseline_checkpoint),
        "finetuned_checkpoint": str(args.finetuned_checkpoint),
        "baseline": baseline_summary,
        "finetuned": finetuned_summary,
    }

    output_path = results_dir / "comparison_results.json"

    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
