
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
from src.attacks import fgsm_attack, pgd_attack
from src.evaluate import run_inference
from src.metrics import (
    overall_accuracy,
    average_accuracy,
    kappa_score,
    per_class_accuracy,
    robust_accuracy,
    attack_success_rate,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FGSM_EPSILONS = [0.001, 0.005, 0.01]
PGD_EPSILONS = [0.001, 0.005, 0.01]
PGD_ITERATIONS = [10, 20, 30]

# NOTE: lower than 02_gaussian_noise.py's batch size (64) on
# purpose. That script only runs the model forward under
# torch.no_grad(), which doesn't need to keep activations around
# for backprop. FGSM/PGD here DO need a real gradient w.r.t. the
# input at every step, so PyTorch has to retain the full forward
# activation graph -- several times more GPU memory per sample
# than plain inference at the same batch size. 64 OOM'd on a 16GB
# A16 partway through the attack sweep; 16 is a safer default.
# Override with --batch-size if you have more headroom or still
# need to go lower.
TEST_BATCH_SIZE = 16


def summarize(name, y_true, y_pred_clean, y_pred_adv, distortion):

    oa = robust_accuracy(y_true, y_pred_adv)
    aa = average_accuracy(y_true, y_pred_adv)
    kappa = kappa_score(y_true, y_pred_adv)
    asr = attack_success_rate(y_true, y_pred_clean, y_pred_adv)
    per_class_acc, class_counts = per_class_accuracy(y_true, y_pred_adv)

    print(
        f"{name:<28} | Robust Acc: {oa:.2%} | "
        f"Attack Success Rate: {asr:.2%} | Kappa: {kappa:.4f}"
    )

    return {
        "name": name,
        "robust_accuracy": float(oa),
        "average_accuracy": float(aa),
        "kappa": float(kappa),
        "attack_success_rate": float(asr),
        "per_class_accuracy": per_class_acc.tolist(),
        "spectral_distortion": distortion,
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained HyperSL checkpoint's vulnerability to "
            "FGSM and PGD adversarial attacks across several "
            "perturbation strengths (objective 3 of the robustness "
            "project)."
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
        "--batch-size",
        type=int,
        default=TEST_BATCH_SIZE,
        help="Batch size for the attack/eval loader. PGD/FGSM need "
        "gradients w.r.t. the input, which uses much more GPU "
        "memory per sample than plain inference -- lower this if "
        "you hit a CUDA OOM.",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    results_dir = checkpoint_path.parent / "adversarial_attacks"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Checkpoint:", checkpoint_path)

    image, labels = load_indian_pines()
    image = normalize_image(image)
    _, targets, coordinates = get_labeled_pixels(image, labels)
    _, _, test_idx = create_v2_split(targets, seed=SEED)

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    patch_size = saved["patch_size"]

    print("Checkpoint epoch:", saved["epoch"])
    print("Checkpoint patch size:", patch_size)

    test_dataset = IndianPinesDataset(
        image, targets, coordinates, test_idx, patch_size=patch_size
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = load_hypersl(device=DEVICE)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()

    wavelengths = torch.tensor(
        load_indian_pines_wavelengths(), dtype=torch.float32, device=DEVICE
    ).unsqueeze(0)

    # Clean predictions: needed both as a reference baseline and
    # to compute attack success rate per sample (it excludes
    # samples the clean model already got wrong).
    clean_result = run_inference(model, test_loader, wavelengths, DEVICE)
    clean_oa = overall_accuracy(clean_result["y_true"], clean_result["y_pred"])

    print("\n=== Clean Test Results ===")
    print(f"Overall Accuracy: {clean_oa:.2%}")

    all_results = {
        "checkpoint": str(checkpoint_path),
        "clean": {"overall_accuracy": float(clean_oa)},
        "fgsm": [],
        "pgd": [],
    }

    print("\n=== FGSM Robustness ===")

    for eps in FGSM_EPSILONS:

        perturb_fn = partial(fgsm_attack, eps=eps)

        result = run_inference(
            model, test_loader, wavelengths, DEVICE, perturb_fn=perturb_fn
        )

        summary = summarize(
            f"FGSM eps={eps}",
            result["y_true"],
            clean_result["y_pred"],
            result["y_pred"],
            result["distortion"],
        )
        summary["eps"] = eps

        all_results["fgsm"].append(summary)

    print("\n=== PGD Robustness ===")

    for eps in PGD_EPSILONS:
        for num_iterations in PGD_ITERATIONS:

            perturb_fn = partial(pgd_attack, eps=eps, num_iterations=num_iterations)

            result = run_inference(
                model, test_loader, wavelengths, DEVICE, perturb_fn=perturb_fn
            )

            summary = summarize(
                f"PGD eps={eps} iters={num_iterations}",
                result["y_true"],
                clean_result["y_pred"],
                result["y_pred"],
                result["distortion"],
            )
            summary["eps"] = eps
            summary["num_iterations"] = num_iterations
            summary["alpha"] = 2.5 * eps / num_iterations

            all_results["pgd"].append(summary)

    output_path = results_dir / "adversarial_results.json"

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
