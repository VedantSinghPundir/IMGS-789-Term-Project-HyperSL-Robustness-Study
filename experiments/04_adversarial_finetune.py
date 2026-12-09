
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    IndianPinesDataset,
)
from src.model import load_hypersl
from src.split import create_v2_split, SEED
from src.wavelengths import load_indian_pines_wavelengths
from src.train import set_seed, adversarial_train_one_epoch
from src.attacks import pgd_attack
from src.evaluate import run_inference
from src.metrics import overall_accuracy, robust_accuracy


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TEST_BATCH_SIZE = 64


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Adversarially fine-tune a HyperSL checkpoint using "
            "standard PGD adversarial training (Madry et al., 2018): "
            "every training batch is replaced by its PGD adversarial "
            "counterpart before the optimizer step (objective 4 of "
            "the robustness project)."
        )
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=str(
            PROJECT_ROOT / "results" / "baseline_paper_5" / "final_checkpoint.pt"
        ),
        help="Clean checkpoint to start adversarial fine-tuning from.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Adversarial fine-tuning epochs (fewer than the 100-epoch "
        "clean baseline, since this continues from a trained model).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=16,
        help="Batch size for the periodic test-set eval loader. "
        "Must stay small like --batch-size (not the inference-only "
        "64 used by 02_gaussian_noise.py / 03_adversarial_attacks.py's "
        "clean passes) because the PGD-robust check here also needs "
        "gradients, same as training -- this was the exact bug that "
        "caused a CUDA OOM at the first eval_every checkpoint despite "
        "training itself running fine at batch 16.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Path to a results/adversarial_finetune/latest_checkpoint.pt "
        "saved by a previous (e.g. crashed) run of this script, to "
        "continue training from instead of starting over from "
        "--init-checkpoint.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.005,
        help="Training-time PGD perturbation budget "
        "(the middle of the project's eps sweep, 0.001/0.005/0.01).",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=10,
        help="PGD steps used while generating training adversarial "
        "examples (kept small relative to the 10/20/30 eval sweep "
        "to keep per-epoch cost reasonable).",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=5,
        help="Evaluate clean + PGD-robust test accuracy every N epochs.",
    )
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / "results" / "adversarial_finetune"
    results_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    print("Device:", DEVICE)
    print("Init checkpoint:", args.init_checkpoint)
    print(
        f"Adversarial training: eps={args.eps}, "
        f"iterations={args.num_iterations}, epochs={args.epochs}"
    )

    # 1. Load dataset and the same paper-protocol split
    #    (train = train+val pools merged, 1,031 samples; test
    #    held out, 9,218 samples) used to produce init_checkpoint.
    image, labels = load_indian_pines()
    image = normalize_image(image)
    _, targets, coordinates = get_labeled_pixels(image, labels)

    train_pool_idx, val_pool_idx, test_idx = create_v2_split(targets, seed=SEED)
    train_idx = np.concatenate([train_pool_idx, val_pool_idx])

    assert len(train_idx) == 1031
    assert len(test_idx) == 9218

    # 2. Load the clean checkpoint to adversarially fine-tune, or
    #    resume from a previous run's saved progress if given.
    resuming = args.resume_checkpoint is not None
    load_path = args.resume_checkpoint if resuming else args.init_checkpoint

    init_saved = torch.load(load_path, map_location="cpu", weights_only=True)
    patch_size = init_saved["patch_size"]

    start_epoch = init_saved["epoch"] + 1 if resuming else 1

    if resuming:
        print(f"Resuming from {load_path} after epoch {init_saved['epoch']}")

    train_dataset = IndianPinesDataset(
        image, targets, coordinates, train_idx, patch_size=patch_size
    )
    test_dataset = IndianPinesDataset(
        image, targets, coordinates, test_idx, patch_size=patch_size
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=0
    )

    wavelengths = torch.tensor(
        load_indian_pines_wavelengths(), dtype=torch.float32, device=DEVICE
    ).unsqueeze(0)

    model = load_hypersl(device=DEVICE)
    model.load_state_dict(init_saved["model_state_dict"], strict=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    if resuming and "optimizer_state_dict" in init_saved:
        optimizer.load_state_dict(init_saved["optimizer_state_dict"])

    eval_attack = partial(pgd_attack, eps=args.eps, num_iterations=args.num_iterations)

    history = []

    for epoch in range(start_epoch, args.epochs + 1):

        train_loss, train_adv_accuracy = adversarial_train_one_epoch(
            model,
            tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}"),
            wavelengths,
            optimizer,
            DEVICE,
            eps=args.eps,
            num_iterations=args.num_iterations,
            criterion=criterion,
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Adv Loss: {train_loss:.4f} | "
            f"Train Adv Acc: {train_adv_accuracy:.2%}",
            flush=True,
        )

        entry = {
            "epoch": epoch,
            "train_adv_loss": train_loss,
            "train_adv_accuracy": train_adv_accuracy,
        }

        if epoch % args.eval_every == 0 or epoch == args.epochs:

            clean_result = run_inference(model, test_loader, wavelengths, DEVICE)
            clean_acc = overall_accuracy(clean_result["y_true"], clean_result["y_pred"])

            adv_result = run_inference(
                model, test_loader, wavelengths, DEVICE, perturb_fn=eval_attack
            )
            adv_acc = robust_accuracy(adv_result["y_true"], adv_result["y_pred"])

            print(
                f"           Test Clean Acc: {clean_acc:.2%} | "
                f"Test PGD-Robust Acc: {adv_acc:.2%}",
                flush=True,
            )

            entry["test_clean_accuracy"] = float(clean_acc)
            entry["test_robust_accuracy"] = float(adv_acc)

            # Rolling checkpoint: overwritten each time, so a later
            # crash (e.g. a CUDA OOM during a periodic eval) only
            # costs up to --eval-every epochs of progress, not the
            # whole run. Resume with --resume-checkpoint pointing
            # at this file.
            latest_checkpoint_path = results_dir / "latest_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "seed": SEED,
                    "patch_size": patch_size,
                    "adv_train_eps": args.eps,
                    "adv_train_iterations": args.num_iterations,
                    "init_checkpoint": str(args.init_checkpoint),
                },
                latest_checkpoint_path,
            )
            print(f"           Rolling checkpoint saved (epoch {epoch}).", flush=True)

        history.append(entry)

    checkpoint_path = (
        results_dir / f"adv_finetuned_eps{args.eps}_iters{args.num_iterations}.pt"
    )

    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "seed": SEED,
            "patch_size": patch_size,
            "adv_train_eps": args.eps,
            "adv_train_iterations": args.num_iterations,
            "init_checkpoint": str(args.init_checkpoint),
        },
        checkpoint_path,
    )

    with open(results_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=4)

    print("\nAdversarial fine-tuning complete!")
    print("Checkpoint saved to:", checkpoint_path)


if __name__ == "__main__":
    main()
