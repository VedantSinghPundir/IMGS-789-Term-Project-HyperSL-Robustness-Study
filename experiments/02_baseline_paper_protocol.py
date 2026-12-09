
import argparse
import random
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


# --------------------------------------------------
# Experiment settings
# --------------------------------------------------

# Paper-reported defaults (Kong et al., 2025, Section IV-B):
# 150 epochs, AdamW, lr=1e-4, weight_decay=0.05. Weight decay in
# particular matters a lot here -- fine-tuning an entire pretrained
# transformer end-to-end on only 1,031 training samples overfits
# fast without it (see 01_baseline.py's training log: train acc
# hits 100% by epoch 56 while val acc keeps oscillating).
EPOCHS = 150
EVAL_EVERY = 20
TEST_BATCH_SIZE = 64
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.05

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(model, loader, wavelengths, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for patches, labels in tqdm(
            loader, desc="Evaluating", leave=False
        ):

            patches = patches.to(DEVICE)
            labels = labels.to(DEVICE)

            batch_wavelengths = wavelengths.expand(
                patches.size(0), -1
            )

            logits = model(patches, batch_wavelengths)

            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# --------------------------------------------------
# Main training experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "HyperSL Indian Pines baseline, following the "
            "paper's per-class training allocation "
            "(1,031 train / 9,218 test, no validation set)."
        )
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=5,
        help="Spatial patch size (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size (default: 16).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Training epochs (paper default: {EPOCHS}).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
        help=f"AdamW learning rate (paper default: {LEARNING_RATE}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=WEIGHT_DECAY,
        help=f"AdamW weight decay (paper default: {WEIGHT_DECAY}).",
    )
    parser.add_argument(
        "--class-weighted",
        action="store_true",
        help=(
            "Weight the training loss by inverse class frequency "
            "(computed from the actual training set). Off by "
            "default to match the paper's plain CrossEntropyLoss; "
            "try this when a few minority classes (e.g. Oats with "
            "only 2 training pixels) are dragging down Average "
            "Accuracy while Overall Accuracy looks fine -- that "
            "pattern means majority-class gradients are drowning "
            "out the rare classes during end-to-end fine-tuning."
        ),
    )
    args = parser.parse_args()

    patch_size = args.patch_size
    batch_size = args.batch_size
    epochs = args.epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    class_weighted = args.class_weighted

    results_dir_name = f"baseline_paper_{patch_size}"
    if args.class_weighted:
        results_dir_name += "_classweighted"

    results_dir = PROJECT_ROOT / "results" / results_dir_name
    results_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    print("Device:", DEVICE)
    print("Patch size:", patch_size)
    print("Train batch size:", batch_size)
    print("Test batch size:", TEST_BATCH_SIZE)
    print("Epochs:", epochs)
    print("Learning rate:", learning_rate)
    print("Weight decay:", weight_decay)
    print("Class-weighted loss:", class_weighted)

    # Load and normalize Indian Pines.
    image, labels = load_indian_pines()
    image = normalize_image(image)

    _, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    # Paper-aligned per-class allocation: merge the train/val
    # pools into a single training set (1,031 samples total,
    # no validation split) and keep the held-out test set
    # (9,218 samples) exactly as produced by create_v2_split.
    train_pool_idx, val_pool_idx, test_idx = create_v2_split(
        targets,
        seed=SEED,
    )

    train_idx = np.concatenate([train_pool_idx, val_pool_idx])

    assert len(train_idx) == 1031
    assert len(test_idx) == 9218

    train_dataset = IndianPinesDataset(
        image,
        targets,
        coordinates,
        train_idx,
        patch_size=patch_size,
    )

    test_dataset = IndianPinesDataset(
        image,
        targets,
        coordinates,
        test_idx,
        patch_size=patch_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Prepare wavelength tensor.
    wavelengths = torch.tensor(
        load_indian_pines_wavelengths(),
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(0)

    # Initialize with official pretrained weights.
    model = load_hypersl(device=DEVICE)

    if class_weighted:
        # Inverse-frequency class weights, computed from the
        # actual training set (not the full dataset): a class
        # with few training pixels (e.g. Oats, 2 pixels) gets a
        # proportionally larger weight so its loss contribution
        # isn't drowned out by majority classes (e.g.
        # Soybean-mintill, 246 pixels) during end-to-end
        # fine-tuning of the whole pretrained encoder.
        train_class_counts = np.bincount(
            targets[train_idx], minlength=16
        ).astype(np.float32)

        assert (train_class_counts > 0).all(), (
            "Every class must have at least one training sample "
            "to compute inverse-frequency weights."
        )

        class_weights = train_class_counts.sum() / (
            16 * train_class_counts
        )

        print("Class weights:", class_weights.tolist())

        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(
                class_weights, dtype=torch.float32, device=DEVICE
            )
        )
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history = []

    for epoch in range(1, epochs + 1):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}/{epochs}",
        )

        for patches, batch_labels in progress:

            patches = patches.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            batch_wavelengths = wavelengths.expand(
                patches.size(0), -1
            )

            optimizer.zero_grad()

            logits = model(
                patches,
                batch_wavelengths,
            )

            loss = criterion(
                logits,
                batch_labels,
            )

            loss.backward()
            optimizer.step()

            running_loss += (
                loss.item() * batch_labels.size(0)
            )

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == batch_labels
            ).sum().item()

            total += batch_labels.size(0)

            progress.set_postfix(
                loss=running_loss / total,
                acc=correct / total,
            )

        train_loss = running_loss / total
        train_accuracy = correct / total

        # Evaluate on the test set periodically, for logging
        # only. These numbers never influence checkpointing
        # or model selection.
        test_loss = float("nan")
        test_accuracy = float("nan")

        if epoch % EVAL_EVERY == 0 or epoch == epochs:

            test_loss, test_accuracy = evaluate(
                model,
                test_loader,
                wavelengths,
                criterion,
            )

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.2%} | "
                f"Test Loss: {test_loss:.4f} | "
                f"Test Acc: {test_accuracy:.2%}",
                flush=True,
            )

        else:

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.2%}",
                flush=True,
            )

        history.append([
            epoch,
            train_loss,
            train_accuracy,
            test_loss,
            test_accuracy,
        ])

    # Final evaluation on the test set.
    final_test_loss, final_test_accuracy = evaluate(
        model,
        test_loader,
        wavelengths,
        criterion,
    )

    print(
        f"\nFinal Test Loss: {final_test_loss:.4f} | "
        f"Final Test Acc: {final_test_accuracy:.2%}"
    )

    # Save only the final-epoch checkpoint. There is no
    # best-epoch selection: this follows the paper's protocol
    # of training for a fixed number of epochs with no
    # validation-based early stopping.
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "test_accuracy": final_test_accuracy,
            "test_loss": final_test_loss,
            "seed": SEED,
            "patch_size": patch_size,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "class_weighted": class_weighted,
            "pretrained_checkpoint":
                "0_base_mask95_checkpoint.pt",
        },
        results_dir / "final_checkpoint.pt",
    )

    np.savetxt(
        results_dir / "training_history.csv",
        np.array(history),
        delimiter=",",
        header=(
            "epoch,train_loss,train_accuracy,"
            "test_loss,test_accuracy"
        ),
        comments="",
    )

    print("\nTraining complete!")
    print(f"Final test accuracy: {final_test_accuracy:.2%}")
    print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()
