
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    IndianPinesDataset,
)
from src.model import load_hypersl
from src.wavelengths import load_indian_pines_wavelengths


# --------------------------------------------------
# Experiment settings
# --------------------------------------------------

SEED = 42
EPOCHS = 100
BATCH_SIZE = 8
PATCH_SIZE = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "baseline"

CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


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

        for patches, labels in loader:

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

    set_seed(SEED)

    print("Device:", DEVICE)

    # Load and normalize Indian Pines.
    image, labels = load_indian_pines()
    image = normalize_image(image)

    _, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    # Reuse our fixed split.
    split = np.load(
        PROJECT_ROOT
        / "data"
        / "indian_pines_split_seed42.npz"
    )

    train_dataset = IndianPinesDataset(
        image,
        targets,
        coordinates,
        split["train_idx"],
        patch_size=PATCH_SIZE,
    )

    val_dataset = IndianPinesDataset(
        image,
        targets,
        coordinates,
        split["val_idx"],
        patch_size=PATCH_SIZE,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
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

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_accuracy = -1.0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for patches, batch_labels in train_loader:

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

        train_loss = running_loss / total
        train_accuracy = correct / total

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            wavelengths,
            criterion,
        )

        history.append([
            epoch,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
        ])

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2%} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.2%}",
            flush=True,
        )

        # Save the model with the highest validation accuracy.
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": val_accuracy,
                    "seed": SEED,
                    "patch_size": PATCH_SIZE,
                    "pretrained_checkpoint":
                        "0_base_mask95_checkpoint.pt",
                },
                CHECKPOINT_DIR / "indian_pines_baseline_best.pt",
            )

    np.savetxt(
        RESULTS_DIR / "training_history.csv",
        np.array(history),
        delimiter=",",
        header=(
            "epoch,train_loss,train_accuracy,"
            "val_loss,val_accuracy"
        ),
        comments="",
    )

    print("\nTraining complete!")
    print(f"Best validation accuracy: {best_val_accuracy:.2%}")
    print("Best checkpoint saved in checkpoints/")


if __name__ == "__main__":
    main()
