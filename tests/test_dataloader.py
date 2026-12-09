
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    IndianPinesDataset,
)


def test_dataloader():

    image, labels = load_indian_pines()

    normalized = normalize_image(image)

    _, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    # Load the previously saved fixed split.
    split = np.load(
        "data/indian_pines_split_seed42.npz"
    )

    train_idx = split["train_idx"]
    val_idx = split["val_idx"]
    test_idx = split["test_idx"]

    train_dataset = IndianPinesDataset(
        normalized,
        targets,
        coordinates,
        train_idx,
        patch_size=5,
    )

    val_dataset = IndianPinesDataset(
        normalized,
        targets,
        coordinates,
        val_idx,
        patch_size=5,
    )

    test_dataset = IndianPinesDataset(
        normalized,
        targets,
        coordinates,
        test_idx,
        patch_size=5,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    # Retrieve one batch.
    patches, batch_labels = next(iter(train_loader))

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Testing samples:", len(test_dataset))

    print("Batch shape:", patches.shape)
    print("Labels shape:", batch_labels.shape)

    assert patches.shape == (8, 5, 5, 200)
    assert batch_labels.shape == (8,)

    assert torch.isfinite(patches).all()
    assert patches.min() >= 0
    assert patches.max() <= 1

    assert batch_labels.min() >= 0
    assert batch_labels.max() < 16

    print("DataLoader test passed!")


if __name__ == "__main__":
    test_dataloader()