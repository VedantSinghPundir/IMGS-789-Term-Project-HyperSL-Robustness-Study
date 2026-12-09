
from pathlib import Path

import numpy as np

from src.dataset import load_indian_pines, get_labeled_pixels


ROOT = Path(__file__).resolve().parent.parent

SPLIT_PATH = ROOT / "data/indian_pines_split_v2_seed42.npz"

PATCH_SIZE = 5


def count_patch_overlaps(source_coords, target_coords, patch_size):
    """
    Measure how many target patches overlap at least
    one source patch.

    Two square patches overlap when their center
    coordinates are closer than patch_size pixels
    in both spatial dimensions.
    """

    source = np.asarray(source_coords)
    target = np.asarray(target_coords)

    overlapping = np.zeros(len(target), dtype=bool)
    nearest_distance = np.full(len(target), np.inf)

    for i, (row, col) in enumerate(target):

        differences = np.abs(source - [row, col])

        # Chebyshev distance between patch centers.
        distances = differences.max(axis=1)

        nearest_distance[i] = distances.min()

        overlapping[i] = np.any(distances < patch_size)

    return overlapping, nearest_distance


def main():

    image, labels = load_indian_pines()

    _, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    split = np.load(SPLIT_PATH)

    train_idx = split["train_idx"]
    val_idx = split["val_idx"]
    test_idx = split["test_idx"]

    train_coords = coordinates[train_idx]
    val_coords = coordinates[val_idx]
    test_coords = coordinates[test_idx]

    print("=== Split Summary ===")
    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Testing:", len(test_idx))

    # Check duplicate indices.
    assert not np.intersect1d(train_idx, val_idx).size
    assert not np.intersect1d(train_idx, test_idx).size
    assert not np.intersect1d(val_idx, test_idx).size

    print("\nNo duplicate sample indices.")

    comparisons = [
        ("Train vs Validation", train_coords, val_coords),
        ("Train vs Test", train_coords, test_coords),
        ("Validation vs Test", val_coords, test_coords),
    ]

    print("\n=== Spatial Patch Overlap ===")

    for name, source, target in comparisons:

        overlaps, distances = count_patch_overlaps(
            source,
            target,
            PATCH_SIZE,
        )

        print(f"\n{name}")
        print("Overlapping patches:", overlaps.sum())
        print("Target samples:", len(target))
        print(f"Overlap rate: {overlaps.mean():.2%}")
        print("Minimum center distance:", distances.min())

    # Per-class training/test overlap.
    overlaps, _ = count_patch_overlaps(
        train_coords,
        test_coords,
        PATCH_SIZE,
    )

    print("\n=== Per-Class Train/Test Overlap ===")

    test_targets = targets[test_idx]

    for class_id in range(16):

        mask = test_targets == class_id

        class_overlap = overlaps[mask]

        print(
            f"Class {class_id + 1:2d}: "
            f"{class_overlap.mean():.2%} overlap "
            f"({class_overlap.sum()}/{mask.sum()})"
        )


if __name__ == "__main__":
    main()
