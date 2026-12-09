
from pathlib import Path

import numpy as np

from src.dataset import load_indian_pines, get_labeled_pixels
from src.split import create_spatial_split, PATCH_SIZE, SEED
from tests.test_spatial_leakage import count_patch_overlaps


ROOT = Path(__file__).resolve().parent


def main():
    image, labels = load_indian_pines()

    _, targets, coordinates = get_labeled_pixels(image, labels)

    train_idx, val_idx, test_idx = create_spatial_split(
        targets,
        coordinates,
        image_shape=labels.shape,
        seed=SEED,
    )

    # Verify all splits are mutually exclusive.
    assert not np.intersect1d(train_idx, val_idx).size
    assert not np.intersect1d(train_idx, test_idx).size
    assert not np.intersect1d(val_idx, test_idx).size

    print("=== HyperSL Spatially Disjoint Split ===")
    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Testing:", len(test_idx))

    print("\n=== Per-Class Distribution ===")
    print("Class | Train | Val | Test | Total")

    for class_id in range(16):
        train_count = np.sum(targets[train_idx] == class_id)
        val_count = np.sum(targets[val_idx] == class_id)
        test_count = np.sum(targets[test_idx] == class_id)
        total = train_count + val_count + test_count

        print(
            f"{class_id + 1:5d} | "
            f"{train_count:5d} | "
            f"{val_count:3d} | "
            f"{test_count:4d} | "
            f"{total:5d}"
        )

    train_coords = coordinates[train_idx]
    val_coords = coordinates[val_idx]
    test_coords = coordinates[test_idx]

    print("\n=== Spatial Patch Overlap (must be 0%) ===")

    for name, source, target in [
        ("Train vs Validation", train_coords, val_coords),
        ("Train vs Test", train_coords, test_coords),
        ("Validation vs Test", val_coords, test_coords),
    ]:
        overlaps, distances = count_patch_overlaps(
            source, target, PATCH_SIZE
        )
        print(
            f"{name}: {overlaps.sum()}/{len(target)} "
            f"({overlaps.mean():.2%}), "
            f"min center distance {distances.min()}"
        )

    output = ROOT / "data" / "indian_pines_split_spatial_seed42.npz"

    np.savez(
        output,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        coordinates=coordinates,
        seed=SEED,
    )

    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
