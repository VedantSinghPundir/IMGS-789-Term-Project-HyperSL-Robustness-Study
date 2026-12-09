
from pathlib import Path

import numpy as np

from src.dataset import load_indian_pines, get_labeled_pixels


ROOT = Path(__file__).resolve().parent.parent
SEED = 42
VALIDATION_FRACTION = 0.20

# Training sample counts reported in the HyperSL paper.
PAPER_TRAIN_COUNTS = np.array([
    5, 143, 83, 24,
    49, 73, 3, 48,
    2, 98, 246, 60,
    21, 127, 39, 10,
], dtype=np.int64)


def create_v2_split(targets, seed=SEED):
    """
    Reproduce the paper's per-class training allocation.

    Reserve part of that allocation for validation.
    Leave the remaining labeled pixels for testing.

    All three subsets are disjoint by pixel index.
    """
    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []
    test_indices = []

    for class_id, paper_train_count in enumerate(
        PAPER_TRAIN_COUNTS
    ):
        class_indices = np.flatnonzero(
            targets == class_id
        )

        rng.shuffle(class_indices)

        if len(class_indices) <= paper_train_count:
            raise ValueError(
                f"Insufficient samples in class {class_id + 1}"
            )

        # Original paper's training allocation.
        allocated = class_indices[:paper_train_count]

        # Remaining pixels are the held-out test set.
        test = class_indices[paper_train_count:]

        # Reserve at least one validation sample per class.
        # Also keep at least one training sample per class.
        n_val = max(
            1,
            round(paper_train_count * VALIDATION_FRACTION),
        )
        n_val = min(n_val, paper_train_count - 1)

        val = allocated[:n_val]
        train = allocated[n_val:]

        train_indices.extend(train)
        val_indices.extend(val)
        test_indices.extend(test)

    return (
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(val_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
    )


PATCH_SIZE = 5

# Block size for spatial partitioning. Must be large enough
# that, after removing the boundary buffer, each block still
# has a usable interior region.
BLOCK_SIZE = 15

# Fraction of blocks assigned to each region. Assignment is
# by block count, not pixel count, since classes are not
# evenly distributed across blocks.
REGION_PROBS = {"train": 0.6, "val": 0.1, "test": 0.3}


def create_spatial_split(
    targets,
    coordinates,
    image_shape,
    seed=SEED,
    patch_size=PATCH_SIZE,
    block_size=BLOCK_SIZE,
    region_probs=REGION_PROBS,
):
    """
    Spatially disjoint split.

    The image is divided into blocks. Each block is assigned
    entirely to train, val, or test. Pixels near a block's
    edge are discarded so that no kept pixel's patch can reach
    into a block from a different region. This guarantees zero
    spatial patch overlap between regions, regardless of which
    classes land where.

    Per-class training/validation counts follow PAPER_TRAIN_COUNTS
    where enough spatially eligible pixels exist; rare, spatially
    clustered classes may fall short, since disjoint sampling
    cannot invent pixels a region doesn't have.
    """
    rng = np.random.default_rng(seed)

    # Buffer wide enough that two kept pixels on either side of
    # a block boundary are always >= patch_size apart. Each side
    # only needs half the gap, rounded up.
    buffer = -(-patch_size // 2)  # ceil(patch_size / 2)

    if block_size <= 2 * buffer:
        raise ValueError(
            "block_size must be larger than 2 * patch_size "
            "to leave a usable interior."
        )

    height, width = image_shape

    block_rows = np.arange(height) // block_size
    block_cols = np.arange(width) // block_size

    unique_block_rows = np.unique(block_rows)
    unique_block_cols = np.unique(block_cols)

    # Assign every block in the grid to a region up front, so
    # the assignment doesn't depend on which blocks happen to
    # contain labeled pixels.
    block_ids = [
        (br, bc)
        for br in unique_block_rows
        for bc in unique_block_cols
    ]

    rng.shuffle(block_ids)

    regions = list(region_probs.keys())
    probs = np.array(list(region_probs.values()))
    cumulative = np.cumsum(probs) / probs.sum()

    block_region = {}

    for i, block_id in enumerate(block_ids):
        fraction = i / len(block_ids)
        region_idx = np.searchsorted(cumulative, fraction, side="right")
        block_region[block_id] = regions[min(region_idx, len(regions) - 1)]

    # For each labeled pixel: which region its block belongs to,
    # and whether it survives the boundary buffer.
    rows = coordinates[:, 0]
    cols = coordinates[:, 1]

    pixel_block_row = rows // block_size
    pixel_block_col = cols // block_size

    local_row = rows % block_size
    local_col = cols % block_size

    # Edge blocks may be shorter than block_size; clamp the
    # buffer check to the block's actual extent.
    block_height = np.minimum(
        block_size, height - pixel_block_row * block_size
    )
    block_width = np.minimum(
        block_size, width - pixel_block_col * block_size
    )

    kept = (
        (local_row >= buffer)
        & (local_row < block_height - buffer)
        & (local_col >= buffer)
        & (local_col < block_width - buffer)
    )

    pixel_region = np.array([
        block_region[(int(pr), int(pc))]
        for pr, pc in zip(pixel_block_row, pixel_block_col)
    ])

    train_indices = []
    val_indices = []
    test_indices = []

    for class_id, paper_train_count in enumerate(PAPER_TRAIN_COUNTS):

        class_mask = targets == class_id

        train_pool = np.flatnonzero(
            class_mask & kept & (pixel_region == "train")
        )
        val_pool = np.flatnonzero(
            class_mask & kept & (pixel_region == "val")
        )
        test_pool = np.flatnonzero(
            class_mask & kept & (pixel_region == "test")
        )

        rng.shuffle(train_pool)
        rng.shuffle(val_pool)

        n_val_target = max(1, round(paper_train_count * VALIDATION_FRACTION))
        n_train_target = paper_train_count - n_val_target

        n_train = min(n_train_target, len(train_pool))
        n_val = min(n_val_target, len(val_pool))

        if n_train < n_train_target or n_val < n_val_target:
            print(
                f"Warning: class {class_id + 1} spatially limited "
                f"(train {n_train}/{n_train_target}, "
                f"val {n_val}/{n_val_target})"
            )

        train_indices.extend(train_pool[:n_train])
        val_indices.extend(val_pool[:n_val])
        test_indices.extend(test_pool)

    return (
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(val_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
    )


def main():
    image, labels = load_indian_pines()

    _, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    train_idx, val_idx, test_idx = create_v2_split(
        targets,
        seed=SEED,
    )

    # Verify all splits are mutually exclusive.
    assert not np.intersect1d(train_idx, val_idx).size
    assert not np.intersect1d(train_idx, test_idx).size
    assert not np.intersect1d(val_idx, test_idx).size

    # Verify every labeled pixel is assigned exactly once.
    combined = np.concatenate([
        train_idx, val_idx, test_idx
    ])

    assert len(np.unique(combined)) == len(targets)

    # Verify paper-aligned training allocation and test size.
    assert len(train_idx) + len(val_idx) == 1031
    assert len(test_idx) == 9218

    print("=== HyperSL Baseline V2 Split ===")
    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Testing:", len(test_idx))
    print("Total:", len(combined))

    print("\n=== Per-Class Distribution ===")
    print("Class | Train | Val | Test | Total")

    for class_id in range(16):
        train_count = np.sum(targets[train_idx] == class_id)
        val_count = np.sum(targets[val_idx] == class_id)
        test_count = np.sum(targets[test_idx] == class_id)
        total = train_count + val_count + test_count

        assert (
            train_count + val_count
            == PAPER_TRAIN_COUNTS[class_id]
        )

        print(
            f"{class_id + 1:5d} | "
            f"{train_count:5d} | "
            f"{val_count:3d} | "
            f"{test_count:4d} | "
            f"{total:5d}"
        )

    output = (
        ROOT / "data"
        / "indian_pines_split_v2_seed42.npz"
    )

    np.savez(
        output,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        coordinates=coordinates,
        seed=SEED,
        paper_train_counts=PAPER_TRAIN_COUNTS,
        validation_fraction=VALIDATION_FRACTION,
    )

    print("\nSplit verification passed!")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
