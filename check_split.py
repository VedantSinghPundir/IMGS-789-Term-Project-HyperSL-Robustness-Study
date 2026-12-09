
from src.dataset import (
    load_indian_pines,
    get_labeled_pixels,
    create_fixed_split,
)

import numpy as np

image, labels = load_indian_pines()

spectra, targets, coordinates = get_labeled_pixels(
    image, labels
)

train_idx, val_idx, test_idx = create_fixed_split(targets)

print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Testing samples:", len(test_idx))

# Verify no sample belongs to more than one split.
assert len(set(train_idx) & set(val_idx)) == 0
assert len(set(train_idx) & set(test_idx)) == 0
assert len(set(val_idx) & set(test_idx)) == 0

# Verify every labeled sample is assigned.
all_indices = np.concatenate(
    [train_idx, val_idx, test_idx]
)

assert len(np.unique(all_indices)) == len(targets)

print("Split verification passed!")

# Save for reproducibility.
np.savez(
    "data/indian_pines_split_seed42.npz",
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx,
    coordinates=coordinates,
)

print("Split saved successfully!")
