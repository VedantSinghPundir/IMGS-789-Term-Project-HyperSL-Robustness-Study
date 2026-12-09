
from pathlib import Path

import numpy as np
from scipy.io import loadmat


# Project directory: HyperSL_Robustness/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_indian_pines():
    """
    Load the original Indian Pines hyperspectral image
    and its ground-truth classification map.

    Returns:
        image: NumPy array with shape (145, 145, 200)
        labels: NumPy array with shape (145, 145)
    """

    image_path = DATA_DIR / "Indian_pines_corrected.mat"
    labels_path = DATA_DIR / "Indian_pines_gt.mat"

    # Step 1: Read the MATLAB files.
    image_file = loadmat(image_path)
    labels_file = loadmat(labels_path)

    # Step 2: Extract the arrays from the MATLAB dictionaries.
    image = image_file["indian_pines_corrected"]
    labels = labels_file["indian_pines_gt"]

    # Step 3: Convert to appropriate NumPy data types.
    image = image.astype(np.float32)
    labels = labels.astype(np.int64)

    # Step 4: Verify dimensions and values.
    assert image.ndim == 3, "Expected a 3D hyperspectral cube."
    assert labels.shape == image.shape[:2], "Spatial dimensions differ."
    assert np.isfinite(image).all(), "Image contains invalid values."

    return image, labels


def get_labeled_pixels(image, labels):
    """
    Extract spectra and labels for annotated pixels.

    Background pixels have label 0 and are excluded.
    """

    # Find all coordinates with nonzero ground-truth labels.
    rows, cols = np.where(labels > 0)

    # Retrieve each pixel's spectral vector.
    spectra = image[rows, cols, :]

    # Convert labels from 1-16 to 0-15 for PyTorch.
    targets = labels[rows, cols] - 1

    coordinates = np.column_stack((rows, cols))

    return spectra, targets, coordinates


import torch
from torch.utils.data import Dataset


class IndianPinesDataset(Dataset):
    """
    PyTorch Dataset for Indian Pines classification.

    Each sample contains:
        patch: (patch_size, patch_size, 200)
        label: integer from 0 to 15
    """

    def __init__(
        self,
        image,
        targets,
        coordinates,
        indices,
        patch_size=5,
    ):
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be positive and odd")

        self.targets = targets
        self.coordinates = coordinates
        self.indices = np.asarray(indices, dtype=np.int64)
        self.patch_size = patch_size

        # Pad the image once rather than for every sample.
        self.padding = patch_size // 2

        self.padded_image = np.pad(
            image,
            (
                (self.padding, self.padding),
                (self.padding, self.padding),
                (0, 0),
            ),
            mode="reflect",
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        # Map the dataset index to the original labeled pixel.
        pixel_index = self.indices[index]

        row, col = self.coordinates[pixel_index]

        # Extract a patch centered on this pixel.
        patch = self.padded_image[
            row:row + self.patch_size,
            col:col + self.patch_size,
            :
        ]

        label = self.targets[pixel_index]

        # Convert to PyTorch tensors.
        patch = torch.from_numpy(
            np.ascontiguousarray(patch)
        ).float()

        label = torch.tensor(
            label,
            dtype=torch.long,
        )

        return patch, label


if __name__ == "__main__":

    image, labels = load_indian_pines()

    print("=== Original Indian Pines ===")
    print("Image shape:", image.shape)
    print("Labels shape:", labels.shape)
    print("Image dtype:", image.dtype)
    print("Minimum value:", image.min())
    print("Maximum value:", image.max())
    print("Unique labels:", np.unique(labels))

    spectra, targets, coordinates = get_labeled_pixels(
        image, labels
    )

    print("\n=== Labeled Pixels ===")
    print("Spectra shape:", spectra.shape)
    print("Targets shape:", targets.shape)
    print("Coordinates shape:", coordinates.shape)
    print("Number of classes:", len(np.unique(targets)))
    print("First spectrum shape:", spectra[0].shape)

    print("\n=== Class Distribution ===")
    class_counts = np.bincount(targets, minlength=16)

    for class_id, count in enumerate(class_counts):
        print(f"Class {class_id + 1:2d}: {count} pixels")


def create_fixed_split(
    targets,
    train_per_class=10,
    val_per_class=5,
    seed=42,
):
    """
    Create a reproducible, class-balanced split.

    targets:
        Class labels from 0 to 15.

    Returns:
        train_idx, val_idx, test_idx
        Indices into the labeled spectra array.
    """

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []
    test_indices = []

    for class_id in np.unique(targets):

        # Find all labeled samples belonging to this class.
        class_indices = np.where(targets == class_id)[0]

        # Randomly shuffle the indices.
        rng.shuffle(class_indices)

        required = train_per_class + val_per_class

        if len(class_indices) <= required:
            raise ValueError(
                f"Class {class_id + 1} has insufficient samples."
            )

        # Select non-overlapping samples.
        train = class_indices[:train_per_class]
        val = class_indices[
            train_per_class:required
        ]
        test = class_indices[required:]

        train_indices.extend(train)
        val_indices.extend(val)
        test_indices.extend(test)

    return (
        np.array(train_indices, dtype=np.int64),
        np.array(val_indices, dtype=np.int64),
        np.array(test_indices, dtype=np.int64),
    )


def normalize_image(image):
    """
    Apply per-band min-max normalization.

    Each spectral band is independently scaled
    to the range [0, 1].

    Input:
        image: (height, width, bands)

    Returns:
        normalized_image: same shape
    """

    height, width, bands = image.shape

    # Convert the spatial image into a table:
    # each row is one pixel, each column is one band.
    flattened = image.reshape(-1, bands)

    # Calculate the minimum and maximum of each band.
    band_min = flattened.min(axis=0)
    band_max = flattened.max(axis=0)

    # Avoid division by zero for constant bands.
    band_range = band_max - band_min
    band_range[band_range == 0] = 1.0

    # Normalize every spectral band independently.
    normalized = (flattened - band_min) / band_range

    # Restore the original spatial dimensions.
    normalized_image = normalized.reshape(
        height, width, bands
    )

    return normalized_image.astype(np.float32)


def extract_patches(image, coordinates, patch_size=15):
    """
    Extract spatial patches centered on selected pixels.

    Args:
        image: Normalized HSI cube (H, W, bands)
        coordinates: Pixel locations, shape (N, 2)
        patch_size: Width and height of each patch

    Returns:
        patches: Array (N, patch_size, patch_size, bands)
    """

    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd number")

    padding = patch_size // 2

    # Reflect the pixels near the image borders.
    padded_image = np.pad(
        image,
        (
            (padding, padding),
            (padding, padding),
            (0, 0),
        ),
        mode="reflect",
    )

    patches = []

    for row, col in coordinates:

        row = int(row)
        col = int(col)

        patch = padded_image[
            row:row + patch_size,
            col:col + patch_size,
            :
        ]

        patches.append(patch)

    return np.stack(patches).astype(np.float32)
