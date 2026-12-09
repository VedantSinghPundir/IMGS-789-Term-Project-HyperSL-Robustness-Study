
import numpy as np

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    extract_patches,
)


def test_patch_extraction():

    image, labels = load_indian_pines()
    normalized = normalize_image(image)

    _, _, coordinates = get_labeled_pixels(image, labels)

    # Test only five pixels to keep the test lightweight.
    selected_coordinates = coordinates[:5]

    patches = extract_patches(
        normalized,
        selected_coordinates,
        patch_size=15,
    )

    assert patches.shape == (5, 15, 15, 200)

    # Verify that the center of each patch is the original pixel.
    for i, (row, col) in enumerate(selected_coordinates):
        np.testing.assert_allclose(
            patches[i, 7, 7, :],
            normalized[row, col, :],
        )

    print("Patch shape:", patches.shape)
    print("Patch extraction test passed!")


if __name__ == "__main__":
    test_patch_extraction()
