
import numpy as np

from src.dataset import load_indian_pines, normalize_image


def test_normalization():

    image, _ = load_indian_pines()
    normalized = normalize_image(image)

    assert normalized.shape == image.shape
    assert np.isfinite(normalized).all()

    assert np.isclose(normalized.min(), 0.0)
    assert np.isclose(normalized.max(), 1.0)

    print("Original range:", image.min(), image.max())
    print("Normalized range:", normalized.min(), normalized.max())
    print("Normalization test passed!")


if __name__ == "__main__":
    test_normalization()
