
import torch

from src.dataset import (
    load_indian_pines,
    normalize_image,
    get_labeled_pixels,
    extract_patches,
)

from src.model import load_hypersl
from src.wavelengths import make_wavelength_tensor


def test_forward():

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # Load Indian Pines.
    image, labels = load_indian_pines()
    normalized = normalize_image(image)

    # Select one labeled pixel.
    _, _, coordinates = get_labeled_pixels(image, labels)

    # Extract one 5x5 patch.
    patches = extract_patches(
        normalized,
        coordinates[:1],
        patch_size=5,
    )

    x = torch.from_numpy(patches).to(device)

    wavelengths = make_wavelength_tensor(
        batch_size=1,
        device=device,
    )

    # Load pretrained HyperSL classifier.
    model = load_hypersl(device=device)
    model.eval()

    # Perform inference without computing gradients.
    with torch.no_grad():
        logits = model(x, wavelengths)

    print("Input shape:", tuple(x.shape))
    print("Wavelength shape:", tuple(wavelengths.shape))
    print("Output shape:", tuple(logits.shape))

    assert logits.shape == (1, 16)
    assert torch.isfinite(logits).all()

    print("Forward pass successful!")


if __name__ == "__main__":
    test_forward()
