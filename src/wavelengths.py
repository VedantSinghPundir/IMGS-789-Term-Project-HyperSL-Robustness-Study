
from pathlib import Path
import re

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CALIBRATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "Calibration_Information_for_220_Channel_Data_Band_Set.txt"
)


def load_indian_pines_wavelengths():
    """
    Read original AVIRIS channel center wavelengths
    and remove the 20 channels excluded from
    the corrected Indian Pines dataset.

    Returns:
        wavelengths: float32 array with shape (200,)
        Values are in nanometers.
    """

    channel_wavelengths = {}

    # Each table row contains:
    # AVIRIS band, data channel, center wavelength, ...
    pattern = re.compile(
        r"^\s*\d+\s+(\d+)\s+(\d+(?:\.\d+)?)\s+"
    )

    with open(CALIBRATION_PATH, "r") as file:
        for line in file:
            match = pattern.match(line)

            if match:
                channel = int(match.group(1))
                wavelength = float(match.group(2))

                channel_wavelengths[channel] = wavelength

    # Validate the original 220-channel table.
    expected_channels = set(range(1, 221))

    if set(channel_wavelengths) != expected_channels:
        raise ValueError(
            "Could not parse all 220 AVIRIS channels."
        )

    # Channel numbers are 1-based.
    removed_channels = (
        set(range(104, 109))
        | set(range(150, 164))
        | {220}
    )

    kept_channels = [
        channel
        for channel in range(1, 221)
        if channel not in removed_channels
    ]

    wavelengths = np.array(
        [channel_wavelengths[c] for c in kept_channels],
        dtype=np.float32,
    )

    assert len(wavelengths) == 200
    assert np.isfinite(wavelengths).all()

    return wavelengths


def make_wavelength_tensor(
    batch_size,
    device="cpu",
):
    """
    Return wavelengths as a PyTorch tensor.

    Shape: (batch_size, 200)
    """

    wavelengths = load_indian_pines_wavelengths()

    tensor = torch.from_numpy(wavelengths)
    tensor = tensor.unsqueeze(0)
    tensor = tensor.repeat(batch_size, 1)

    return tensor.to(device)


if __name__ == "__main__":

    wavelengths = load_indian_pines_wavelengths()

    print("Number of wavelengths:", len(wavelengths))
    print("First five:", wavelengths[:5])
    print("Last five:", wavelengths[-5:])
    print("Minimum wavelength:", wavelengths.min())
    print("Maximum wavelength:", wavelengths.max())

    tensor = make_wavelength_tensor(batch_size=2)

    print("Tensor shape:", tensor.shape)
    print("Tensor dtype:", tensor.dtype)
