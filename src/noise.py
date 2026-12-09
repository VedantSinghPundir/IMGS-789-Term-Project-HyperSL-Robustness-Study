
import torch


def add_gaussian_noise(patches, sigma, generator=None):
    """
    Apply additive zero-mean Gaussian noise to patch tensors.

    patches: torch.Tensor of any shape, values expected in
        [0, 1] (per-band min-max normalized reflectance, as
        produced by src.dataset.normalize_image).
    sigma: standard deviation of the noise, in the same units
        as the normalized reflectance (e.g. sigma=0.01 is noise
        with a standard deviation of 1% of each band's full
        dynamic range).
    generator: optional torch.Generator (CPU) for reproducible
        noise sampling. See make_generator().

    Returns:
        noisy_patches: same shape as `patches`, clipped back
        into the valid [0, 1] reflectance range.
    """
    noise = torch.randn(
        patches.shape,
        generator=generator,
        dtype=patches.dtype,
    )
    noise = noise.to(patches.device) * sigma

    noisy_patches = patches + noise

    return torch.clamp(noisy_patches, 0.0, 1.0)


def gaussian_noise_perturb(model, patches, wavelengths, labels, sigma, generator=None):
    """
    Thin wrapper around add_gaussian_noise matching the
    perturb_fn(model, patches, wavelengths, labels) signature
    expected by src.evaluate.run_inference, so Gaussian noise
    can be swapped in for an adversarial attack with no other
    code changes. `model`, `wavelengths` and `labels` are
    unused here; noise does not depend on model gradients.
    """
    return add_gaussian_noise(patches, sigma, generator=generator)


def make_generator(seed):
    """
    Create a reproducible CPU torch.Generator for noise
    sampling. Kept on CPU regardless of where `patches` lives,
    since torch.randn(..., generator=generator) only requires
    the generator's device to match the *generated* tensor
    (handled inside add_gaussian_noise), not the final output
    device.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


if __name__ == "__main__":

    torch.manual_seed(0)
    patches = torch.rand(4, 5, 5, 200)

    for sigma in (0.001, 0.005, 0.01, 0.05, 0.1):
        generator = make_generator(seed=42)
        noisy = add_gaussian_noise(patches, sigma, generator=generator)

        assert noisy.shape == patches.shape
        assert torch.isfinite(noisy).all()
        assert noisy.min() >= 0.0
        assert noisy.max() <= 1.0

        mean_abs_change = (noisy - patches).abs().mean().item()
        print(f"sigma={sigma:<6} mean abs change: {mean_abs_change:.6f}")

    print("Noise sanity checks passed!")
