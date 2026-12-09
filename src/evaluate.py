
import numpy as np
import torch
import torch.nn.functional as F

from src.metrics import spectral_distortion


def run_inference(model, loader, wavelengths, device, perturb_fn=None):
    """
    Run `model` over every batch in `loader`, optionally
    perturbing each batch first, and collect predictions.

    perturb_fn: optional callable with signature
        perturb_fn(model, patches, batch_wavelengths, labels) -> patches
        matched by src.noise.gaussian_noise_perturb and
        src.attacks.fgsm_attack / pgd_attack (bind eps/sigma/etc.
        with functools.partial before passing it in here). When
        None, the model is evaluated on the clean inputs.

    Returns a dict with:
        y_true: true labels, shape (N,)
        y_pred: predicted labels, shape (N,)
        confidence: softmax probability of the predicted class,
            shape (N,) -- used for calibration metrics.
        distortion: (only when perturb_fn is given) a dict with
            the mean "l2" / "linf" / "sam_radians" distortion
            between the clean and perturbed inputs, averaged
            over all batches.
    """
    model.eval()

    all_true = []
    all_pred = []
    all_confidence = []

    distortions = {"l2": [], "linf": [], "sam_radians": []}

    for patches, labels in loader:

        patches = patches.to(device)
        labels = labels.to(device)

        batch_wavelengths = wavelengths.expand(patches.size(0), -1)

        if perturb_fn is not None:
            eval_patches = perturb_fn(model, patches, batch_wavelengths, labels)

            batch_distortion = spectral_distortion(
                patches.detach().cpu(), eval_patches.detach().cpu()
            )

            for key in distortions:
                distortions[key].append(batch_distortion[key])
        else:
            eval_patches = patches

        with torch.no_grad():
            logits = model(eval_patches, batch_wavelengths)
            probabilities = F.softmax(logits, dim=1)
            confidence, predictions = probabilities.max(dim=1)

        all_true.extend(labels.cpu().numpy())
        all_pred.extend(predictions.cpu().numpy())
        all_confidence.extend(confidence.cpu().numpy())

    result = {
        "y_true": np.asarray(all_true),
        "y_pred": np.asarray(all_pred),
        "confidence": np.asarray(all_confidence),
    }

    if perturb_fn is not None:
        result["distortion"] = {
            key: float(np.mean(values)) if values else float("nan")
            for key, values in distortions.items()
        }

    return result
