
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
)


def overall_accuracy(y_true, y_pred):
    """Overall Accuracy (OA): fraction of correctly classified samples."""
    return accuracy_score(y_true, y_pred)


def average_accuracy(y_true, y_pred):
    """
    Average Accuracy (AA): mean of the per-class recall, i.e.
    each class contributes equally regardless of how many test
    pixels it has. Equivalent to sklearn's balanced_accuracy_score.
    """
    return balanced_accuracy_score(y_true, y_pred)


def kappa_score(y_true, y_pred):
    """Cohen's Kappa: chance-corrected agreement."""
    return cohen_kappa_score(y_true, y_pred)


def per_class_accuracy(y_true, y_pred, num_classes=16):
    """
    Per-class recall and support.

    Returns:
        accuracy: float array, shape (num_classes,)
        class_counts: int array, shape (num_classes,) -- number
            of test samples with each true class label.
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    class_counts = cm.sum(axis=1)

    accuracy = np.divide(
        np.diag(cm),
        class_counts,
        out=np.zeros(num_classes, dtype=float),
        where=class_counts > 0,
    )

    return accuracy, class_counts


def robust_accuracy(y_true, y_pred_perturbed):
    """
    Classification accuracy on perturbed (noisy or adversarial)
    inputs, evaluated against the true labels. Numerically the
    same computation as overall_accuracy; kept as a separate
    name so robustness-evaluation call sites read clearly.
    """
    return accuracy_score(y_true, y_pred_perturbed)


def attack_success_rate(y_true, y_pred_clean, y_pred_adv):
    """
    Fraction of originally correctly classified samples that a
    perturbation flips to an incorrect prediction.

    Samples the clean model already misclassified are excluded
    from the denominator, since there is nothing for the attack
    to "break" there -- this is the standard attack-success-rate
    definition used in the adversarial robustness literature.
    """
    y_true = np.asarray(y_true)
    y_pred_clean = np.asarray(y_pred_clean)
    y_pred_adv = np.asarray(y_pred_adv)

    correctly_classified = y_pred_clean == y_true

    num_correct = correctly_classified.sum()

    if num_correct == 0:
        return 0.0

    flipped = correctly_classified & (y_pred_adv != y_true)

    return float(flipped.sum()) / float(num_correct)


def expected_calibration_error(confidences, y_true, y_pred, num_bins=15):
    """
    Expected Calibration Error (ECE), the standard scalar
    summary of confidence calibration (Guo et al., 2017): bins
    predictions by confidence and measures the average gap
    between confidence and empirical accuracy within each bin,
    weighted by bin size.

    confidences: predicted probability of the predicted class
        for each sample, shape (N,) -- e.g.
        softmax(logits, dim=1).max(dim=1).values.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    correct = (y_pred == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    n = len(confidences)
    ece = 0.0

    for i in range(num_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]

        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)

        bin_count = in_bin.sum()

        if bin_count == 0:
            continue

        bin_accuracy = correct[in_bin].mean()
        bin_confidence = confidences[in_bin].mean()

        ece += (bin_count / n) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def spectral_distortion(original_patches, perturbed_patches):
    """
    Measure how much a perturbation changed the input, per
    sample, three ways:

        l2: mean L2 norm of the (flattened) patch difference.
        linf: mean L-infinity norm of the patch difference --
            directly comparable to an attack's eps budget.
        sam_radians: mean Spectral Angle Mapper, in radians,
            between the original and perturbed *center-pixel*
            spectra. SAM is the standard hyperspectral
            distortion metric: it measures a change in spectral
            *shape* independent of overall magnitude, which L2
            and L-infinity don't capture.

    original_patches, perturbed_patches: (N, H, W, C) tensors or
        arrays with matching shape. "Center pixel" uses the
        middle spatial index of each patch.
    """
    original = torch.as_tensor(original_patches, dtype=torch.float32)
    perturbed = torch.as_tensor(perturbed_patches, dtype=torch.float32)

    diff = (perturbed - original).reshape(original.shape[0], -1)

    l2 = diff.norm(p=2, dim=1).mean().item()
    linf = diff.abs().amax(dim=1).mean().item()

    center_row = original.shape[1] // 2
    center_col = original.shape[2] // 2

    orig_center = original[:, center_row, center_col, :]
    pert_center = perturbed[:, center_row, center_col, :]

    cosine = torch.nn.functional.cosine_similarity(
        orig_center, pert_center, dim=1
    ).clamp(-1.0, 1.0)

    sam_radians = torch.acos(cosine).mean().item()

    return {
        "l2": float(l2),
        "linf": float(linf),
        "sam_radians": float(sam_radians),
    }


if __name__ == "__main__":

    rng = np.random.default_rng(0)

    y_true = rng.integers(0, 16, size=200)
    y_pred_clean = y_true.copy()

    # Introduce some clean-model errors.
    error_idx = rng.choice(200, size=30, replace=False)
    y_pred_clean[error_idx] = (y_pred_clean[error_idx] + 1) % 16

    # Adversarial predictions: flip half of what was correct.
    y_pred_adv = y_pred_clean.copy()
    correct_idx = np.flatnonzero(y_pred_clean == y_true)
    flip_idx = rng.choice(
        correct_idx, size=len(correct_idx) // 2, replace=False
    )
    y_pred_adv[flip_idx] = (y_pred_adv[flip_idx] + 1) % 16

    print("OA (clean):", overall_accuracy(y_true, y_pred_clean))
    print("OA (adv):", overall_accuracy(y_true, y_pred_adv))
    print("ASR:", attack_success_rate(y_true, y_pred_clean, y_pred_adv))

    per_class_acc, counts = per_class_accuracy(y_true, y_pred_clean)
    assert per_class_acc.shape == (16,)
    assert counts.sum() == 200

    confidences = rng.uniform(0.5, 1.0, size=200)
    ece = expected_calibration_error(confidences, y_true, y_pred_clean)
    assert 0.0 <= ece <= 1.0
    print("ECE:", ece)

    original_patches = torch.rand(10, 5, 5, 200)
    perturbed_patches = torch.clamp(
        original_patches + 0.01 * torch.randn(10, 5, 5, 200), 0.0, 1.0
    )
    distortion = spectral_distortion(original_patches, perturbed_patches)
    assert set(distortion) == {"l2", "linf", "sam_radians"}
    print("Spectral distortion:", distortion)

    print("Metrics sanity checks passed!")
