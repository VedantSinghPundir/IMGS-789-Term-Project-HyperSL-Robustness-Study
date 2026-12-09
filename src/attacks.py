
import torch
from torch import nn


def fgsm_attack(model, patches, wavelengths, labels, eps, criterion=None):
    """
    Single-step Fast Gradient Sign Method attack
    (Goodfellow et al., 2015).

    patches: normalized reflectance in [0, 1].
    eps: L-infinity perturbation budget, in the same units as
        the normalized reflectance.

    Returns:
        adv_patches: perturbed patches, L-infinity bounded by
        `eps` and clipped to the valid [0, 1] reflectance range.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    # Attacks are generated under eval-mode statistics (e.g.
    # BatchNorm running stats) regardless of the caller's mode,
    # then the original mode is restored, so this is safe to
    # call mid-training (adversarial training) or during
    # evaluation.
    was_training = model.training
    model.eval()

    adv_patches = patches.clone().detach().requires_grad_(True)

    logits = model(adv_patches, wavelengths)
    loss = criterion(logits, labels)

    grad = torch.autograd.grad(loss, adv_patches)[0]

    adv_patches = adv_patches.detach() + eps * grad.sign()
    adv_patches = torch.clamp(adv_patches, 0.0, 1.0)

    if was_training:
        model.train()

    return adv_patches.detach()


def pgd_attack(
    model,
    patches,
    wavelengths,
    labels,
    eps,
    alpha=None,
    num_iterations=10,
    criterion=None,
    random_start=True,
):
    """
    Projected Gradient Descent attack (Madry et al., 2018).

    patches: normalized reflectance in [0, 1].
    eps: L-infinity perturbation budget around each input.
    alpha: per-step size. Defaults to 2.5 * eps / num_iterations,
        the standard rule of thumb (Kurakin et al.) that lets the
        attack reach the edge of the eps-ball within the given
        iteration budget regardless of how many steps are used.
    num_iterations: number of PGD steps.
    random_start: if True, start from a uniformly random point
        inside the eps-ball rather than the clean input itself
        (standard PGD practice; avoids gradient masking at the
        exact clean point).

    Returns:
        adv_patches: perturbed patches, L-infinity bounded by
        `eps` and clipped to the valid [0, 1] reflectance range.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    if alpha is None:
        alpha = 2.5 * eps / num_iterations

    was_training = model.training
    model.eval()

    original_patches = patches.clone().detach()

    if random_start:
        perturbation = torch.empty_like(original_patches).uniform_(-eps, eps)
        adv_patches = original_patches + perturbation
        adv_patches = torch.clamp(adv_patches, 0.0, 1.0)
    else:
        adv_patches = original_patches.clone()

    for _ in range(num_iterations):

        adv_patches = adv_patches.detach().requires_grad_(True)

        logits = model(adv_patches, wavelengths)
        loss = criterion(logits, labels)

        grad = torch.autograd.grad(loss, adv_patches)[0]

        adv_patches = adv_patches.detach() + alpha * grad.sign()

        # Project back into the eps-ball around the original
        # input, then re-clip to the valid reflectance range.
        perturbation = torch.clamp(adv_patches - original_patches, -eps, eps)
        adv_patches = torch.clamp(original_patches + perturbation, 0.0, 1.0)

    if was_training:
        model.train()

    return adv_patches.detach()


if __name__ == "__main__":

    # Lightweight smoke test with a tiny linear stand-in model,
    # so this can be sanity-checked without loading the full
    # pretrained HyperSL checkpoint.

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(5 * 5 * 200, 16)

        def forward(self, patches, wavelengths):
            return self.linear(patches.flatten(1))

    torch.manual_seed(0)

    model = DummyModel()
    patches = torch.rand(4, 5, 5, 200)
    wavelengths = torch.rand(4, 200)
    labels = torch.randint(0, 16, (4,))

    for eps in (0.001, 0.005, 0.01):

        adv_fgsm = fgsm_attack(model, patches, wavelengths, labels, eps=eps)

        assert adv_fgsm.shape == patches.shape
        assert (adv_fgsm - patches).abs().max() <= eps + 1e-6
        assert adv_fgsm.min() >= 0.0 and adv_fgsm.max() <= 1.0

        for num_iterations in (10, 20, 30):

            adv_pgd = pgd_attack(
                model,
                patches,
                wavelengths,
                labels,
                eps=eps,
                num_iterations=num_iterations,
            )

            assert adv_pgd.shape == patches.shape
            assert (adv_pgd - patches).abs().max() <= eps + 1e-6
            assert adv_pgd.min() >= 0.0 and adv_pgd.max() <= 1.0

    print("Attack sanity checks passed!")
