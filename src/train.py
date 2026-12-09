
import random

import numpy as np
import torch
from torch import nn

from src.attacks import pgd_attack
from src.noise import add_gaussian_noise


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def adversarial_train_one_epoch(
    model,
    loader,
    wavelengths,
    optimizer,
    device,
    eps,
    alpha=None,
    num_iterations=10,
    criterion=None,
):
    """
    One epoch of standard PGD adversarial training
    (Madry et al., 2018): every training batch is replaced with
    its PGD adversarial counterpart, generated under the
    model's *current* weights, before the forward/backward pass
    that updates those weights. The model never sees a clean
    example during this training loop -- this is the
    "adversarial fine-tuning" defense called for in the project
    scope.

    eps / alpha / num_iterations: PGD attack parameters used to
        generate each batch's training adversarial examples.
        alpha defaults to 2.5 * eps / num_iterations inside
        pgd_attack when left as None.

    Returns:
        (mean_training_loss, mean_training_accuracy), both
        computed on the adversarial examples the model was
        actually trained on.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for patches, labels in loader:

        patches = patches.to(device)
        labels = labels.to(device)

        batch_wavelengths = wavelengths.expand(patches.size(0), -1)

        # pgd_attack internally switches the model to eval()
        # mode for its forward/backward passes (so BatchNorm
        # uses running statistics rather than this adversarial
        # batch's own statistics) and restores train() mode
        # before returning, since the model entered this call
        # already in train() mode.
        adv_patches = pgd_attack(
            model,
            patches,
            batch_wavelengths,
            labels,
            eps=eps,
            alpha=alpha,
            num_iterations=num_iterations,
            criterion=criterion,
        )

        model.train()

        optimizer.zero_grad()

        logits = model(adv_patches, batch_wavelengths)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def gaussian_noise_train_one_epoch(
    model,
    loader,
    wavelengths,
    optimizer,
    device,
    sigma,
    criterion=None,
    generator=None,
):
    """
    One epoch of Gaussian-noise-augmented training: every
    training batch has i.i.d. N(0, sigma^2) noise added before
    the forward/backward pass, in place of the PGD adversarial
    example used by adversarial_train_one_epoch. This is the
    much cheaper "noise robustness" counterpart to PGD-AT --
    one noise draw and one forward/backward pass per batch, no
    inner attack loop -- useful as a control to show whether
    training against random corruption transfers to robustness
    against an optimized adversary (it generally should not, to
    anywhere near the same degree PGD-AT does), or only helps
    against noise itself.

    sigma: the noise standard deviation applied during training.
        Unlike pgd_attack's eps, this is a single fixed value
        for the whole run rather than a schedule -- pick it to
        roughly match the severity range you care about at eval
        time (e.g. the pre-cliff sigma from your noise sweep).
    generator: optional CPU torch.Generator for reproducible
        noise (src.noise.make_generator). Left as None lets each
        epoch draw fresh random noise, which is usually what you
        want during training (unlike at eval time, where a fixed
        generator makes runs comparable).

    Returns:
        (mean_training_loss, mean_training_accuracy), both
        computed on the noisy examples the model was actually
        trained on.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for patches, labels in loader:

        patches = patches.to(device)
        labels = labels.to(device)

        batch_wavelengths = wavelengths.expand(patches.size(0), -1)

        noisy_patches = add_gaussian_noise(patches, sigma, generator=generator)

        optimizer.zero_grad()

        logits = model(noisy_patches, batch_wavelengths)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total
