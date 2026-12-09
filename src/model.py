
from pathlib import Path

import torch

from vendor.hypersl.engine.classification import ClassificationModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "0_base_mask95_checkpoint.pt"
)


def load_hypersl(
    checkpoint_path=CHECKPOINT_PATH,
    num_classes=16,
    device="cpu",
):
    """
    Create the official HyperSL classification model
    and initialize its spectral encoder using
    pretrained weights.

    The classification head is randomly initialized
    and must be trained on Indian Pines.
    """

    # 1. Create the official classification architecture.
    model = ClassificationModel(
        class_num=num_classes,
        model_size="small",
    )

    # 2. Read the downloaded pretrained checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # 3. Extract the model parameter dictionary.
    state_dict = checkpoint["model"]

    # 4. Remove the DataParallel 'module.' prefix.
    clean_state_dict = {
        name.removeprefix("module."): weight
        for name, weight in state_dict.items()
    }

    # 5. Load all pretrained encoder parameters.
    # Strict loading verifies matching parameter names
    # and tensor shapes.
    model.spectral_encoder.load_state_dict(
        clean_state_dict,
        strict=True,
    )

    print("Pretrained HyperSL encoder loaded successfully.")

    # 6. Move the complete classifier to the device.
    model = model.to(device)

    return model


if __name__ == "__main__":

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = load_hypersl(device=device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Device:", device)
    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)
