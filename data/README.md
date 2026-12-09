# Data and split artifacts

Raw third-party datasets are retained in the completed local research archive but are excluded from public Git pending redistribution verification.

## Required Indian Pines files

The final experiments expect these exact paths:

```text
data/Indian_pines_corrected.mat
data/Indian_pines_gt.mat
data/Calibration_Information_for_220_Channel_Data_Band_Set.txt
data/indian_pines_split_v2_seed42.npz
```

The original Hyperspectral Remote Sensing Scenes server currently rejects these downloads. Acquire the same corrected cube and ground truth from this verified mirror of the EHU Indian Pines files:

- corrected cube: <https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat?download=true>
- ground truth: <https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat?download=true>
- mirror record and original-source attribution: <https://huggingface.co/datasets/danaroth/indian_pines>

Verified SHA-256 hashes:

```text
Indian_pines_corrected.mat  ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939
Indian_pines_gt.mat         65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c
```

The 220-channel AVIRIS calibration information is documented by Purdue MultiSpec and the Purdue University Research Repository dataset record:

- <https://engineering.purdue.edu/~biehl/MultiSpec/aviris_documentation.html>
- <https://purr.purdue.edu/publications/1947/1>
- <https://doi.org/10.4231/R7RX991C>

`indian_pines_split_v2_seed42.npz` is the approved compact split artifact. It records seed 42, 822 internal training indices, 209 internal validation indices, and 9,218 test indices. The final baseline merges the first two pools into 1,031 training samples.

## Non-final local data

- `indian_pines_split_seed42.npz`: preliminary fixed 160/80/10,009 split.
- `indian_pines_split_spatial_seed42.npz`: exploratory spatial split, not used for final metrics.
- Botswana and Salinas files: unused by the final Indian Pines study.
- `salinas_wavelengths_AV98.txt`: unused by the final study.

This repository does not grant rights to redistribute third-party datasets or calibration files. Cite and follow the terms of the original providers.
