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

Acquire the corrected cube and ground truth from the Indian Pines section of the Hyperspectral Remote Sensing Scenes collection:

- <https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes>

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
