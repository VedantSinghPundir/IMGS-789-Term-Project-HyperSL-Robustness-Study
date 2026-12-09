# Robustness Evaluation of HyperSL on Indian Pines

IMGS-789 final research project

This repository studies the downstream classification performance and robustness of the pretrained **HyperSL spectral foundation model** on the Indian Pines hyperspectral benchmark. The work evaluates a clean classification baseline, additive Gaussian noise, untargeted FGSM and PGD attacks, and PGD adversarial fine-tuning.

The experiments are complete. The repository preserves the code and compact result artifacts used for the final report; it does **not** claim exact reproduction of the original HyperSL paper's complete experimental protocol. A claim-by-claim audit of the implementation and saved artifacts is available in [REPORT_EVIDENCE.md](REPORT_EVIDENCE.md).

## Research motivation and objectives

Hyperspectral classifiers can be accurate on clean benchmark imagery while remaining sensitive to random spectral corruption or deliberately optimized perturbations. This project asks how a pretrained spectral foundation model behaves under those conditions after downstream fine-tuning on a limited-label classification task.

The final objectives were to:

1. establish a clean HyperSL classification baseline on Indian Pines;
2. measure robustness to additive Gaussian noise at multiple standard deviations;
3. measure vulnerability to true-label, untargeted FGSM and PGD attacks;
4. adversarially fine-tune the classifier using PGD examples; and
5. compare clean performance and robustness before and after adversarial training.

## Research Scope and Original Contribution

This project builds on, but does not claim authorship of, the original HyperSL model. The distinction is:

- **Reused from the original HyperSL authors:** the HyperSL spectral foundation-model architecture, the upstream classification implementation copied under `vendor/hypersl/`, and the pretrained `0_base_mask95_checkpoint.pt` weights published through the authors' Hugging Face collection.
- **Implemented for this research project:** the `src/model.py` integration wrapper that constructs the upstream small `ClassificationModel` and loads its pretrained spectral encoder; the Indian Pines data, wavelength, split, training, corruption, attack, evaluation, and metric utilities under `src/`; and the experiment orchestration under `experiments/`.
- **Experiments conducted in this project:** downstream fine-tuning on Indian Pines, clean evaluation, Gaussian-noise evaluation, FGSM and PGD evaluation, PGD-based adversarial fine-tuning initialized from the clean fine-tuned checkpoint, and the saved before/after comparison.
- **Main findings from the approved saved run:** the clean fine-tuned model reached 0.962139 OA; its accuracy fell substantially under stronger Gaussian noise and adversarial perturbations; PGD-based adversarial fine-tuning improved clean OA to 0.965502 and improved FGSM and PGD robustness at every saved epsilon. The saved comparison also evaluates Gaussian noise for both models; those results are reported below and show improvement at sigma 0.001–0.05 but not at 0.1.

Chronologically, the research proceeded as follows:

1. obtained the original HyperSL implementation from the authors' GitHub repository;
2. downloaded the authors' pretrained weights from Hugging Face;
3. integrated HyperSL into the project framework through `src/model.py`;
4. fine-tuned the resulting classifier for Indian Pines classification;
5. evaluated the fine-tuned checkpoint under Gaussian noise, FGSM, and PGD;
6. performed PGD-based adversarial fine-tuning starting from that checkpoint; and
7. evaluated and compared clean, Gaussian-noise, FGSM, and PGD performance before and after adversarial fine-tuning.

```mermaid
flowchart LR
    A[Upstream HyperSL source<br/>GitHub] --> C[Project model wrapper]
    B[Pretrained HyperSL weights<br/>Hugging Face] --> C
    C --> D[Indian Pines<br/>fine-tuning]
    D --> E[Clean fine-tuned<br/>checkpoint]
    E --> F[Gaussian, FGSM,<br/>and PGD evaluation]
    E --> G[PGD adversarial<br/>fine-tuning]
    G --> H[Adversarially fine-tuned<br/>checkpoint]
    H --> I[Clean, Gaussian, FGSM,<br/>and PGD evaluation]
    F --> J[Before/after<br/>robustness comparison]
    I --> J
```

The project evaluates transfer and robustness of HyperSL; it does not introduce a new foundation-model architecture or claim exact reproduction of the original paper.

## Model summary

The project uses the official HyperSL classification architecture through the vendored `ClassificationModel` wrapper. `src/model.py` constructs the **small** model variant and strictly loads the pretrained spectral encoder from:

```text
checkpoints/0_base_mask95_checkpoint.pt
```

For downstream classification, HyperSL's spectral encoder processes every spatial position in a patch using its wavelength-aware spectral representation. The reconstruction decoder is not used. Encoder features are reshaped spatially and passed through a convolutional block, global average pooling, and the classification MLP. The pretrained encoder and downstream head are fine-tuned end-to-end, except for the two explicitly non-trainable positional-encoding parameters in the upstream model implementation.

See [REPORT_EVIDENCE.md §1](REPORT_EVIDENCE.md#1-project-and-model) for the verified architecture, input dimensions, trainable parameters, and checkpoint hash.

## Dataset and preprocessing

The final experiments use the corrected Indian Pines cube:

- cube shape: `145 × 145 × 200`;
- ground-truth classes: 16, excluding background label 0;
- labeled pixels: 10,249;
- patch size: `5 × 5` spatial pixels with 200 spectral bands;
- boundary handling: reflect padding;
- scaling: independent min-max normalization of each band to `[0,1]` over the complete image cube;
- split seed: 42;
- final allocation: 1,031 training pixels and 9,218 held-out test pixels.

The model input is therefore a tensor of normalized spectral intensities with shape `(batch, 5, 5, 200)`. Noise and adversarial perturbation magnitudes are expressed in these normalized spectral-intensity units, not in physical radiance or reflectance units.

The 200 wavelength centers are reconstructed from the original 220-channel AVIRIS calibration table by omitting channels 104–108, 150–163, and 220. Wavelengths are provided to HyperSL as a `(batch, 200)` tensor in nanometers.

The approved experiment uses a seeded random-pixel split. A separate spatial-split implementation is retained for research history but was not used for the final reported metrics.

## Repository layout

```text
.
├── README.md                  Project overview and reproduction guide
├── REPORT_EVIDENCE.md         Detailed code/result provenance audit
├── requirements.txt           Direct Python dependencies (unversioned)
├── src/                       Project data, attack, training, and metric utilities
├── experiments/               Final and historical experiment entry points
├── tests/                     Data/model sanity checks
├── vendor/                    Upstream HyperSL placement and attribution notes
├── data/                      Data acquisition notes and split metadata
├── checkpoints/               External/checkpoint placement notes
├── results/                   Compact saved metrics and training histories
├── logs/                      Original local logs; excluded from public Git
├── configs/                   Reserved; currently unused
├── check_split.py             Preliminary fixed-split utility
└── make_spatial_split.py      Exploratory spatial-split utility
```

## Experiment status

### Final approved workflow

| Order | Script | Purpose | Primary saved artifact |
|---:|---|---|---|
| 1 | `experiments/02_baseline_paper_protocol.py` | Train the approved clean baseline | `results/baseline_paper_5/final_checkpoint.pt` |
| 2 | `experiments/02_gaussian_noise.py` | Evaluate Gaussian-noise robustness | `results/baseline_paper_5/gaussian_noise/gaussian_noise_results.json` |
| 3 | `experiments/03_adversarial_attacks.py` | Evaluate FGSM and PGD | `results/baseline_paper_5/adversarial_attacks/adversarial_results.json` |
| 4 | `experiments/04_adversarial_finetune.py` | PGD adversarial fine-tuning | `results/adversarial_finetune/adv_finetuned_eps0.005_iters10.pt` |
| 5 | `experiments/05_compare.py` | Compare baseline and defended models | `results/comparison/comparison_results.json` |

### Historical and non-final material

| Category | Files/artifacts | Status |
|---|---|---|
| Preliminary | `01_baseline.py`, `01_evaluate_baseline.py`, `check_split.py`, `checkpoints/indian_pines_baseline_best.pt`, `results/baseline/` | Earlier 160/80/10,009 protocol; not the approved baseline |
| Alternative | class-weighted baseline artifacts, `make_spatial_split.py`, spatial split NPZ | Useful methodological alternatives; not used for final metrics |
| Exploratory | `04b_noise_augmented_finetune.py` | No approved final result artifact; excluded from public Git by default |
| Unsupported | `02b_band_dependent_noise.py` | Imports missing `src.band_noise`; retained locally but not a runnable final experiment |
| Obsolete/duplicate | files containing `_old`, `_old_p`, or `_old_version`, plus `src/train_old.py` | Superseded development copies; excluded from public Git |

## Environment setup

The exact historical package versions were not recorded. Original logs indicate a Python 3.11 environment, but compiled caches from other Python versions also exist; therefore no exact version pins are claimed. `requirements.txt` lists direct imports only.

Create an isolated environment and install the declared dependencies:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
```

PyTorch must be installed with a build appropriate for the intended CPU/CUDA environment. Attack generation and adversarial fine-tuning require gradients through the full model and use substantially more memory than forward-only inference. The saved experiments used attack/evaluation batch size 16 where gradients were required.

## External data and artifact setup

Raw datasets, model weights, and the copied upstream HyperSL implementation are excluded from public Git by default because of file size and unresolved redistribution permissions. The files remain part of the completed local research archive.

### Indian Pines files

The original **Hyperspectral Remote Sensing Scenes** server currently rejects these downloads. Download the same EHU Indian Pines files from the verified mirror:

- corrected cube: <https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat?download=true>
- ground truth: <https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat?download=true>
- mirror record and original-source attribution: <https://huggingface.co/datasets/danaroth/indian_pines>

Expected SHA-256 hashes:

```text
Indian_pines_corrected.mat  ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939
Indian_pines_gt.mat         65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c
```

Place the files at exactly:

```text
data/Indian_pines_corrected.mat
data/Indian_pines_gt.mat
```

The project also requires the 220-channel AVIRIS calibration table:

```text
data/Calibration_Information_for_220_Channel_Data_Band_Set.txt
```

The calibration information is documented by Purdue MultiSpec and the Purdue University Research Repository record for the Indian Pines AVIRIS scene:

- <https://engineering.purdue.edu/~biehl/MultiSpec/aviris_documentation.html>
- <https://purr.purdue.edu/publications/1947/1>
- dataset DOI: <https://doi.org/10.4231/R7RX991C>

The repository does not grant or reinterpret dataset redistribution rights. Users are responsible for complying with the terms and attribution requirements of the original data providers. Additional details are in [data/README.md](data/README.md).

### Pretrained HyperSL checkpoint

The official HyperSL project publishes pretrained weights through links in its upstream repository, including a Hugging Face collection:

- upstream repository: <https://github.com/kkweil/HyperSL>
- published weight collection: <https://huggingface.co/WeilKon/HyperSL/tree/main>

Acquire the exact file named `0_base_mask95_checkpoint.pt` and place it at:

```text
checkpoints/0_base_mask95_checkpoint.pt
```

Verify the file against the checkpoint used in this project:

```text
SHA-256  34688D3B4FEA7233EF3ADB2DD7C72967BDE56FCB836F18B45781AA8C5A436713
```

### Project-trained checkpoints

The completed local archive contains these final weights, which are excluded from ordinary Git because each is larger than 100 MiB:

| Checkpoint | SHA-256 |
|---|---|
| `results/baseline_paper_5/final_checkpoint.pt` | `70F851ED7BE0ADADAD6139A17A0CE94E655350F127F49B084DF4B89292C00FDE` |
| `results/adversarial_finetune/adv_finetuned_eps0.005_iters10.pt` | `C67D02B28C04789DFC345B05D7232A3E8F21002310CC105D4F832B2D1AE5F465` |

They can be regenerated by workflow steps 1 and 4. If exact weight reuse is desired, the repository owner must publish them separately through an approved release, Git LFS, course storage, or another artifact service. No external URL for these project-trained weights is currently claimed.

### HyperSL source placement

The project expects the upstream architecture files beneath `vendor/hypersl/`. Because the upstream repository does not currently expose an explicit redistribution license in its top-level files, copied source is excluded from public Git until permission is clarified. See [vendor/README.md](vendor/README.md) for the expected layout.

## Verified execution commands

These commands were checked statically against the current scripts and their argument definitions. They were **not rerun** during repository preparation. Run them from the repository root after completing the external-file setup and setting `PYTHONPATH` as shown above.

The full workflow is computationally expensive; existing JSON/CSV artifacts can be inspected without rerunning it.

### 1. Approved clean baseline

```bash
python experiments/02_baseline_paper_protocol.py --patch-size 5 --batch-size 16 --epochs 150 --learning-rate 0.0001 --weight-decay 0.05
```

Do not add `--class-weighted` when reproducing the approved baseline.

### 2. Gaussian-noise robustness

```bash
python experiments/02_gaussian_noise.py --checkpoint results/baseline_paper_5/final_checkpoint.pt --sigmas 0.001 0.005 0.01 0.05 0.1
```

### 3. FGSM and PGD evaluation

```bash
python experiments/03_adversarial_attacks.py --checkpoint results/baseline_paper_5/final_checkpoint.pt --batch-size 16
```

The epsilon and PGD-iteration sweeps are constants in the script: epsilon `{0.001, 0.005, 0.01}` and PGD steps `{10, 20, 30}`.

### 4. PGD adversarial fine-tuning

```bash
python experiments/04_adversarial_finetune.py --init-checkpoint results/baseline_paper_5/final_checkpoint.pt --epochs 30 --batch-size 16 --eval-batch-size 16 --eps 0.005 --num-iterations 10 --learning-rate 0.00001 --weight-decay 0.0001 --eval-every 5
```

### 5. Final comparison

```bash
python experiments/05_compare.py --baseline-checkpoint results/baseline_paper_5/final_checkpoint.pt --finetuned-checkpoint results/adversarial_finetune/adv_finetuned_eps0.005_iters10.pt --batch-size 16
```

## Final saved results

All values below come from the approved saved JSON artifacts. No value was recomputed during documentation preparation.

### Clean baseline

Source: `results/comparison/comparison_results.json` and `results/baseline_paper_5/gaussian_noise/gaussian_noise_results.json`.

| Metric | Value |
|---|---:|
| Overall accuracy (OA) | 0.962139 (96.2139%) |
| Average accuracy (AA) | 0.904450 (90.4450%) |
| Cohen's kappa | 0.956816 |

### Gaussian-noise robustness

Source: `results/baseline_paper_5/gaussian_noise/gaussian_noise_results.json`.

| Sigma | OA | AA | Kappa | OA drop |
|---:|---:|---:|---:|---:|
| clean | 0.962139 | 0.904450 | 0.956816 | — |
| 0.001 | 0.962031 | 0.907854 | 0.956693 | 0.000108 |
| 0.005 | 0.962356 | 0.908008 | 0.957064 | -0.000217 |
| 0.010 | 0.957041 | 0.903551 | 0.951014 | 0.005099 |
| 0.050 | 0.548818 | 0.468363 | 0.479111 | 0.413322 |
| 0.100 | 0.291820 | 0.180749 | 0.191984 | 0.670319 |

### FGSM robustness

Source: `results/baseline_paper_5/adversarial_attacks/adversarial_results.json`.

| Epsilon | Robust OA | AA | Kappa | Attack success rate |
|---:|---:|---:|---:|---:|
| 0.001 | 0.862226 | 0.826838 | 0.843136 | 0.103845 |
| 0.005 | 0.346604 | 0.377078 | 0.260293 | 0.639756 |
| 0.010 | 0.181059 | 0.172225 | 0.071545 | 0.811816 |

### PGD robustness

Source: `results/baseline_paper_5/adversarial_attacks/adversarial_results.json`.

| Epsilon | Steps | Alpha | Robust OA | AA | Kappa | Attack success rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 10 | 0.000250 | 0.855283 | 0.822696 | 0.835278 | 0.111061 |
| 0.001 | 20 | 0.000125 | 0.854524 | 0.822313 | 0.834416 | 0.111850 |
| 0.001 | 30 | 0.00008333 | 0.854632 | 0.822375 | 0.834540 | 0.111738 |
| 0.005 | 10 | 0.001250 | 0.216424 | 0.223662 | 0.114346 | 0.775059 |
| 0.005 | 20 | 0.000625 | 0.211543 | 0.217447 | 0.109078 | 0.780133 |
| 0.005 | 30 | 0.00041667 | 0.210458 | 0.216341 | 0.107758 | 0.781261 |
| 0.010 | 10 | 0.002500 | 0.060968 | 0.067664 | -0.055958 | 0.936633 |
| 0.010 | 20 | 0.001250 | 0.055544 | 0.063960 | -0.060181 | 0.942271 |
| 0.010 | 30 | 0.00083333 | 0.053591 | 0.063131 | -0.062184 | 0.944300 |

### Before/after adversarial fine-tuning

Source: `results/comparison/comparison_results.json`. PGD comparisons use 20 steps.

| Evaluation | Clean baseline | Adversarially fine-tuned |
|---|---:|---:|
| Clean OA | 0.962139 | 0.965502 |
| Clean AA | 0.904450 | 0.908776 |
| Clean kappa | 0.956816 | 0.960629 |
| Gaussian noise, sigma=0.001 | 0.962031 | 0.965394 |
| Gaussian noise, sigma=0.005 | 0.962356 | 0.964851 |
| Gaussian noise, sigma=0.010 | 0.957041 | 0.963333 |
| Gaussian noise, sigma=0.050 | 0.548818 | 0.702105 |
| Gaussian noise, sigma=0.100 | 0.291820 | 0.268605 |
| FGSM, ε=0.001 | 0.862226 | 0.944023 |
| FGSM, ε=0.005 | 0.346604 | 0.762855 |
| FGSM, ε=0.010 | 0.181059 | 0.422977 |
| PGD-20, ε=0.001 | 0.854741 | 0.943697 |
| PGD-20, ε=0.005 | 0.212844 | 0.722716 |
| PGD-20, ε=0.010 | 0.054676 | 0.260794 |

## Scientific and reproducibility limitations

- Per-band min-max scaling is fit over the complete cube before splitting, so held-out and background pixels influence preprocessing statistics.
- The approved split is random by labeled pixel. Because samples are 5×5 patches, training and test patches can overlap spatially.
- Saved training results represent one seed-42 run; no multi-seed mean or variance is available.
- PGD uses random starts, while the standalone attack and final comparison entry points do not reset an attack seed. Small differences between separate saved PGD evaluations are therefore expected.
- Gaussian noise and adversarial budgets operate after normalization and `[0,1]` clipping; they should not be interpreted directly as physical radiance or reflectance changes.
- The clean baseline evaluates the test set periodically but saves the fixed epoch-150 model rather than selecting a best test epoch.
- The classification head applies GELU after its final 16-output linear layer, following the incorporated implementation.
- This repository uses a paper-aligned class allocation and selected training defaults, but does not establish exact identity with every preprocessing, sampling, or reporting choice in the original HyperSL paper.

Additional limitations and direct code references are documented in [REPORT_EVIDENCE.md §9](REPORT_EVIDENCE.md#9-potential-scientific-caveats-supported-by-the-repository).

## Public-artifact metadata notice

The original local logs and saved JSON artifacts contained historical absolute checkpoint paths from the experiment machine. In this public package, only those checkpoint metadata fields were normalized to the repository-relative path documented above; numerical results were not changed. Verbose original logs remain excluded from public Git by `.gitignore`, while the compact final JSON files are included as the primary numerical evidence.

## HyperSL attribution

This work builds on the official HyperSL implementation and pretrained weights:

- upstream source: <https://github.com/kkweil/HyperSL>
- pretrained weights: <https://huggingface.co/WeilKon/HyperSL/tree/main>

Please cite the original work:

```bibtex
@ARTICLE{10981753,
  author={Kong, Weili and Liu, Baisen and Bi, Xiaojun and Yu, Changdong and Li, Xinyao and Chen, Yushi},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={HyperSL: A Spectral Foundation Model for Hyperspectral Image Interpretation},
  year={2025},
  volume={63},
  number={5513119},
  pages={1-19},
  doi={10.1109/TGRS.2025.3566205}
}
```

No license is assigned here to upstream HyperSL code or weights. Their redistribution status must be confirmed with the upstream authors/project before copied files are published. This repository also does not grant rights to redistribute third-party datasets.

## Evidence and provenance

For exact preprocessing behavior, checkpoint selection, attack equations, complete metrics, artifact hashes, figure inventory, and confidence labels, see:

**[REPORT_EVIDENCE.md](REPORT_EVIDENCE.md)**
