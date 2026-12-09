# IMGS-789 repository evidence report

Audit scope: existing repository code, saved checkpoints, logs, result files, and data artifacts only. No training or experiment was run. Confidence labels mean: **VERIFIED** = directly established by repository code/artifacts; **INTERPRETATION** = repository-supported inference; **UNRESOLVED** = insufficient repository evidence.

## 1. Project and model

- **VERIFIED — pretrained checkpoint.** Downstream construction always loads `checkpoints/0_base_mask95_checkpoint.pt`; its local SHA-256 is `34688D3B4FEA7233EF3ADB2DD7C72967BDE56FCB836F18B45781AA8C5A436713`. The loader extracts `checkpoint["model"]`, removes `module.` prefixes, and strictly loads it into `model.spectral_encoder` (`src/model.py:11-15,18-20,33-60`). The clean final checkpoint also records `pretrained_checkpoint: 0_base_mask95_checkpoint.pt` (`experiments/02_baseline_paper_protocol.py:396-412`; artifact `results/baseline_paper_5/final_checkpoint.pt`). The pretraining file itself contains epoch 0 and 174 `module.*` model-state tensors. Its upstream training dataset/provenance is not encoded in this repository (**UNRESOLVED**).
- **VERIFIED — model variant and used components.** The downstream wrapper instantiates `ClassificationModel(class_num=16, model_size="small")`, despite `base` appearing in the pretrained filename (`src/model.py:18-36`). The small model is a 256-dimensional `SpectralSharedEncoder` with encoder depth 8, decoder depth 4, and 8 heads (`vendor/hypersl/engine/classification.py:11-21`). Classification calls only `spectral_encoder.encoder_forward(..., mask_ratio=0.0)`; the reconstruction decoder is not used (`vendor/hypersl/engine/classification.py:83-90`). Encoder embeddings are spatially reshaped, processed by a convolutional block, globally pooled, and classified.
- **VERIFIED — frozen versus trainable.** No encoder-freezing operation exists in the downstream scripts; AdamW receives `model.parameters()` (`experiments/02_baseline_paper_protocol.py:273-277`; adversarial fine-tuning: `experiments/04_adversarial_finetune.py:163-169`). Thus the spectral encoder, convolutional block, and MLP classifier are optimized end-to-end. Two positional-encoding parameters are explicitly non-trainable: `div_term` and `pe` (`vendor/hypersl/engine/model.py:84-89`). All other parameters retain PyTorch's default `requires_grad=True`. This applies both to clean and adversarial fine-tuning.
- **VERIFIED — classification head.** After the 256-channel encoder output: `Conv2d(256,64,k=1,s=1)` → BN → GELU → `Conv2d(64,512,k=3,s=2,p=1)` → BN → GELU → adaptive average pool to 1×1 → `Linear(512,1024)` → dropout 0.2 → GELU → `Linear(1024,1024)` → dropout 0.4 → GELU → `Linear(1024,16)` → GELU (`vendor/hypersl/engine/classification.py:57-81`). The final GELU means the values passed to cross-entropy are not conventional unconstrained raw logits.
- **VERIFIED — input dimensions and patch construction.** Approved runs use tensors `(B,5,5,200)` (batch, rows, columns, bands): patch size 5 is the script default and is stored in the clean checkpoint (`experiments/02_baseline_paper_protocol.py:109-119,202-216,396-412`; `logs/baseline_paper_5.log:5`). Each patch is centered on a labeled pixel and sliced from a reflect-padded full cube (`src/dataset.py:71-107,112-138`). Inside HyperSL, spatial positions are flattened to `(B×25,1,200)` for spectral embedding; encoder features are reshaped back to `(B,256,5,5)` (`vendor/hypersl/engine/model.py:165-180,191-193`; `vendor/hypersl/engine/classification.py:83-87`).
- **VERIFIED — wavelengths.** A 220-channel AVIRIS calibration table is parsed, channels 104–108, 150–163, and 220 are removed, and a 200-element float32 nanometer vector is produced (`src/wavelengths.py:11-25,29-76`). The audited vector spans 400.02–2489.11 nm. It is formed as `(1,200)` then expanded to `(B,200)` without copying (`experiments/02_baseline_paper_protocol.py:232-237,299-301`). HyperSL transforms wavelength as `(wavelength_nm - 400)/10` and uses sine/cosine positional encoding (`vendor/hypersl/engine/model.py:165-180`). Wavelengths are not perturbed by noise or attacks.

## 2. Indian Pines and preprocessing

- **VERIFIED — data dimensions/classes.** `Indian_pines_corrected.mat` contains a 145×145×200 `uint16` cube (observed range 955–9604); `Indian_pines_gt.mat` is 145×145 with labels 0–16. Background label 0 is excluded and labels 1–16 become targets 0–15, leaving 10,249 labeled pixels and 16 classes (`src/dataset.py:13-43,46-64`; data files `data/Indian_pines_corrected.mat`, `data/Indian_pines_gt.mat`). The loader converts the cube to float32 and labels to int64 (`src/dataset.py:34-36`).
- **VERIFIED — band removal.** The supplied cube is already the 200-band corrected product; no bands are removed from cube values at runtime. The project removes 20 corresponding calibration-table channels only when constructing wavelengths: 104–108 (5), 150–163 (14), and 220 (1) (`src/wavelengths.py:18-25,47-73`).
- **VERIFIED — normalization and scope.** Each of the 200 bands is independently min–max scaled to `[0,1]` using minima and maxima over **all 145×145 spatial pixels**, before splitting (`src/dataset.py:227-263`; approved run call order `experiments/02_baseline_paper_protocol.py:180-197`). This includes background, training, and held-out test locations.
- **VERIFIED — approved sampling.** Seed 42 drives a per-class shuffle. The first paper-allocation count in each class is allocated, and all remaining labeled pixels go to test; the allocated set is internally split 80/20 into 822 train and 209 validation indices (`src/split.py:9-19,22-76`). The approved baseline merges those two pools, giving exactly 1,031 training and 9,218 test samples with no validation set (`experiments/02_baseline_paper_protocol.py:188-200`). Per-class `(train+val)/test` counts are: 1 `5/41`, 2 `143/1285`, 3 `83/747`, 4 `24/213`, 5 `49/434`, 6 `73/657`, 7 `3/25`, 8 `48/430`, 9 `2/18`, 10 `98/874`, 11 `246/2209`, 12 `60/533`, 13 `21/184`, 14 `127/1138`, 15 `39/347`, 16 `10/83` (`src/split.py:13-19`; `data/indian_pines_split_v2_seed42.npz`).
- **VERIFIED — seeds.** Split/training seed is 42 (`src/split.py:9-11`; `experiments/02_baseline_paper_protocol.py:48-55,169`). It seeds Python, NumPy, PyTorch, and all CUDA devices. Gaussian evaluation recreates a CPU generator with seed 42 for every sigma (`experiments/02_gaussian_noise.py:129-133`; `src/noise.py:47-58`). Attack evaluation does not call a seeding function in `experiments/03_adversarial_attacks.py` (**VERIFIED**).
- **VERIFIED — boundaries.** A two-pixel reflect pad is applied for 5×5 patches; patches are centered on the labeled coordinate (`src/dataset.py:96-107,112-124`).
- **VERIFIED — protocol distinction inside this repository.** The older baseline uses `data/indian_pines_split_seed42.npz`, validation selection, and 10 train + 5 validation pixels per class (`src/dataset.py:171-224`; `experiments/01_baseline.py:110-145,240-257`), producing 160/80/10,009 samples and OA 77.55% (`results/baseline/clean_metrics.json:1-8`). It is not the approved paper-protocol baseline. A spatial split artifact/code path also exists but is not used by the approved run (`src/split.py:79-233`; `data/indian_pines_split_spatial_seed42.npz`).
- **UNRESOLVED — equivalence to the external HyperSL paper.** Repository comments call the 1,031/9,218 allocation, 150 epochs, AdamW LR `1e-4`, and weight decay `0.05` paper-aligned (`experiments/02_baseline_paper_protocol.py:27-37,102-107`), but the paper/protocol source is not included. The repository directly proves its own single-seed random-pixel implementation, 5×5 reflect patches, and full-cube min–max scaling; it does not prove that the original paper used identical preprocessing, patch size, random realization, or reporting aggregation.

## 3. Approved clean downstream result

- **INTERPRETATION — selection.** The approved clean baseline is the unweighted fixed-epoch run `results/baseline_paper_5/final_checkpoint.pt`, not simply the numerically highest artifact. It is the default input to Gaussian evaluation, adversarial evaluation, adversarial fine-tuning, and the final comparison (`experiments/02_gaussian_noise.py:46-53`; `experiments/03_adversarial_attacks.py:85-92`; `experiments/04_adversarial_finetune.py:45-51`; `experiments/05_compare.py:176-187`). The class-weighted alternative is not referenced downstream and scored 95.71% (`logs/baseline_paper_5_classweighted.log:316-319`); the older validation-selected baseline is a different protocol.
- **VERIFIED — checkpoint/result.** `results/baseline_paper_5/final_checkpoint.pt` is epoch 150, seed 42, patch 5, batch 16, LR `1e-4`, weight decay `0.05`, test loss 0.1366158, test accuracy 0.9621393; SHA-256 `70F851ED7BE0ADADAD6139A17A0CE94E655350F127F49B084DF4B89292C00FDE` (checkpoint metadata; `logs/baseline_paper_5.log:5-10,314-318`). Numerical source files are `results/baseline_paper_5/gaussian_noise/gaussian_noise_results.json:2-7`, `results/comparison/comparison_results.json:2-30`, and `logs/baseline_paper_5.log`.

| Clean metric | Value |
|---|---:|
| OA | 0.9621393 (96.2139%) |
| AA | 0.9044504 (90.4450%) |
| Cohen's kappa | 0.9568161 |
| Per-class accuracy, classes 1–16 | `[0.804878, 0.992996, 0.875502, 0.962441, 0.970046, 0.993912, 1.000000, 0.995349, 0.166667, 0.945080, 0.969217, 0.975610, 0.994565, 0.992091, 0.832853, 1.000000]` |

All values above are **VERIFIED** from `results/comparison/comparison_results.json:7-29`; OA/AA/kappa independently match `results/baseline_paper_5/gaussian_noise/gaussian_noise_results.json:5-7`.

## 4. Gaussian-noise robustness

- **VERIFIED — operation.** For every patch tensor element, the code computes `x_noisy = clamp(x + sigma*z, 0, 1)`, where `z` is sampled by `torch.randn` and hence `z ~ N(0,1)` (`src/noise.py:5-32`). Equivalently, pre-clipping noise is i.i.d. `N(0,sigma^2)` per batch/sample/spatial position/band. A fresh tensor draw is made batch-by-batch; because a seed-42 generator is reset once per sigma, each level uses a reproducible sequence and corresponding entries across sigma sweeps derive from the same pseudorandom stream (`experiments/02_gaussian_noise.py:129-137`).
- **VERIFIED — pipeline location.** The clean, already normalized 5×5×200 patch is moved to the device; noise is added immediately before model inference, while wavelengths and labels are unchanged (`src/evaluate.py:39-59`; `src/noise.py:35-44`). Values are clipped to `[0,1]` after addition (`src/noise.py:30-32`).
- **VERIFIED — tested levels/results.** Sigma values are `[0.001,0.005,0.01,0.05,0.1]` (`experiments/02_gaussian_noise.py:33-34`). Source: `results/baseline_paper_5/gaussian_noise/gaussian_noise_results.json:1-160`; implementation: `experiments/02_gaussian_noise.py:103-169`.

| sigma | OA | AA | kappa | OA drop from clean |
|---:|---:|---:|---:|---:|
| clean | 0.962139 | 0.904450 | 0.956816 | — |
| 0.001 | 0.962031 | 0.907854 | 0.956693 | 0.000108 |
| 0.005 | 0.962356 | 0.908008 | 0.957064 | -0.000217 (small improvement) |
| 0.010 | 0.957041 | 0.903551 | 0.951014 | 0.005099 |
| 0.050 | 0.548818 | 0.468363 | 0.479111 | 0.413322 |
| 0.100 | 0.291820 | 0.180749 | 0.191984 | 0.670319 |

Per-class arrays and measured L2/L∞/spectral-angle distortions for every level are stored in the same JSON (`:16-39,46-69,76-99,106-129,136-159`). All table values are **VERIFIED**. No Gaussian-noise figure file is present (**VERIFIED**).

## 5. FGSM

- **VERIFIED — equation/domain.** With true label `y` and cross-entropy `L`, the implementation is `x_adv = clip_[0,1](x + epsilon * sign(∇_x L(f_theta(x,w), y)))` (`src/attacks.py:6-43`). The differentiated input is the complete normalized patch tensor `(B,5,5,200)`, not wavelengths or a center-pixel spectrum. It is an untargeted L∞ attack using true dataset labels (`src/evaluate.py:39-47`; `src/attacks.py:30-38`).
- **VERIFIED — mode and projection.** Attack generation forces `model.eval()` and restores training mode only if the caller was training (`src/attacks.py:22-28,40-43`). There is no additional projection step beyond the single epsilon sign step and `[0,1]` clipping; clipping can make the realized perturbation smaller near bounds.
- **VERIFIED — epsilons/results.** Epsilons are 0.001, 0.005, 0.01 (`experiments/03_adversarial_attacks.py:34-36,154-173`). Source: `results/baseline_paper_5/adversarial_attacks/adversarial_results.json:2-99`; summary log: `logs/adversarial_attacks.log:12-17`.

| epsilon | robust OA | AA | kappa | ASR |
|---:|---:|---:|---:|---:|
| 0.001 | 0.862226 | 0.826838 | 0.843136 | 0.103845 |
| 0.005 | 0.346604 | 0.377078 | 0.260293 | 0.639756 |
| 0.010 | 0.181059 | 0.172225 | 0.071545 | 0.811816 |

ASR is the fraction of initially correct samples made incorrect (`src/metrics.py:63-86`). Per-class accuracies and distortions are in the JSON at `:13-35,44-66,75-97`. No FGSM figure file is present (**VERIFIED**).

## 6. PGD

- **VERIFIED — algorithm.** Random start is enabled by default: `x^0 = clip_[0,1](x + U[-epsilon,epsilon])`. Each step performs `x^(t+1/2)=x^t + alpha*sign(∇_x L(f_theta(x^t,w),y))`, then elementwise L∞ projection `delta=clip(x^(t+1/2)-x,-epsilon,epsilon)` and valid-domain clipping `x^(t+1)=clip_[0,1](x+delta)` (`src/attacks.py:46-113`). The attack uses true labels, the full normalized patch tensor, model eval mode, and L∞ norm.
- **VERIFIED — sweep.** Epsilon is 0.001, 0.005, or 0.01; iterations are 10, 20, or 30; `alpha = 2.5*epsilon/iterations` (`experiments/03_adversarial_attacks.py:34-36,175-197`; `src/attacks.py:79-80`). Source: `results/baseline_paper_5/adversarial_attacks/adversarial_results.json:101-397`; log `logs/adversarial_attacks.log:20-28`.

| epsilon | steps | alpha | robust OA | AA | kappa | ASR |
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

All table values are **VERIFIED**. Per-class arrays/distortions are stored beside each row in the JSON. No PGD figure file is present (**VERIFIED**).

## 7. Adversarial training

- **VERIFIED — procedure.** Training starts from the approved clean checkpoint and replaces every clean training batch with a PGD adversarial batch; clean and adversarial examples are **not mixed** (`experiments/04_adversarial_finetune.py:45-51,132-165`; `src/train.py:21-51,61-93`). Training PGD uses epsilon 0.005, 10 steps, random start, and implicit `alpha=2.5*0.005/10=0.00125`; examples are clipped/projected exactly as in Section 6 (`experiments/04_adversarial_finetune.py:82-98,174-189`; `src/attacks.py:79-108`).
- **VERIFIED — loss/updates.** The sole optimization loss is unweighted cross-entropy on adversarial examples and true labels; one optimizer step follows each generated adversarial batch (`src/train.py:52-101`). AdamW receives all model parameters, LR `1e-5`, weight decay `1e-4`; 30 epochs, batch 16, seed 42 (`experiments/04_adversarial_finetune.py:54-60,83-110,166-169`). Betas/epsilon are not explicitly set and therefore depend on the installed PyTorch AdamW defaults (**VERIFIED**).
- **VERIFIED — final artifacts.** Final checkpoint: `results/adversarial_finetune/adv_finetuned_eps0.005_iters10.pt`, epoch 30, SHA-256 `C67D02B28C04789DFC345B05D7232A3E8F21002310CC105D4F832B2D1AE5F465`; rolling copy: `results/adversarial_finetune/latest_checkpoint.pt`; history: `results/adversarial_finetune/training_history.json`; log: `logs/adversarial_finetune.log:79-83`.
- **VERIFIED — clean trade-off.** Clean OA changes from 0.962139 (before) to 0.965502 (after); AA 0.904450→0.908776; kappa 0.956816→0.960629 (`results/comparison/comparison_results.json:7-29,158-180`). Thus this saved run did not trade away clean OA.
- **VERIFIED — matched final comparison (PGD uses 20 steps).** Source: `results/comparison/comparison_results.json:89-151,240-302`; implementation fixes comparison PGD to 20 steps (`experiments/05_compare.py:36-50,117-160`).

| attack | setting | baseline robust OA | adversarially trained robust OA |
|---|---|---:|---:|
| FGSM | ε=0.001 | 0.862226 | 0.944023 |
| FGSM | ε=0.005 | 0.346604 | 0.762855 |
| FGSM | ε=0.010 | 0.181059 | 0.422977 |
| PGD-20 | ε=0.001, α=0.000125 | 0.854741 | 0.943697 |
| PGD-20 | ε=0.005, α=0.000625 | 0.212844 | 0.722716 |
| PGD-20 | ε=0.010, α=0.00125 | 0.054676 | 0.260794 |

The epoch-30 in-training check used the training attack itself (PGD-10, ε=0.005) and measured 0.723584 robust OA after training (`results/adversarial_finetune/training_history.json`, final entry; `logs/adversarial_finetune.log:79`). The corresponding standalone baseline PGD-10 result is 0.216424 (`results/baseline_paper_5/adversarial_attacks/adversarial_results.json:203-232`). These are separate stochastic evaluations.

## 8. Figure inventory

- **VERIFIED — no report-ready figure files exist.** Recursive inspection found no `.png`, `.jpg`, `.jpeg`, `.svg`, `.pdf`, `.eps`, `.tif`, `.tiff`, or `.bmp` files. The repository therefore contains no current figure whose filename, axes, title, or labels can be scientifically audited. Numerical JSON/log artifacts exist, but no plotting script or saved figure is present. Consequently, there are no misleading figure labels/titles to flag, and references to robustness “figures” would currently be unsupported.

## 9. Potential scientific caveats supported by the repository

- **VERIFIED — normalization leakage risk.** Band min/max values are computed over the complete cube before the train/test split (`src/dataset.py:241-263`; `experiments/02_baseline_paper_protocol.py:180-197`). Test and background pixels therefore influence preprocessing statistics, even though labels are not used.
- **VERIFIED — spatial dependence/patch overlap.** The approved split is a random pixel split with no spatial exclusion (`src/split.py:22-76`), while every sample contains a 5×5 neighborhood (`src/dataset.py:96-124`). Train and test patches can overlap and share physical pixels. A buffered spatial split was implemented separately but not used (`src/split.py:92-233`). This can make random-pixel accuracy optimistic relative to spatially disjoint evaluation.
- **VERIFIED — epsilon/sigma scale.** Epsilon and sigma are in full-cube, per-band min–max units, not raw radiance/reflectance units (`src/dataset.py:227-263`; `src/noise.py:9-21`; `src/attacks.py:11-17,60-74`). The same numeric perturbation therefore represents a band-dependent fraction of the original raw scale; `[0,1]` clipping truncates noise/attack changes near normalized extrema.
- **VERIFIED — single saved training run.** Clean and adversarial checkpoints encode seed 42, and no multi-seed aggregate results are stored. Reported results are a single training realization (`results/baseline_paper_5/final_checkpoint.pt`; `results/adversarial_finetune/adv_finetuned_eps0.005_iters10.pt`).
- **VERIFIED — stochastic PGD reporting.** PGD uses a random start (`src/attacks.py:55,87-90`), but the attack and comparison entry points do not reset a random seed (`experiments/03_adversarial_attacks.py`; `experiments/05_compare.py`). Slightly different saved 20-step baseline values (e.g., ε=0.005: 0.211543 standalone versus 0.212844 comparison) are therefore expected from distinct random starts (`adversarial_results.json:236-265`; `comparison_results.json:132-146`). No repeated-start mean/worst-case result is stored.
- **VERIFIED — repeated test evaluation, but no coded test-based selection.** The clean baseline evaluates the test set every 20 epochs and again at epoch 150 (`experiments/02_baseline_paper_protocol.py:338-385`), but saves only the fixed final epoch and states intermediate test numbers do not influence selection (`:338-340,392-413`). Scientific reporting should describe this as fixed-epoch, not validation-selected.
- **VERIFIED — final activation.** The classifier applies GELU after its 16-output linear layer, then cross-entropy is computed on those transformed outputs (`vendor/hypersl/engine/classification.py:72-90`; `experiments/02_baseline_paper_protocol.py:303-316`). This is an implementation-specific departure from the usual raw-logit classification head and should be disclosed.
- **UNRESOLVED — external paper comparability.** Because the original paper and its exact data realization/preprocessing are absent, numerical comparison to published HyperSL values cannot be certified as protocol-identical from this repository alone.

## Compact claim table

| Claim | Value | Evidence | Confidence |
|---|---|---|---|
| Pretrained encoder | `0_base_mask95_checkpoint.pt`, SHA-256 `34688D…6713` | `src/model.py:11-60`; local checkpoint | VERIFIED |
| Downstream model | HyperSL small, 256-d, encoder-only feature path + conv/pool/MLP | `vendor/hypersl/engine/classification.py:11-21,57-90` | VERIFIED |
| Fine-tuning scope | All model parameters except frozen `div_term`/`pe` | `vendor/hypersl/engine/model.py:84-89`; `experiments/02_baseline_paper_protocol.py:273-277` | VERIFIED |
| Input | `(B,5,5,200)`, reflect padding | `src/dataset.py:71-138`; baseline checkpoint/log | VERIFIED |
| Wavelengths | 200 AVIRIS centers, 400.02–2489.11 nm; channels 104–108, 150–163, 220 omitted | `src/wavelengths.py:18-76` | VERIFIED |
| Data/split | 145×145×200, 16 classes; 1,031 train / 9,218 test, seed 42 | `src/dataset.py:13-64`; `src/split.py:9-76`; split NPZ | VERIFIED |
| Normalization | Per-band min–max over complete cube | `src/dataset.py:227-263` | VERIFIED |
| Approved clean baseline | OA 0.962139; AA 0.904450; κ 0.956816 | `results/comparison/comparison_results.json:2-30` | VERIFIED |
| Baseline approval | Unweighted `baseline_paper_5/final_checkpoint.pt` is all downstream scripts' default | `experiments/02_gaussian_noise.py:46-53`; `03_adversarial_attacks.py:85-92`; `04_adversarial_finetune.py:45-51`; `05_compare.py:176-187` | INTERPRETATION |
| Gaussian operation | `clip(x + N(0,sigma²),0,1)`, σ 0.001–0.1 | `src/noise.py:5-32`; Gaussian JSON | VERIFIED |
| FGSM | True-label, full-patch, L∞, eval mode, ε 0.001/0.005/0.01 | `src/attacks.py:6-43`; adversarial JSON | VERIFIED |
| PGD | True-label, random-start L∞, projection/clipping, 10/20/30 steps | `src/attacks.py:46-113`; adversarial JSON | VERIFIED |
| Adversarial training | PGD-10 ε=0.005 α=0.00125; adversarial-only CE; 30 epochs | `src/train.py:21-101`; `experiments/04_adversarial_finetune.py:82-98,174-189` | VERIFIED |
| Clean OA after defense | 0.965502 (before 0.962139) | `results/comparison/comparison_results.json:7-29,158-180` | VERIFIED |
| Figures | None present | Recursive repository file inventory | VERIFIED |
| Paper-protocol identity | Cannot be certified beyond repository comments/allocation | Paper absent; `experiments/02_baseline_paper_protocol.py:27-37,102-107` | UNRESOLVED |
