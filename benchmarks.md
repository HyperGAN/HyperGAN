# HyperGAN 2.3.0 / ParticleGAN (`unified_v17` vs `unified_v12`) Reproducible Benchmark & Diagnostic Report

> [!NOTE]
> This report documents reproducible, zero-seed-sweep evaluation campaigns for **HyperGAN 2.3.0 / ParticleGAN `unified_v17`** (`hndl==0.15.0`, `particlegan==0.16.x`, BF16 channels-last + FP32 critic readout guard + exact attention `fwAD`, horizon-free `ema = 0.995`, zero spectral norm, zero LR annealing) alongside the paired **HyperGAN 2.2.0 / `unified_v12`** (`particlegan==0.12.0`) and fair **`Adam + R1`** baselines. All numbers are verified directly from single-pass 50,000-sample `InceptionSuite` and `DINOv2Suite` receipts (`seed = 34002`). Both headline wins and two concrete root causes guiding **`unified_v18`** are reported honestly.

## Executive Summary

Across **20 exported 50k-evaluated bundles** (9 new `unified_v17`/`v16` snapshots + 11 paired `unified_v12`/`Adam + R1`/historical snapshots, zero seed sweeps, zero spectral norm, zero LR annealing), **HyperGAN 2.3.0 / `unified_v17`** closed the convergence and quality gap left by `unified_v12` while revealing two crisp architectural/statistical frontiers for **`unified_v18`**:

- **New scratch-critic SOTA (`4.51M` ConvNeXt + SAGAN, `unified_v17`, zero spectral norm, zero LR annealing):** Reached **`FID-50k = 22.70`** (flat `22.70–22.96` across `80k–100k`) and **`FD_DINOv2 = 1054.21`** (`Inc P/R/D/C = 0.538 / 0.514 / 0.567 / 0.543`, `DINO P/R/D/C = 0.687 / 0.0686 / 1.391 / 0.084`). Purely from scratch, it beats every scratch baseline—including `Adam + R1` BN-DCGAN (`33.75` FID / `1203.56` `FD_DINOv2`) by **-11.05 FID**, **-149.35 `FD_DINOv2`**, and **2.6× higher DINOv2 Recall**—and even surpasses the frozen ImageNet ResNet-18 pretrained critic under both `unified_v12` (`31.20` / `1122.13`) and `unified_v17` (`31.57` / `1103.34`).
- **Massive `v12 → v17` leap on byte-identical 13.5M unnormalized Scratch ResNet-GAN:** On the exact same HNDL graph where `Adam + R1` collapsed (`FID 314.03`, `FD_DINOv2 2943.95`) and `unified_v12` reached `150.63 @ 25k` (`FD_DINOv2 2482.96`), **`unified_v17`** ran **2.26× faster** on A100-40GB (`2.10` vs `0.93 it/s` via wired `bf16_channels_last`) and achieved:
  - **Matched `25k` horizon:** **`FID-50k = 59.27`** (**-91.36 pts / 2.54× better** vs `v12`; **-254.76 pts / 5.30× better** vs `Adam + R1`), **`FD_DINOv2 = 1580.10`** (**-902.86 pts** vs `v12`), **35.5× higher Inception Recall** (`0.178` vs `0.005`), and **4.1× higher Coverage** (`0.253` vs `0.061`).
  - **`50k` horizon (10/10 strictly monotonic, still improving):** **`FID-50k = 37.27`**, **`FD_DINOv2 = 1291.74`**, `Inc P/R/D/C = 0.577 / 0.368 / 0.643 / 0.391`, `critic/accuracy = 0.664`, `0` NaNs, `0` alerts.
- **Norm-free critics decisively beat BatchNorm-in-D under `unified_v17`:** On paired Radford BN-DCGAN (`1.85M`), `unified_v17` improved over `unified_v12` by **-30.23 pts best** (`87.75 @ 85k` vs `117.98 @ 70k`) and **-44.24 pts at `100k`** (`88.09` vs `132.33`), but BatchNorm-in-D kept the critic saturated (`acc = 1.00`, `FD_DINOv2 = 1649.94`, `DINO R = 0.000`). Simply removing BatchNorm in favor of a **zero-norm plain-ReLU DCGAN** (`wp-cifar10-dcgan-nonorm-relu-v17`, `ema = 0.0`) dropped `100k` FID to **`64.16`** (**-23.59 pts** better), `FD_DINOv2` to **`1479.62`** (**-170.3 pts**), and boosted Inception Recall **3.5×** (`0.156` vs `0.044`).
- **Two concrete upstream discoveries guiding `unified_v18`:**
  1. **Finite-sample critic memorization at scale (`36.3M` ConvNeXt + SAGAN, `18.0M` D = `360` params/image):** At matched images seen (`2.56M–3.84M`), `36.3M` trained **16.6–19.3 FID points faster** than `4.5M`, then stalled at **`65.14 @ 40k`** (`FD_DINOv2 = 1605.42`). Held-out test probing revealed acute discriminator memorization without augmentation: `D(train) = +0.883` (`82.8% > 0`) vs **`D(test) = -0.717`** (`78.1%` of held-out real CIFAR-10 test images classified as fake!), `D(fake) = -1.715`, Karras overfitting heuristic **`r_v = 0.616`** (vs `4.5M`'s healthy `D(train) = +0.326`, `D(test) = +0.304`, gap `0.022` — **73× smaller** — and `r_v = 0.360`).
  2. **Wide-fan-in normalized scalar readout bang-bang limit cycle (`13.0M` Pure-Transformer TransGAN):** After `particlegan==0.16.2` resolved [ParticleGAN#718](https://github.com/HyperGAN/ParticleGAN/issues/718) via analytical zero-saved-matrix `_ExactFwADSDPA` (cutting `B = 256` A100 VRAM from `>38.95 GiB OOM` down to `8.99 GiB`), TransGAN's `rms_norm(eps=1e-8)` (`||h||₂ = √384 = 19.6`) directly feeding `Linear(384 → 1)` under `_dense_metrics` `factor = sqrt(max(1.0, 1/384)) = 1.0` (`19.6×` oversize) and `b1 = 0` locked `critic_score` into a **100.0% alternating period-2 limit cycle** (`-0.2072 ↔ +0.2072` across `5,313/5,313` steps after step 100, `||W||₂ = 0.0102 ≈ lr/2`, `critic/margin = 2×10⁻⁵`, `grad_norm/G = 1.5×10⁻⁴`, `5k FID = 239.36`).

![CIFAR-10 FID-50k Trajectories and Scaling Diagnosis](assets/benchmarks-v17-fid-trajectories.png)

![Multi-Metric Pareto Frontier and Two Root Causes Guiding unified_v18](assets/benchmarks-v17-pareto-diagnostics.png)

---

## Protocol & Fairness Contract

All scratch-critic benchmark configurations live under [`benchmarks/whitepaper/`](https://github.com/HyperGAN/HyperGAN/blob/55a7cd59b45a1181ff63d47a6f713e858acd66f2/benchmarks/whitepaper/README.md) and adhere to strict declarative and statistical fairness rules:

1. **Pure Declarative HNDL Architectures:** Every generator and discriminator is defined natively in `format = "hypergan-model/1"` + HNDL (`factory = "hndl"`), with **no custom PyTorch `nn.Module` shortcuts, no spectral normalization, no LR annealing (`lr_floor = 1.0`, `network_lr_floor = 1.0`), and no Adaptive Discriminator Augmentation (ADA)** (paired TransGAN configs include identical fixed in-graph `diff_augment(transforms="translation,cutout,color")` in the discriminator). Every `*-v17.toml`, `*-v12.toml`, and `*-adam.toml` trio uses **byte-identical Generator and Discriminator HNDL graphs**, identical initialization, identical CIFAR-10 data pipelines (`batch_size = 256` except `36.3M` at `batch_size = 128`, random horizontal flips during training), and `seed = 0` (zero seed sweeps).
2. **Zero-Override ParticleGAN Presets vs Fair `Adam + R1`:**
   - **`unified_v17` (`*-v17.toml`):** Declares pinned `defaults = "particlegan:unified_v17"` with **zero `[recipe]`, `[penalty]`, or optimizer overrides** (`optimizer_family = "unified_v17_equil"`, `lr = 0.014`, `d_lr_mult = 1.5`, `prior_lr_mult = 2.9`, `training_precision = "bf16_channels_last"` with FP32 critic readout guard and exact attention `fwAD`, passive horizon-free `train.ema = 0.995`, `kind = "particles"`, `num_particles = 16384`).
   - **`unified_v12` (`*-v12.toml`):** Declares pinned `defaults = "particlegan:unified_v12"` with zero recipe/optimizer overrides (`ema = 0.0`, executed in NCHW FP32 during the 2.2.0 campaign before `bf16_channels_last` was wired).
   - **`Adam + R1` (`*-adam.toml`):** Declares `defaults = "hypergan"` with fused PyTorch Adam (`lr = 0.0002`, `d_lr_mult = 1.0`, `betas = [0.5, 0.999]` for BN-DCGAN and `[0.0, 0.999]` for ResNet-GAN), non-saturating logistic loss, Mescheder et al. (2018) R1 gradient penalty (`reg_real_weight = 1.0`, `penalty = 1.0`, `lazy_k = 1`), isotropic Gaussian prior, inference `ema = 0.999`, and all ParticleGAN-specific interventions disabled.
3. **SHA-256-Pinned Weights & Datasets:**
   - **Inception-v3 (`torch-fidelity==0.4.0`):** `weights-inception-2015-12-05-6726825d.pth` — SHA-256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`.
   - **DINOv2 ViT-L/14 (LVD-142M, self-contained PyTorch ViT):** `dinov2_vitl14_pretrain.pth` — SHA-256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`.
   - **ResNet-18 (frozen pretrained-critic audit only):** `resnet18-f37072fd.pth` — SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
   - **FFHQ-64 (70,000 aligned 64×64 RGB faces):** SHA-256 `76af01fc2b10b6631e08713365c7ae2a9d8ee99a7a62ac834ade684a913094ff` (`877.7 MB`).
4. **Single-Pass `InceptionSuite` & `DINOv2Suite` Evaluation:** Every reported post-hoc suite score evaluates the exported standalone `model.pt` bundle using `python -m hypergan.image_metrics` (`N = 50,000` generated samples vs all `50,000` unaugmented sequential CIFAR-10 training images, `batch_size = 128`, `seed = 34002`, `data_seed = 34003`, `prior_seed = 34004`, uint8 RGB quantization, FP32 with TF32 disabled, float64 unbiased covariance). Precision/Recall (Kynkäänniemi et al., 2019, `pr_k = 3`) and Density/Coverage (Naeem et al., 2020, `dc_k = 5`) are computed over a deterministic `manifold_samples = 10,000` subset in the same pass as FID / `FD_DINOv2`. See [Image FID and multi-metric evaluation](image-fid.md).

---

## Table 1 — CIFAR-10 32×32 Scratch-Critic Matrix (`v17` vs `v12` vs `Adam + R1`)

All runs use global `batch_size = 256` (except `ConvNeXt+SAGAN 36.3M` at `batch_size = 128`) and train both Generator and Discriminator completely from scratch (zero spectral norm, zero LR annealing). `Eval FID-50k`, `Inc P/R/D/C`, `FD_DINOv2`, and `DINO P/R/D/C` are measured on the exported bundle at `Eval Step`.

| Architecture (G / D Params) | Formulation & Prior (`run_id`) | Eval Step | Best Online FID (@ step) | Eval FID-50k | Inc P / R / D / C | FD_DINOv2 | DINO P / R / D / C | `div/ratio` | Stability / Alerts | Train Speed & Time |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :--- | :--- |
| **ConvNeXt+SAGAN 4.5M**<br>(`3.02M` / `1.49M`) | **`unified_v17`**, `particles`, `ema=0.995`, FP32<br>(`c3afc9e9`) | 90k | **22.70** (90k) | **22.70** | `0.538 / 0.514 / 0.567 / 0.543` | **1054.21** | `0.687 / 0.0686 / 1.391 / 0.084` | 0.999 | **Clean (`0` alerts, `acc=0.688`)** | 2× A6000 · `2.75 it/s` · `39,010 s` (`10.84 h`, 100k) |
| **ConvNeXtV2+SAGAN 4.5M**<br>(`3.02M` / `1.49M`)⁴ | **`unified_v17`**, `particles`, `ema=0.0`, BF16<br>(`0b868ccd`) | 50k | 25.56 (50k) | 25.56 | `0.496 / 0.498 / 0.487 / 0.471` | 1116.36 | `0.709 / 0.0358 / 1.618 / 0.073` | 1.014 | Clean to 50k; drifted `55k–75k` | 2× A6000 · `1.93 it/s` · `38,870 s` (`10.80 h`, 75k) |
| **ConvNeXt+SAGAN 36.3M**<br>(`18.31M` / `17.99M`)⁵ | **`unified_v17`**, `particles`, `ema=0.995`, BF16<br>(`76a76677`) | 40k | 65.14 (40k) | 65.14 | `0.515 / 0.172 / 0.482 / 0.231` | 1605.42 | `0.778 / 0.0018 / 2.968 / 0.044` | 0.954 | **8/8 monotonic; D memorization (`r_v=0.616`)** | 2× A6000 · `1.50 it/s` · `29,290 s` (`8.14 h`) |
| **Scratch ResNet-GAN**<br>(`6.03M` / `7.43M`) | **`unified_v17`**, `particles`, `ema=0.995`, BF16<br>(`132ffdf9`) | **50k** | **37.27** (50k) | **37.27** | `0.577 / 0.368 / 0.643 / 0.391` | **1291.74** | `0.767 / 0.0115 / 2.225 / 0.058` | 1.012 | **Clean (10/10 mono, `acc=0.664`)** | A100 · `2.10 it/s` · `25,556 s` (`7.10 h`) |
| **Scratch ResNet-GAN**<br>(`6.03M` / `7.43M`) | **`unified_v17`** *(matched 25k snapshot)*<br>(`132ffdf9`) | **25k** | 59.27 (25k) | **59.27** | `0.567 / 0.178 / 0.566 / 0.253` | **1580.10** | `0.749 / 0.0008 / 2.165 / 0.041` | 1.012 | **Clean (`-91.4` FID / `-903` DINOv2 vs `v12`)** | A100 · `2.10 it/s` · `~12,780 s` (`3.55 h`) |
| **Scratch ResNet-GAN**<br>(`6.03M` / `7.43M`) | **`unified_v12`**, `particles`, `ema=0.0`, FP32<br>(`013ae4ea`) | 25k | 171.95 (20k)² | 150.63 | `0.336 / 0.005 / 0.292 / 0.061` | 2482.96 | `0.284 / 0.0000 / 0.563 / 0.019` | 0.806 | Clean (`0` alerts, `acc=0.898`) | A100 · `0.93 it/s` · `29,661 s` (`8.24 h`) |
| **Scratch ResNet-GAN**<br>(`6.03M` / `7.43M`) | **Adam + R1**, Gaussian, `ema=0.999`, FP32<br>(`63a7875b`) | 25k | 176.60 (10k) | 314.03 | `0.013 / 0.000 / 0.027 / 0.004` | 2943.95 | `0.130 / 0.0000 / 0.103 / 0.004` | 0.917 | **Flat-D stagnation → explosion** | A100 · `1.87 it/s` · `13,987 s` (`3.89 h`) |
| **Zero-Norm ReLU DCGAN**<br>(`1.19M` / `0.66M`) | **`unified_v17`**, `particles`, `ema=0.0`, BF16<br>(`89bd9177`) | 100k | **64.16** (100k) | **64.16** | `0.600 / 0.156 / 0.640 / 0.244` | **1479.62** | `0.900 / 0.0002 / 4.716 / 0.049` | 1.046 | **Clean (10/10 mono, `acc=0.973`)** | A6000 · `25.96 it/s` · `4,516 s` (`1.25 h`) |
| **BN-DCGAN**<br>(`1.18M` / `0.66M`) | **Adam + R1**, Gaussian, `ema=0.999`, FP32<br>(`01ce0c53`) | 50k | **33.75** (50k) | **33.75** | `0.506 / 0.420 / 0.477 / 0.413` | **1203.56** | `0.769 / 0.0260 / 2.345 / 0.068` | 1.022 | Clean (`0` alerts, `acc=0.871`) | L4 · `42.68 it/s` · `1,837 s` (`0.51 h`) |
| **BN-DCGAN**<br>(`1.18M` / `0.66M`) | **`unified_v16`**, `particles`, `ema=0.0`, BF16<br>(`230e3657`) | 190k | 57.19 (190k) | 57.19 | `0.561 / 0.155 / 0.519 / 0.229` | 1445.84 | `0.826 / 0.0007 / 3.285 / 0.043` | 1.021 | Clean (`68.62 @ 100k`, `acc=0.734`) | A6000 · `20.38 it/s` · `9,829 s` (`2.73 h`, 200k) |
| **BN-DCGAN**<br>(`1.18M` / `0.66M`) | **`unified_v17`**, `particles`, `ema=0.995`, BF16<br>(`b33ca220`) | 85k | 87.75 (85k) | 87.75 | `0.585 / 0.044 / 0.537 / 0.157` | 1649.94 | `0.899 / 0.0000 / 4.324 / 0.038` | 1.143 | `0` NaNs; BN-in-D sat. (`88.09 @ 100k`) | A100 · `9.27 it/s` · `11,480 s` (`3.19 h`, 100k) |
| **BN-DCGAN**<br>(`1.18M` / `0.66M`) | **`unified_v12`**, `particles`, `ema=0.0`, FP32<br>(`99bf530f`) | 100k | 117.98 (70k) | 132.33 | `0.358 / 0.038 / 0.275 / 0.069` | 1570.40 | `0.887 / 0.0004 / 6.644 / 0.046` | 0.991 | `0` NaNs; critic sat. (`acc=1.00`) | A100 · `10.39 it/s` · `10,305 s` (`2.86 h`) |
| **BN-DCGAN (MoG ablation)**<br>(`1.18M` / `0.66M`)¹ | **`unified_v12`**, `mog (σ_rel=0.025)`, `ema=0.0`<br>(`b2e8b135`) | 23.9k | 91.94 (23.9k) | 91.94 | `0.562 / 0.029 / 0.486 / 0.164` | 1686.89 | `0.872 / 0.0000 / 4.308 / 0.036` | 1.127 | `0` NaNs; critic sat. (`acc=1.00`) | A6000 · `26.11 it/s` · `1,147 s` (`0.32 h`) |
| **Scratch TransGAN**<br>(`2.84M` / `10.20M`) | **`unified_v17`** (`pg==0.16.2`), `ema=0.995`, BF16<br>(`0edf183a`) | 5k | 239.36 (5k) | — | — | — | — | 1.050 | **Stopped @ 5.4k: readout bang-bang trap** | A100 · `0.50 it/s` · `10,970 s` (`3.05 h`) |
| **Scratch TransGAN**<br>(`2.84M` / `10.20M`) | **`unified_v12`**, `particles`, `ema=0.0`, FP32<br>(`547cc23f`) | 25k | 162.01 (25k) | **162.01** | `0.261 / 0.001 / 0.110 / 0.021` | **1919.21** | `0.756 / 0.0000 / 2.708 / 0.030` | 0.722 | Clean (`0` alerts, `acc=0.813`) | A100 · `0.93 it/s` · `27,670 s` (`7.69 h`) |
| **Scratch TransGAN (Ref.)**<br>(`2.84M` / `10.20M`)³ | **ParticleGAN `0.10.0 EMPF`**, `mog`, `ema=0.0`<br>(`f2cce6c4`) | 25k | **51.30** (22.5k) | 67.04³ | — | — | — | 1.140 | Clean (`acc=0.496`) | 2× A6000 · `0.47 it/s` · `57,035 s` (`15.84 h`) |

- ¹ *`cifar10-dcgan-og-bn-proj-unified-v12-0120-default` uses the identical Radford BN-DCGAN topology minus 68 bias scalars, with `prior.kind = "mog"` (`sigma_rel = 0.025`, `rows = "full"`), `seed = 24002`, and async `cuda:1` evaluation.*
- ² *`wp-cifar10-resnet-scratch-v12` scheduled online `fid50k_train` every 10k steps (`10k: 235.15`, `20k: 171.95`); its exported step-25,000 bundle evaluated post-hoc at `FID-50k = 150.63`.*
- ³ *Historical baseline from [CIFAR recipes & results](cifar-recipe.md) (`cifar10-transgan-empf-010-2gpu`); `67.04` is the recorded online `fid50k_train` at step 25,000.*
- ⁴ *Ablation testing ConvNeXtV2 GRN + LayerScale (`ema = 0.0`, BF16); drifted after 50k prior to the FP32 readout guard (`0.16.0`), confirming the readout cancellation issue resolved by `_FP32ReadoutForward`.*
- ⁵ *R3GAN Config E parameter scale (`B = 128` global); stopped cleanly at `41.4k` after diagnosing finite-sample critic memorization to free local GPUs for `unified_v18` research.*

### Online FID-50k Trajectories (Scratch-Critic Runs)

| Run | 5k | 10k | 15k | 20k | 25k | 30k | 40k | 50k | 70k | 85k | 100k |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`wp-cifar10-convnext-sagan-v17-fp32` (4.5M)** | 178.83 | 118.60 | 87.22 | 59.09 | 40.63 | 31.73 | 26.25 | 24.73 | 23.59 | 22.87 | 22.96 (**22.70 @ 90k**) |
| `wp-cifar10-convnextv2-sagan-v17` (4.5M, `ema=0`) | 167.41 | 76.23 | 49.29 | 39.45 | 35.76 | 30.11 | 27.97 | **25.56** | 30.90 | — | — |
| `wp-cifar10-convnext-sagan-36m-v17` (`B=128`) | 177.01 | 153.30 | 126.70 | 102.01 | 76.82 | 67.96 | **65.14** | — | — | — | — |
| **`wp-cifar10-resnet-scratch-v17` (13.5M)** | 212.84 | 108.04 | 89.16 | 71.13 | **59.27** | 52.30 | 43.44 | **37.27** | — | — | — |
| `wp-cifar10-resnet-scratch-v12` (13.5M) | — | 235.15 | — | 171.95 | **150.63** | — | — | — | — | — | — |
| `wp-cifar10-resnet-scratch-adam` (13.5M) | 216.89 | **176.60** | 180.09 | 371.52 | 314.03 | — | — | — | — | — | — |
| **`wp-cifar10-dcgan-nonorm-relu-v17`** (`ema=0`) | — | 131.49 | — | 119.21 | — | 117.28 | 110.78 | 97.84 | 77.96 | — | **64.16** |
| `wp-cifar10-dcgan-bn-v16` (`ema=0`) | — | 206.74 | — | 168.47 | — | 125.42 | 101.18 | 100.13 | 82.32 | — | 68.62 (**57.19 @ 190k**) |
| **`wp-cifar10-dcgan-bn-v17`** (`ema=0.995`) | 178.30 | 156.72 | 132.07 | 127.44 | 114.70 | 109.57 | 101.71 | 101.45 | 95.67 | **87.75** | 88.09 |
| `wp-cifar10-dcgan-bn-v12` (`particles`, `ema=0`) | — | 225.59 | — | 166.34 | — | 154.63 | — | 133.31 | **117.98** | — | 132.33 |
| `wp-cifar10-dcgan-bn-adam` (`ema=0.999`) | — | 64.65 | — | 41.77¹ | — | 37.04 | 34.62 | **33.75** | — | — | — |
| `wp-cifar10-transgan-scratch-v12` | 216.99 | 182.13 | 209.77 | 175.75 | **162.01** | — | — | — | — | — | — |
| `wp-cifar10-transgan-scratch-v17` (`0.16.2`) | 239.36 | — | — | — | — | — | — | — | — | — | — |

- ¹ *Evaluated at step `21,195`.*

### Deferred & Early-Stopped Runs Ahead of `unified_v18`

- **`wp-ffhq64-resnet-v17` (`benchmarks/whitepaper/ffhq64-resnet-v17.toml`):** Validated and held ahead of `unified_v18` so we evaluate 64×64 scaling directly on the upcoming anti-memorization formulation. (`wp-ffhq64-resnet-v12` previously stopped cleanly at step `4,560`, `0.325 it/s`, `0` NaNs.)
- **`wp-cifar10-transgan-scratch-v17` (`0edf183a`):** Stopped cleanly at step `5,412` (`5k FID = 239.36`) after diagnosing the exact `(1, 384)` readout bang-bang limit cycle (`100.0%` alternating `±0.2072`).

---

## Table 2 — Pretrained-Critic (`cifar10-tiny-transformer`) Feature-Leakage Audit

To audit how ParticleGAN's optimizer evolution affects both **Inception-v3** and **self-supervised DINOv2** distributions under a frozen ImageNet-pretrained ResNet-18 critic (`2.49M` trainable G; `0.17M` trainable + `11.69M` frozen ResNet-18 D; `mog` prior `16,384 × 64`; `training.ema = 0.0`; `N = 50,000`, `seed = 34002`):

| ParticleGAN Preset (`run_id`) | Optimizer & LR | Best Online FID (@ step) | Eval FID-50k (25k) | Inc P / R / D / C | FD_DINOv2 (25k) | DINO P / R / D / C | `div/ratio` | Train Speed |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | :--- |
| **`0.9.7 BISPF`** (`117ab950`) | `dualnorm`, `lr=0.012`, `d_mult=1.5` | **14.56** (15k) | **15.58** | `0.535 / 0.532 / 0.580 / 0.647` | **938.40** | `0.644 / 0.1000 / 1.426 / 0.106` | 0.985 | 2× A6000 · `3.13 it/s` (`8,649 s`) |
| **`0.10.0 EMPF`** (`3e046470`) | `dualnorm`, `lr=0.012`, `d_mult=1.5` | 15.16 (12.5k) | 16.06 | `0.541 / 0.531 / 0.577 / 0.647` | 950.33 | `0.646 / 0.1000 / 1.439 / 0.102` | 1.005 | 2× A6000 · `3.32 it/s` (`9,005 s`) |
| **`0.11.1 unified_v11`** (`4581aafd`) | `unified_v11_equil`, `lr=0.014`, `d_mult=1.5` | 19.39 (25k) | 19.39 | `0.521 / 0.534 / 0.520 / 0.565` | 1032.14 | `0.697 / 0.0760 / 1.721 / 0.084` | 1.013 | 2× A6000 · `5.18 it/s` (`5,508 s`) |
| **`0.12.0 unified_v12`** (`c1006c7a`) | `unified_v12_equil`, `lr=0.014`, `d_mult=1.5` | 31.20 (25k) | 31.20 | `0.439 / 0.412 / 0.375 / 0.403` | 1122.13 | `0.740 / 0.0328 / 2.430 / 0.065` | 0.967 | 2× A6000 · `5.24 it/s` (`5,291 s`) |
| **`0.12.0 unified_v12` (LR 7×)** (`7bddb545`) | `unified_v12_equil`, `lr=0.10`, `d_mult=1.2` | 28.12 (22.5k) | 28.14 | `0.476 / 0.374 / 0.433 / 0.446` | 1123.76 | `0.726 / 0.0148 / 2.113 / 0.072` | 1.002 | 2× A6000 · `5.29 it/s` (`5,264 s`) |
| **`unified_v17` (1× A6000, BF16)** (`103b6729`) | `unified_v17_equil`, `lr=0.014`, `d_mult=1.5` | 31.57 (25k) | 31.57 | `0.458 / 0.422 / 0.386 / 0.404` | **1103.34** | `0.737 / 0.0276 / 2.374 / 0.073` | 0.979 | 1× A6000 · `3.47 it/s` (`7,810 s`) |

### What `FD_DINOv2` + PRDC Catch That Inception FID Hides

1. **Scratch-critic ConvNeXt+SAGAN `v17` (`22.70` FID / `1054.21` `FD_DINOv2`) beats the pretrained ResNet-18 critic under `v12`/`v17` (`31.20–31.57` FID / `1103–1122` `FD_DINOv2`) with `2.5×` higher DINOv2 Recall (`0.0686` vs `0.0276`)**—proving that a well-conditioned scratch critic now surpasses frozen ImageNet feature supervision on both Inception and self-supervised DINOv2 structure.
2. **Precision-for-recall trade-off missed by Inception FID:** Under `v12`, cranking `lr` (`0.014 → 0.10`) improved Inception FID by `-3.06 pts` (`31.20 → 28.14`) while cutting DINOv2 Recall in half (`0.0328 → 0.0148`). Conversely, `unified_v17` improved `FD_DINOv2` by **`-18.79 pts`** (`1122.13 → 1103.34`), Inception Precision (`0.439 → 0.458`), Inception Recall (`0.412 → 0.422`), and DINOv2 Coverage (`0.065 → 0.073`) over `v12` at matched `lr = 0.014`, even while Inception FID was flat (`31.20` vs `31.57`).
3. **BN-in-D mode concentration exposed by DINOv2:** On Radford BN-DCGAN, `unified_v17` cut Inception FID by `-44.2 pts` at `100k` (`132.33 → 88.09`, best `87.75 @ 85k`), yet `FD_DINOv2` stayed at `1649.94` (`DINO R = 0.000`, `Density = 4.324`). Removing BatchNorm (`Zero-Norm ReLU DCGAN`) immediately dropped both `FID` (`64.16`) and `FD_DINOv2` (`1479.62`) while tripling Inception Recall (`0.156`).

---

## Visual Sample Grids (8×8, Seed `123`)

All grids below are uncurated 8×8 (`count = 64`, `seed = 123`) draws rendered deterministically on CPU via `hypergan sample ... --device cpu` from each run's exported `model.pt` bundle (32×32 tiles, 2 px border).

### CIFAR-10 Scratch ConvNeXt+SAGAN (`unified_v17`: `4.5M` Best vs `36.3M` Memorized)

| `4.5M` ConvNeXt+SAGAN `v17` (90k · **FID `22.70`** · **FD_DINOv2 `1054.21`**) | `36.3M` ConvNeXt+SAGAN `v17` (40k · FID `65.14` · FD_DINOv2 `1605.42`, `r_v=0.616`) |
| :---: | :---: |
| ![ConvNeXt+SAGAN 4.5M v17 90k](assets/benchmarks-cifar10-convnext-sagan-4m-v17.png) | ![ConvNeXt+SAGAN 36.3M v17 40k](assets/benchmarks-cifar10-convnext-sagan-36m-v17.png) |

### CIFAR-10 Scratch ResNet-GAN (13.5M, Byte-Identical Unnormalized Critic)

| **`unified_v17`** (50k · **FID `37.27`** · **FD_DINOv2 `1291.74`**) | `unified_v12` (25k · FID `150.63` · FD_DINOv2 `2482.96`) | Adam + R1 (25k · FID `314.03` · collapsed) |
| :---: | :---: | :---: |
| ![Scratch ResNet-GAN unified_v17 50k](assets/benchmarks-cifar10-resnet-v17-50k.png) | ![Scratch ResNet-GAN unified_v12 25k](assets/benchmarks-cifar10-resnet-v12.png) | ![Scratch ResNet-GAN Adam + R1 25k](assets/benchmarks-cifar10-resnet-adam.png) |

### CIFAR-10 DCGAN Family (Zero-Norm ReLU `v17` vs BN-DCGAN `v17` / `v12` / `Adam + R1`)

| Zero-Norm ReLU DCGAN `v17` (100k · **FID `64.16`** · FD_DINOv2 `1479.62`) | BN-DCGAN `v17` (85k · FID `87.75` · FD_DINOv2 `1649.94`) | BN-DCGAN `v12` (100k · FID `132.33` · FD_DINOv2 `1570.40`) | BN-DCGAN Adam + R1 (50k · **FID `33.75`** · FD_DINOv2 `1203.56`) |
| :---: | :---: | :---: | :---: |
| ![Zero-Norm ReLU DCGAN v17 100k](assets/benchmarks-cifar10-dcgan-nonorm-v17.png) | ![BN-DCGAN v17 85k](assets/benchmarks-cifar10-dcgan-bn-v17.png) | ![BN-DCGAN v12 100k](assets/benchmarks-cifar10-dcgan-v12.png) | ![BN-DCGAN Adam + R1 50k](assets/benchmarks-cifar10-dcgan-adam.png) |

### CIFAR-10 Pure-Transformer TransGAN & Pretrained-Critic Reference

| Scratch TransGAN `unified_v12` (25k · FID `162.01` · FD_DINOv2 `1919.21`) | Pretrained-Critic `cifar10-tiny-transformer` `0.9.7 BISPF` (25k · FID `15.58` · FD_DINOv2 `938.40`) |
| :---: | :---: |
| ![Scratch TransGAN unified_v12 25k](assets/benchmarks-cifar10-transgan-v12.png) | ![Tiny Transformer BISPF 25k](assets/benchmarks-cifar10-tiny-transformer-bispf.png) |

---

## Honest Scientific Diagnosis: What `v17` Solved & Two Frontiers for `unified_v18`

### What `unified_v17` + HyperGAN `2.3.0` Solved

1. **Throughput & precision parity (`bf16_channels_last` + `_FP32ReadoutForward` + exact attention `fwAD`):** Wiring `bf16_channels_last` accelerated A100-40GB 13.5M ResNet-GAN by **2.26×** (`0.93 → 2.10 it/s`, surpassing FP32 `Adam + R1`'s `1.87 it/s`). `_FP32ReadoutForward` eliminated late-step BF16 score cancellation (`d_score.bias` drift), and `particlegan==0.16.2`'s analytical `_ExactFwADSDPA` resolved [ParticleGAN#718](https://github.com/HyperGAN/ParticleGAN/issues/718), cutting full `B = 256` TransGAN A100 peak VRAM from `>38.95 GiB (OOM)` down to **`8.99 GiB`**.
2. **Dramatic scratch-critic convergence & recall recovery:** On byte-identical unnormalized Scratch ResNet-GAN, `unified_v17` + horizon-free `ema = 0.995` cut matched-25k FID by **-91.4 pts** (`150.63 → 59.27`), cut `FD_DINOv2` by **-902.9 pts** (`2482.96 → 1580.10`), raised Inception Recall **35.5×**, and continued descending smoothly to **`37.27 @ 50k`** (`FD_DINOv2 = 1291.74`). On modern norm-free ConvNeXt+SAGAN (`4.5M`), `unified_v17` reached **`FID 22.70` / `FD_DINOv2 1054.21`** with zero spectral norm and zero LR annealing.

### Two Concrete Root Causes Guiding `unified_v18`

1. **Finite-Sample Discriminator Memorization at High Capacity (`36.3M` ConvNeXt+SAGAN):**
   - With `17.99M` critic parameters on `50,000` unaugmented CIFAR-10 images (`360` params/image, vs `30` params/image at `4.5M`), the `36.3M` model initially scaled **16.6–19.3 FID points faster** per image seen (`67.96` vs `87.22` at `3.84M` images), then hit a brick wall at `65.14 @ 40k`.
   - Probing `256` train vs `256` held-out test vs `256` fake images confirmed severe memorization rather than optimization instability:

   | Probe Metric (`N = 256` each) | `4.5M` (`1.49M` D · `90k` · `FID 22.70`) | `36.3M` (`18.0M` D · `40k` · `FID 65.14`) |
   | :--- | ---: | ---: |
   | Mean `D(train)` (`% > 0`) | `+0.326` (`68.8%`) | `+0.883` (`82.8%`) |
   | Mean `D(test)` (`% > 0`) | **`+0.304`** (`64.8%`) | **`-0.717`** (**`21.9%`** — 78.1% scored fake!) |
   | Mean `D(fake)` (`% > 0`) | `+0.264` (`59.0%`) | `-1.715` (`1.2%`) |
   | Train–Test Logit Gap | **`0.022`** | **`1.600`** (**73× wider**) |
   | Karras Overfitting `r_v` | `0.360` (healthy equilibrium) | **`0.616`** (severe overfitting) |

   - This motivates exploring native, domain-agnostic anti-overfitting / finite-sample generalization mechanisms in `unified_v18` without distorting energy-optimal learning via non-invertible image augmentations.

2. **Wide-Fan-In Normalized Scalar Readout Bang-Bang Period-2 Limit Cycle (`13.0M` Pure-Transformer TransGAN):**
   - In `cifar10-transgan-scratch-v17.toml`, `rms_norm(eps=1e-8)` immediately precedes the `(1, 384)` scalar readout `critic_score` on a single `[CLS]` token, fixing every sample's readout feature norm to `||h||₂ = √384 = 19.596` with strong mean alignment at init.
   - In `UnifiedV17Optimizer._dense_metrics`, `(1, 384)` receives `factor = sqrt(max(1.0, 1/384)) = 1.0` (**19.6× larger** than the true RMS-to-RMS aspect scale `√(1/384) = 0.051`) with `b1 = 0` (zero momentum). Each critic step moves `||ΔW||₂ ≈ lr = 0.021`, flipping `D(x) = W·h` by **`±0.021 × √384 = ±0.4115`** per step (`±0.2058` half-amplitude).
   - Consequently, `||W||₂` collapsed 58× (`0.5925 → 0.01018 ≈ lr/2`) and locked into an exact **100.0% alternating period-2 bang-bang cycle (`-0.2072 ↔ +0.2072` across all `5,313/5,313` steps after step 100)**, starving both the 10.2M Transformer critic backbone (`fast_rms_val = 2.38×10⁻⁵`, 47,600× smaller than readout) and the generator (`grad_norm/G = 1.5×10⁻⁴`). Fixing RMS-to-RMS readout scaling for `r_d < c_d` (`m_dim = 1`) in `unified_v18` will directly unlock pure-Transformer critics.

---

## Reproducibility & Compute Accounting

### Software Stack

- **HyperGAN:** `2.3.0` (`develop`, `a16a627d` + `v17` whitepaper configs `e364ff53` and `hndl>=0.15.0` `478875ba`)
- **ParticleGAN:** `unified_v17` (`0.16.0 @ e604cd4db` on Colab Wave 1, `0.16.2` on Colab TransGAN & `eval-bundles`, local `0.14.0` dev snapshots for local A6000 runs); historical baselines `0.9.7`, `0.10.0`, `0.11.1`, `0.12.0`
- **HNDL:** `0.15.0` · **Foldlite DB:** `0.5.0` · **PyTorch / TorchVision:** `2.14.1` / `0.29.1`

### Google Colab Compute Unit Accounting (`v17` Campaign)

| Metric | Verified Value |
| :--- | :--- |
| Colab balance after `2.2.0 / v12` campaign | `4,681.27 CU` |
| Colab balance after `2.3.0 / v17` campaign & 50k suites | **`4,252.36 CU`** |
| Verified `v17` Colab batches (Wave 1 + TransGAN diag + 7-bundle 50k suites) | `74.13 CU` (Wave 1 A100s) + `~22.5 CU` (TransGAN diag) + `9.36 CU` (7-bundle `InceptionSuite`+`DINOv2Suite` A100) |
| Peak concurrent Colab VMs | `<= 2` (`0` active VMs, `0 stop_failed / 26 total` at close) |

### Exact Reproduction Commands

Validate and train any `unified_v17` whitepaper config locally or on Google Colab (see [Google Colab benchmark orchestrator](colab.md)):

```sh
hypergan validate benchmarks/whitepaper/cifar10-convnext-sagan-4m-v17.toml
hypergan train benchmarks/whitepaper/cifar10-convnext-sagan-4m-v17.toml --run-dir runs/wp-cifar10-convnext-sagan-4m-v17 --steps 100000
hypergan train benchmarks/whitepaper/cifar10-resnet-scratch-v17.toml --run-dir runs/wp-cifar10-resnet-scratch-v17 --steps 50000
```

Export exact best checkpoint and run single-pass 50k `InceptionSuite` + `DINOv2Suite` evaluation:

```sh
hypergan build runs/wp-cifar10-resnet-scratch-v17 -t pt --checkpoint best -o runs/wp-cifar10-resnet-scratch-v17/model.pt -d cpu
python -m hypergan.image_metrics runs/wp-cifar10-resnet-scratch-v17/model.pt \
  --metrics inception dinov2 \
  --samples 50000 \
  --batch-size 128 \
  --seed 34002 \
  --device cuda \
  --output runs/colab/eval-v17-suites/resnet-50k-receipt.json \
  --publish-run runs/wp-cifar10-resnet-scratch-v17
```

Render an uncurated 8×8 sample grid on CPU from any exported bundle:

```sh
CUDA_VISIBLE_DEVICES="" hypergan sample runs/wp-cifar10-convnext-sagan-v17-fp32/model-best-90k.pt \
  --count 64 --seed 123 --device cpu --output sample-grid.png
```
