# HyperGAN Whitepaper Reproducible Benchmark Suite

This directory contains **24 self-contained, pure declarative `hypergan-model/1` + native HNDL** benchmark configurations covering:
- The **8 original paired `unified_v12` vs `Adam + R1`** configs across 4 architectures (Radford BN-DCGAN, Scratch ResNet-GAN, Scratch Pure-Transformer TransGAN, and FFHQ-64 ResNet-GAN),
- The **7 `unified_v17` (`ParticleGAN >= 0.16.0` / `e604cd4db+`) configs**, pairing byte-identical G & D HNDL graphs against `unified_v12` and `Adam + R1`, plus our zero-normalization plain-ReLU DCGAN and scaled gauge-free ConvNeXt + SAGAN architectures (`4.5M` and `36.3M` R3GAN Config E scale),
- The **5 `unified_v18` (`ParticleGAN @ 3e981891d+`, Law 2.4 ETC + Law 4.1 spatial critic capacity control) configs** (`cifar10-dcgan-bn-v18.toml`, `cifar10-dcgan-nonorm-relu-v18.toml`, `cifar10-convnext-sagan-36m-v18.toml`, `cifar10-convnext-sagan-36m-nonorm-v18.toml`, and the knob-driven `cifar10-pure-transformer-nonorm-v18.toml`), with zero overrides,
- The **2 `unified_v19` (`ParticleGAN >= 0.17.0`, Five-Laws core: anti-windup Law 2.4 ETC + shared-statistic BN eval observability + Law 4.1 + Law 5 single-backward) configs** (`cifar10-dcgan-bn-v19.toml`, `cifar10-dcgan-nonorm-relu-v19.toml`), byte-identical to their `v18`/`v17`/`v12` counterparts with zero overrides, and
- The **2 `unified_v20` (`ParticleGAN >= 0.18.0`) DCGAN configs** (`cifar10-dcgan-bn-v20.toml`, `cifar10-dcgan-nonorm-relu-v20.toml`), byte-identical to their `v19` counterparts with zero overrides.

All generators and discriminators are pure declarative HNDL graphs (`factory = "hndl"`) with **no custom PyTorch `nn.Module` shortcuts, no pretrained backbones, no ADA, no spectral normalization, and no learning-rate annealing** (`lr_floor = 1.0`, `network_lr_floor = 1.0`). (Note: all three paired TransGAN configs include identical fixed, non-adaptive in-graph `diff_augment(transforms="translation,cutout,color")` in the discriminator.)

---

## Benchmark Matrix

| # | Config | Dataset | Resolution | Architecture | Formulation | Generator Params | Critic Params | Total Params |
|:-:|:---|:---|:---:|:---|:---|---:|---:|---:|
| 1 | [`cifar10-dcgan-bn-v12.toml`](cifar10-dcgan-bn-v12.toml) | CIFAR-10 | 32×32 | Radford (2015) BN-DCGAN | ParticleGAN `unified_v12` (zero overrides) | 1,183,619 | 663,361 | 1,846,980 |
| 2 | [`cifar10-dcgan-bn-v17.toml`](cifar10-dcgan-bn-v17.toml) | CIFAR-10 | 32×32 | Radford (2015) BN-DCGAN | ParticleGAN `unified_v17` (zero overrides, `ema=0.995`) | 1,183,619 | 663,361 | 1,846,980 |
| 3 | [`cifar10-dcgan-bn-v18.toml`](cifar10-dcgan-bn-v18.toml) | CIFAR-10 | 32×32 | Radford (2015) BN-DCGAN | ParticleGAN `unified_v18` (zero overrides, Law 2.4 ETC + Law 4.1, `ema=0.995`) | 1,183,619 | 663,361 | 1,846,980 |
| 4 | [`cifar10-dcgan-bn-v19.toml`](cifar10-dcgan-bn-v19.toml) | CIFAR-10 | 32×32 | Radford (2015) BN-DCGAN | ParticleGAN `unified_v19` (zero overrides, Five-Laws core + BN-eval observability + Law 5, `ema=0.995`) | 1,183,619 | 663,361 | 1,846,980 |
| 5 | [`cifar10-dcgan-bn-v20.toml`](cifar10-dcgan-bn-v20.toml) | CIFAR-10 | 32×32 | Radford (2015) BN-DCGAN | ParticleGAN `unified_v20` (zero overrides, `ema=0.995`) | 1,183,619 | 663,361 | 1,846,980 |
| 6 | [`cifar10-dcgan-bn-adam.toml`](cifar10-dcgan-bn-adam.toml) | CIFAR-10 | 32×32 | Radford (2015) BN-DCGAN | Non-saturating + R1 (`γ=1.0`) + Adam (`2e-4`, `β=(0.5, 0.999)`) | 1,183,619 | 663,361 | 1,846,980 |
| 7 | [`cifar10-dcgan-nonorm-relu-v17.toml`](cifar10-dcgan-nonorm-relu-v17.toml) | CIFAR-10 | 32×32 | Zero-Norm Plain-ReLU DCGAN | ParticleGAN `unified_v17` (zero overrides, `ema=0.0`) | 1,187,011 | 662,977 | 1,849,988 |
| 8 | [`cifar10-dcgan-nonorm-relu-v18.toml`](cifar10-dcgan-nonorm-relu-v18.toml) | CIFAR-10 | 32×32 | Zero-Norm Plain-ReLU DCGAN | ParticleGAN `unified_v18` (zero overrides, Law 2.4 ETC + Law 4.1, `ema=0.0`) | 1,187,011 | 662,977 | 1,849,988 |
| 9 | [`cifar10-dcgan-nonorm-relu-v19.toml`](cifar10-dcgan-nonorm-relu-v19.toml) | CIFAR-10 | 32×32 | Zero-Norm Plain-ReLU DCGAN | ParticleGAN `unified_v19` (zero overrides, Five-Laws core + Law 5, `ema=0.0`) | 1,187,011 | 662,977 | 1,849,988 |
| 10 | [`cifar10-dcgan-nonorm-relu-v20.toml`](cifar10-dcgan-nonorm-relu-v20.toml) | CIFAR-10 | 32×32 | Zero-Norm Plain-ReLU DCGAN | ParticleGAN `unified_v20` (zero overrides, `ema=0.0`) | 1,187,011 | 662,977 | 1,849,988 |
| 11 | [`cifar10-resnet-scratch-v12.toml`](cifar10-resnet-scratch-v12.toml) | CIFAR-10 | 32×32 | Scratch ResNet-GAN (GN+SiLU G / unnorm SiLU+AvgPool D) | ParticleGAN `unified_v12` (zero overrides) | 6,028,675 | 7,428,993 | 13,457,668 |
| 12 | [`cifar10-resnet-scratch-v17.toml`](cifar10-resnet-scratch-v17.toml) | CIFAR-10 | 32×32 | Scratch ResNet-GAN (identical G & D) | ParticleGAN `unified_v17` (zero overrides, `ema=0.995`) | 6,028,675 | 7,428,993 | 13,457,668 |
| 13 | [`cifar10-resnet-scratch-adam.toml`](cifar10-resnet-scratch-adam.toml) | CIFAR-10 | 32×32 | Scratch ResNet-GAN (identical G & D) | Non-saturating + R1 (`γ=1.0`) + Adam (`2e-4`, `β=(0.0, 0.999)`) | 6,028,675 | 7,428,993 | 13,457,668 |
| 14 | [`cifar10-transgan-scratch-v12.toml`](cifar10-transgan-scratch-v12.toml) | CIFAR-10 | 32×32 | Pure Transformer TransGAN (G & D) | ParticleGAN `unified_v12` (zero overrides) | 2,836,747 | 10,200,025 | 13,036,772 |
| 15 | [`cifar10-transgan-scratch-v17.toml`](cifar10-transgan-scratch-v17.toml) | CIFAR-10 | 32×32 | Pure Transformer TransGAN (identical G & D) | ParticleGAN `unified_v17` (zero overrides, `ema=0.995`) | 2,836,747 | 10,200,025 | 13,036,772 |
| 16 | [`cifar10-transgan-scratch-adam.toml`](cifar10-transgan-scratch-adam.toml) | CIFAR-10 | 32×32 | Pure Transformer TransGAN (identical G & D) | Non-saturating + R1 (`γ=1.0`) + Adam (`2e-4`, `β=(0.0, 0.999)`) | 2,836,747 | 10,200,025 | 13,036,772 |
| 17 | [`cifar10-convnext-sagan-4m-v17.toml`](cifar10-convnext-sagan-4m-v17.toml) | CIFAR-10 | 32×32 | Gauge-Free Deep ConvNeXt + SAGAN (4.5M) | ParticleGAN `unified_v17` (FP32-TF32, `ema=0.995`) | 3,017,733 | 1,494,330 | 4,512,063 |
| 18 | [`cifar10-convnext-sagan-36m-v17.toml`](cifar10-convnext-sagan-36m-v17.toml) | CIFAR-10 | 32×32 | Gauge-Free Deep ConvNeXt + SAGAN (36.3M, R3GAN Config E scale) | ParticleGAN `unified_v17` (`bf16_channels_last`, exact `fwAD`, `ema=0.995`) | 18,308,197 | 17,992,898 | 36,301,095 |
| 19 | [`cifar10-convnext-sagan-36m-v18.toml`](cifar10-convnext-sagan-36m-v18.toml) | CIFAR-10 | 32×32 | Gauge-Free Deep ConvNeXt + SAGAN (36.3M, R3GAN Config E scale) | ParticleGAN `unified_v18` (Law 2.4 ETC + Law 4.1, `bf16_channels_last`, `ema=0.995`) | 18,308,197 | 17,992,898 | 36,301,095 |
| 20 | [`cifar10-convnext-sagan-36m-nonorm-v18.toml`](cifar10-convnext-sagan-36m-nonorm-v18.toml) | CIFAR-10 | 32×32 | Norm-Free & Scale-Free Deep ConvNeXt + SAGAN (36.3M) | ParticleGAN `unified_v18` (zero norm, zero layer-scale, `bf16_channels_last`, `ema=0.995`) | 18,308,197 | 17,992,898 | 36,301,095 |
| 21 | [`cifar10-pure-transformer-nonorm-v18.toml`](cifar10-pure-transformer-nonorm-v18.toml) | CIFAR-10 | 32×32 | Knob-Driven Pure Zero-Norm 2D-RoPE Transformer GAN (18.7M, zero conv/norm/DiffAug) | ParticleGAN `unified_v18` (`bf16_channels_last`, exact `fwAD`, `ema=0.995`) | 10,902,156 | 7,809,409 | 18,711,565 |
| 22 | [`ffhq64-resnet-v12.toml`](ffhq64-resnet-v12.toml) | FFHQ-64 | 64×64 | Scratch ResNet-GAN 64px (GN+SiLU G / unnorm SiLU+AvgPool D) | ParticleGAN `unified_v12` (zero overrides) | 6,220,227 | 7,841,345 | 14,061,572 |
| 23 | [`ffhq64-resnet-v17.toml`](ffhq64-resnet-v17.toml) | FFHQ-64 | 64×64 | Scratch ResNet-GAN 64px (identical G & D) | ParticleGAN `unified_v17` (zero overrides, `ema=0.995`) | 6,220,227 | 7,841,345 | 14,061,572 |
| 24 | [`ffhq64-resnet-adam.toml`](ffhq64-resnet-adam.toml) | FFHQ-64 | 64×64 | Scratch ResNet-GAN 64px (identical G & D) | Non-saturating + R1 (`γ=1.0`) + Adam (`2e-4`, `β=(0.0, 0.999)`) | 6,220,227 | 7,841,345 | 14,061,572 |

All configurations use `seed = 0`, `steps = 100000`, `batch_size = 256` (except `cifar10-convnext-sagan-36m-*.toml` and `cifar10-pure-transformer-nonorm-v18.toml` at `batch_size = 128`), and `device = "cuda"`. Every `*-v17.toml` run uses ParticleGAN `unified_v17` with zero recipe/optimizer overrides and zero LR annealing (`lr_floor = 1.0`, `network_lr_floor = 1.0`); setting `train.ema = 0.995` updates only the passive evaluation shadow (`ema_graph`, `ema_prior`) without altering training dynamics, matching `Adam + R1`'s `ema = 0.999` while retaining both raw and EMA weights in every checkpoint.

---

## Fairness & Formulation Contract

Every `*-v12.toml` and `*-adam.toml` pair uses **byte-identical Generator and Discriminator HNDL source graphs**, identical initialization policy (`deterministic_orthogonal` for DCGAN and ResNet pairs; HNDL `constructor` per-layer initialization for TransGAN), identical data pipeline, identical batch size, and identical evaluation protocol:

- **ParticleGAN `unified_v12` (`*-v12.toml`):**
  - Declares pinned `defaults = "particlegan:unified_v12"` with **zero `[recipe]`, `[penalty]`, or optimizer overrides**.
  - Uses ParticleGAN's native learnable particle prior (`kind = "particles"`, `num_particles = 16384`) and `[[losses]] type = "prior"`.
- **Honest Adam + R1 Baseline (`*-adam.toml`):**
  - Declares `defaults = "hypergan"` with explicit pure PyTorch Adam (`optimizer_family = "adam"`, `implementation = "torch_fused_adam"`), standard Goodfellow/Mescheder/StyleGAN2 non-saturating logistic loss (`loss = "non_saturating"`), pure Mescheder et al. (2018) R1 gradient penalty (`reg_arm = "a_r1r2"`, `reg_real_weight = 1.0`, `reg_fake_weight = 0.0`, `penalty = 1.0`, `lazy_k = 1`), isotropic Gaussian prior (`kind = "gaussian"`), and inference EMA (`ema = 0.999`).
  - Explicitly disables all ParticleGAN-specific interventions (`anchor_weight = 0.0`, `d_guard_ratio = 0.0`, `latent_damping_max_rate = 0.0`, `direct_particle_gain = false`, `input_noise_std = 0.0`, `output_noise_std = 0.0`).
  - Uses textbook literature hyperparameters (`lr = 0.0002`, `d_lr_mult = 1.0`, constant LR; `betas = [0.5, 0.999]` for Radford BN-DCGAN and `betas = [0.0, 0.999]` for ResNet-GAN and TransGAN).

---

## Dataset Preparation

### 1. CIFAR-10 (32×32, 50,000 train images)

```bash
hypergan download-data cifar10 --output ~/.hypergan/cache/cifar10
```

### 2. FFHQ-64 (64×64, 70,000 RGB faces — Primary 64px Benchmark)

FFHQ-64 is chosen as the primary 64×64 visual benchmark because it provides **70,000 aligned RGB faces** (supporting full unbiased `FID-50k` and `FD_DINOv2-50k` without wrapping and avoiding small-dataset discriminator memorization without ADA) via a fast, zero-auth-wall, SHA-256-pinned HuggingFace CDN archive (`877.7 MB`, SHA-256 `76af01fc2b10b6631e08713365c7ae2a9d8ee99a7a62ac834ade684a913094ff`):

```bash
python scripts/prepare_benchmark_dataset.py --dataset ffhq64
```

This writes verified 64×64 RGB PNGs and `dataset-manifest.json` to `~/.hypergan/cache/datasets/ffhq64`.

An optional compact 64×64 fallback (**Oxford Flowers-102**, 8,189 images from Oxford VGG, `344.9 MB`, SHA-256 `2d01ecc807db462958cfe3d92f57a8c252b4abd240eb955770201e45f783b246`, center-cropped and Lanczos-resized to 64×64 RGB PNGs) is also supported by the same script:

```bash
python scripts/prepare_benchmark_dataset.py --dataset flowers102
```

---

## Validation, Smoke Testing & Evaluation

Validate all configs structurally (CPU-only, Torch-free):

```bash
CUDA_VISIBLE_DEVICES="" hypergan validate benchmarks/whitepaper/cifar10-resnet-scratch-v12.toml
```

Run a 2-step CPU smoke test (zero GPU usage):

```bash
CUDA_VISIBLE_DEVICES="" hypergan train benchmarks/whitepaper/cifar10-resnet-scratch-v12.toml \
  --run-dir /tmp/smoke-resnet-v12 -d cpu -s train.batch_size=4 --stop-after-steps 2 --no-previews --no-server
```

### Publication Metric Suites (`InceptionSuite` & `DINOv2Suite`)

Each config runs `evaluations.fid50k_train` (`hypergan.image_metrics:InceptionFID`) every `10,000` steps, exports an EMA bundle (`model.pt`) on evaluation (`export_bundle = "on_eval"`), and declares live manual snapshot evaluators for both `evaluations.inception_suite` (`hypergan.image_metrics:InceptionSuite` -> `fid`, `precision`, `recall`, `density`, `coverage`) and `evaluations.dinov2_suite` (`hypergan.image_metrics:DINOv2Suite` -> `fd_dinov2`, `precision`, `recall`, `density`, `coverage`, pinned DINOv2 ViT-L/14 SHA-256 `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428`):

```bash
hypergan eval <run_dir> --metric inception_suite
hypergan eval <run_dir> --metric dinov2_suite
```

Exported `model.pt` EMA bundles can also be evaluated post-hoc via `python -m hypergan.image_metrics <model.pt>`.
