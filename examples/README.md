# HyperGAN Examples

This directory provides canonical, minimal, verified recipes and scripts for training models with HyperGAN 2.5.0. Browse the interactive gallery and packaged wheel recipes (`hypergan recipes`) in the [Examples documentation](https://hypergan.github.io/HyperGAN/examples/).

## Active Production Examples

| File | Description | Requirements | Typical Device |
|:---|:---|:---|:---:|
| [`gaussian-grid.toml`](gaussian-grid.toml) | 2D 100-mode Gaussian grid reference model | None (synthetic) | CPU (<1s) |
| [`paired-linear.toml`](paired-linear.toml) | 2D paired linear regression / conditional generation | None (synthetic) | CPU (<1s) |
| [`color-words.toml`](color-words.toml) | 1D discrete color-word vocabulary with multi-critic adversarial terms | None (synthetic) | CPU (<2s) |
| [`image-folder-dcgan.toml`](image-folder-dcgan.toml) | 128×128 DCGAN for custom image datasets with GroupNorm and alpha compositing | Local image folder | CPU / GPU |
| [`image-folder-tiny-transformer.toml`](image-folder-tiny-transformer.toml) | 128×128 Tiny Transformer generator with multi-scale ResNet-18 critic | Local image folder | GPU |
| [`image-folder-colorization.toml`](image-folder-colorization.toml) | 128×128 Conditional Colorizer (L → AB) with exact polytope luminance lock | Local image folder | GPU |
| [`cifar10-tiny-transformer.toml`](cifar10-tiny-transformer.toml) | 32×32 CIFAR-10 Tiny Transformer generator with frozen ResNet-18 feature critic ([FID by preset](../docs/cifar-recipe.md)) | `hypergan download-data cifar10` | GPU |
| [`cifar10-transgan.toml`](cifar10-transgan.toml) | 32×32 CIFAR-10 Pure Transformer TransGAN (scratch multi-scale transformer critic) | `hypergan download-data cifar10` | GPU |
| [`cifar-transgan-resnet18.toml`](cifar-transgan-resnet18.toml) | 32×32 CIFAR-10 TransGAN generator with frozen pretrained ResNet-18 feature critic and routing encoder | `hypergan download-data cifar10` | GPU |
| [`cifar-transgan-scratch.toml`](cifar-transgan-scratch.toml) | 32×32 CIFAR-10 Pure-Transformer TransGAN generator with scratch multi-scale TransGAN critic and routing encoder | `hypergan download-data cifar10` | GPU |
| [`text2img-flowers102-jev-siglip2-128.toml`](text2img-flowers102-jev-siglip2-128.toml) / [`text2img-flowers102-jev3way-centered-128.toml`](text2img-flowers102-jev3way-centered-128.toml) | 128×128 Text-to-Image ParticleGAN (`unified_v20`) with offline SigLIP2 text conditioning, Pure Zero-Norm GELU MoE Transformer `G`, and frozen `Jev-Vision-0.8B` + `D_pixel` hybrid critic ([guide](../docs/text-to-image-jev-siglip2.md)) | `scripts/prepare_text2img_xs.py` | GPU (48 GB) |
| [`cifar10-pure-nonorm-gelu-moe-icnr-2dwin-dinov3-128.toml`](cifar10-pure-nonorm-gelu-moe-icnr-2dwin-dinov3-128.toml) | 32×32 CIFAR-10 17.35M pure zero-norm GELU Shared+Token-MoE Transformer G (HNDL 0.18.0 ICNR + blur + 32×32 2D window) with 128×128 DINOv3 + Pixel ViT hybrid critic | `hypergan download-data cifar10` + DINOv3 cache | GPU |

## Packaged Wheel Recipes

Five recipes also ship inside the installed `hypergan` wheel (`src/hypergan/models/`) and can be trained directly by name without copying a TOML file (`hypergan recipes`): `gaussian-grid`, `image-folder-128`, `colorization-128`, `cifar10-tiny-transformer`, and `cifar10-transgan`.

## Directory Structure

- `networks/`: Modular, reusable HNDL architecture definitions (generators and critics).
- `execution/`: Execution profiles (`cpu-single.toml`, `cpu-replicated.toml`, `cuda-replicated-nccl.toml`).
- `api/config_first/`: Standalone Python API tutorials and execution demos.
- `archive/`: Historical research ablations and private dataset recipes maintained for numerical reproducibility.
