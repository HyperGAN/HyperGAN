# Text-to-Image ParticleGAN (`unified_v20`) with SigLIP2 & Jev-Vision-0.8B

An exploratory 128×128 text-to-image ParticleGAN (`unified_v20`) pipeline pairing:

- **Offline text conditioning (`G`):** `google/siglip2-base-patch16-224` text tower (`hidden_size = 768`, 64-token context, Apache 2.0), precomputed once offline (`0` VRAM during training) and reloaded only for eval and live ad-hoc prompt sampling.
- **Generator (`G`, `36.48M` params):** Pure zero-norm `GELU` Shared + Token-Routed MoE Transformer in native HNDL `0.18.0` (`8×8 → 16×16 → 32×32 → 64×64 → 128×128`), using `icnr(scale=2)` + `pixel_shuffle(2, blur=True)` at every upsampling stage and Chebyshev `window_mode="2d"` attention at `32×32`, `64×64`, and `128×128` — with zero convs, zero `LayerNorm`/`AdaLN`/`GroupNorm`/`QK-Norm`, and zero `SwiGLU`.
- **Discriminator (`D`, `1.72M` trainable params + singleton frozen VLM):** Frozen `IntelligenceLab/Jev-Vision-0.8B` (`Qwen3.5-0.8B` fine-tuned on ~4.9M multimodal System-One decisions) tapped at the `Answer:` hidden state (`1024`-d) into a trainable pure zero-norm `GELU` MLP head, paired with a mandatory trainable pure zero-norm 2D-RoPE HNDL `D_pixel` anti-attractor branch directly on 128×128 RGB pixels.
- **Matching-aware critic training:** A second D-only adversarial term (`id = "mismatch"`, `critic_weight = 0.5`, `generator_weight = 0.0`, `penalty = 0.0`) scores matched `(real, caption)` against color-aware, distinct-image `(wrong_real, caption)` pairs, leaving `D_pixel` marginally unbiased while forcing Jev's trainable head to enforce text-image alignment from step 1.

Two runnable model files ship under `examples/`:

- [`examples/text2img-flowers102-jev-siglip2-128.toml`](https://github.com/HyperGAN/HyperGAN/blob/ecd282df46ccf647adefa22447e799a7de826542/examples/text2img-flowers102-jev-siglip2-128.toml) — **Run #1 baseline** (match-only Jev prompt, raw unit-norm SigLIP2 text concat).
- [`examples/text2img-flowers102-jev3way-centered-128.toml`](https://github.com/HyperGAN/HyperGAN/blob/ecd282df46ccf647adefa22447e799a7de826542/examples/text2img-flowers102-jev3way-centered-128.toml) — **Run #2** (3-way joint realism+match Jev prompt + train-mean-centered SigLIP2 text concat).

---

## Core Engine Additions

This feature also adds two general HyperGAN capabilities used by conditional models:

1. **Conditional critic `fwAD` R1 forwarding (`src/hypergan/objective_program.py`, `training.py`, `particlegan_runtime.py`, `distributed_training.py`):**
   - `ScoredCritic.forward(candidate, *condition, **condition_kwargs)` and `invoke_critic_penalty(...)` now forward detached non-candidate critic inputs into ParticleGAN's critic penalty.
   - Under `unified_v20`, this enables `is_conditioned = True` so `live_slice` and `live_rep` slice and repeat conditioning tensors (`jev_input_ids`, `jev_attention_mask`, etc.) in lockstep with candidate sub-batches during `fwAD` R1 probes instead of interleaving mismatched rows. Unconditional critics remain bit-for-bit unchanged.
2. **Zero-overhead sampling-only preview components (`src/hypergan/config.py`):**
   - `resolve_config` now allows components reachable only from `[sampling]` (`comparison` / `views`) provided they are marked `trainable = false` or use `reuse = "generator"`.
   - Because `ComponentGraph.generate()` resolves auxiliary components lazily, fixed-prompt steering previews (`Real | Gen | Red | Yellow` sharing fixed `z` per row) add **0 ms** to training steps while streaming live to the Observatory viewer.

---

## Dataset Layout & CSV Format

Data lives outside the repo in a portable folder with a human-editable `pairs.csv` and regenerable SHA-256-verified tensor caches (starting at `/nvme/data/text-to-image/xs`):

```text
/nvme/data/text-to-image/xs/
  images/
    train/*.jpg                # 7,169 Oxford Flowers-102 train images
    val/*.jpg                  # 1,020 Oxford Flowers-102 val images
  pairs.csv                    # image,caption,split,class_name,attr_color (163,776 rows)
  eval_prompts.csv             # fixed preview prompts + held-out & novel/compositional probes
  cache/
    images_128.pt              # 8,189 x 3 x 128 x 128 uint8 center-cropped RGB (402.5 MB)
    siglip2_base_p16_224.pt    # 163,776 x 768 fp16 L2-normalized pooled text embeddings (251.6 MB)
    jev_0.8b_128.pt            # match-only left-padded Jev prompt tokens (98.9 MB)
    jev_0.8b_128_3way.pt       # 3-way realism+match left-padded Jev prompt tokens (117.3 MB)
```

`TextImagePairData` (`src/hypergan/text2img.py`) verifies `sha256(pairs.csv)` against every cache on load, samples unique images uniformly (drawing one caption per image uniformly during training), and emits **strictly batched `torch.Tensor` fields** (`real`, `wrong_real`, `text_pooled`, `jev_input_ids`, `jev_attention_mask`, `row_id`) as required by HyperGAN's evaluation worker contract.

With `include_wrong_real = true` the loader draws distinct image IDs without replacement within a global batch. It sorts by color and class, rotates by half a batch and then slices the assignments by rank. A negative always comes from another image, even when a rank receives one row. The color can coincide. Use a global batch between 2 and the split size. Disable negatives for singleton evaluation.

### Preparing or Rebuilding Caches

For a new run install the current checkout with `python -m pip install -e ".[train,image]"`. Install `regex`, `datasets`, `accelerate` and a Transformers build with `Qwen3_5` and `Siglip2` support (the original runs used `5.20.2`). Both recipes select `particlegan:unified_v20` explicitly with ParticleGAN `>=0.18.0,<0.19`. Verify `recipe.name` with `hypergan validate FILE --json` before training.

```bash
# Download kaiyuyue/oxford-flowers-102-captions, write pairs.csv, and build all caches:
CUDA_VISIBLE_DEVICES=0 python scripts/prepare_text2img_xs.py \
  --root /nvme/data/text-to-image/xs \
  --image-size 128 --jev-size 128 --jev-prompt-style 3way --device cuda:0

# Rebuild caches after editing pairs.csv manually:
CUDA_VISIBLE_DEVICES=0 python scripts/prepare_text2img_xs.py \
  --root /nvme/data/text-to-image/xs --rebuild-cache-only --jev-prompt-style 3way
```

---

## Key Technical Findings (Verified on RTX A6000 48 GB)

### 1. Differentiable Qwen3.5 Patchify & Exact Unpatched `fwAD` R1
- `Jev-Vision-0.8B` (`Qwen2VLImageProcessor`) uses `image_mean = [0.5, 0.5, 0.5]`, `image_std = [0.5, 0.5, 0.5]`, `patch_size = 16`, `spatial_merge_size = 2`, and `temporal_patch_size = 2`. Generator outputs in `[-1, 1]` are already in Jev's normalized pixel space.
- `diff_patchify_qwen35` in `src/hypergan/text2img.py` matches Hugging Face `AutoProcessor` to **`5.91e-08`** max abs error at `64×64`, `128×128`, and `256×256` with full autograd and `fwAD` tangent propagation.
- Calling `jev.model(...)` directly skips the 248k-vocab `lm_head` (`~254M` params / `~1 GB` FP32 VRAM) and taps the left-padded `Answer:` hidden state at `[:, -1, :]`.
- **Unpatched frozen `Jev-Vision-0.8B` supports exact `fwAD` R1 + `r1.backward()`** when `sdpa_kernel(SDPBackend.MATH)` is active during dual forward passes (default efficient SDPA raises `NotImplementedError` under `fwAD`):
  - Exact FP32 (`TF32=False`) vs reverse-mode `<v, ∇_x score>`: **`rel_err = 1.10e-06`**
  - FP32 + TF32: **`rel_err = 0.24%`**
  - BF16 autocast: `rel_err = 5.27%` (dual quantization noise) — so training keeps frozen Jev in **FP32 + TF32**.
- `JevPixelHybridCritic` stores the frozen Jev inner model in a process-level singleton outside `_modules` with custom `__deepcopy__`, so `ema_critic`, `ema_graph`, and checkpoints never duplicate or serialize the 800M frozen weights (`63` trainable state-dict tensors, `1.72M` params).

### 2. Prompt-Steered Discriminator Geometry (Match-Only vs 3-Way Realism+Match)
Zero-shot evaluation of frozen `Jev-Vision-0.8B` at `128×128` (`16` merged visual tokens) on 24 real Flowers-102 validation photos vs step-2,000 generated EMA images vs mismatched real flowers:

| Prompt style (`128×128`, 16 vis tok) | Real probs | Step-2k Fake probs | Wrong-cap probs | `AUC(R>F)` | `AUC(R>W)` | `dH(R,F)` | `dH(R,W)` |
|---|---|---|---|---:|---:|---:|---:|
| **Match-only** (`A. Yes / B. No`) | `A=0.89 / B=0.11` | `A=0.73 / B=0.27` | `A=0.73 / B=0.27` | `0.781` | `0.771` | `12.1` | `11.1` |
| **3-way Joint Critic** (`A. Sharp real match / B. Blurry or synthetic / C. Real photo, wrong match`) | **`A=0.93`** / `B=0.02` / `C=0.05` | `A=0.01` / **`B=0.87`** / `C=0.12` | `A=0.69` / `B=0.05` / **`C=0.26`** | **`1.000`** | **`0.785`** | **`56.2`** (`4.6×`) | **`13.6`** |

At `128×128`, Jev already detects blurry/synthetic flowers with `1.000` AUROC (matching `256×256`), **if and only if the prompt explicitly separates photorealism (`B`) from caption mismatch (`C`)**.

### 3. SigLIP2 Flower-Caption Anisotropy
On Oxford Flowers-102, raw L2-normalized SigLIP2 caption embeddings share a strong domain mean vector (`||mean_train|| = 0.826`, mean pairwise caption cosine = **`+0.871`**). With naive `concat(z, scale(text, sqrt(128)))`, step-0 across-caption `g_stem` std was only `0.084` vs `0.219` from `z` (`6.8×` variance handicap). Enabling `center_text = true` (`F.normalize(e - mean_train, dim=-1)`) drops mean pairwise cosine to **`-0.015`** and restores exact step-0 parity (`std(out_z) = 0.2177` vs across-caption `std(out_t) = 0.2155`).

---

## Early Empirical Results (Paused Due to Single-GPU FLOP Budget)

Both runs were trained on 1× RTX A6000 (`batch_size = 16`, `FP32 + TF32`, `unified_v20`) and paused cleanly with resumable checkpoints because single-GPU throughput is **`~6.2–7.6 s/step`** (`~0.13–0.16 it/s`, ~45–50 GPU-hours for 25k steps).

### Run #1 (`examples/text2img-flowers102-jev-siglip2-128.toml`, stopped at step `2,116`)
- **Color steering worked clearly by step 2,000** on fixed `z` (mean RGB `[0, 1]` across 8 fixed seeds):
  - `red`: `[0.463, 0.309, 0.187]`, `yellow`: `[0.429, 0.437, 0.069]`, `purple`: `[0.406, 0.363, 0.458]`, `white`: `[0.448, 0.506, 0.244]`
  - Sensitivity balance: `text_delta = 0.409` vs `z_delta = 0.591` (`ratio = 0.69`), `0/30` dead MoE experts (`H_topk = 0.938–0.987`, zero aux loss), zero checkerboard (`hf/lf = 0.0047`).
- **Alignment climbed monotonically** (`1,020` val flowers):
  - `siglip2_cos_gen`: `0.0722` (step 250) → **`0.0987`** (step 2,000; real = `0.1135`)
  - `siglip2_margin`: `+0.0004` → **`+0.0026`** (`6.5×`)
  - `jev_margin_gen`: `+0.0015` → **`+0.0442`** (`30×`; `jev_p_yes_gen = 0.533` vs `wrong = 0.489`)
- **Fidelity plateaued under the match-only prompt:** `fd_dinov2` stayed at `2,908–3,112` and DINOv2 Precision dropped to `0.0000` at step 2,000 because Jev's match-only prompt rewarded soft blurry flowers (`score_jev` gap `real − fake` was only `+0.21` vs `score_pixel` `+2.71`).

### Run #2 (`examples/text2img-flowers102-jev3way-centered-128.toml`, stopped at step `1,250`)
- **DINOv2 Precision & Density jumped immediately under the 3-way prompt:**
  - Step 500: `precision = 0.0235` (`2.4×` Run #1's `0.0098`), `density = 0.0204` (`2.3×`)
  - Step 1,000: **`precision = 0.0363` (`36×` Run #1's `0.0010`)**, **`density = 0.0273` (`11×` Run #1's `0.0024`)**, `fd_dinov2 = 2,910.6`
- **3-way realism & alignment progressed steadily through step 1,000:**
  - `jev3_p_synth` dropped monotonically `0.9656 → 0.9563 → 0.9462 → 0.9417`
  - `jev3_p_real_match` climbed `3.7×` (`0.0003 → 0.0011`; real = `0.9175`)
  - `jev_margin_gen` climbed `7.3×` (`+0.0020 → +0.0145`)

---

## Running, Resuming & Live Prompt Sampling

By default, the sampler resolves the latest durable training step and loads its EMA weights with checkpoint metadata. It prints the step and centering flag before encoding prompts. Select a specific step with `--checkpoint 1250` or pass an exported file such as `--checkpoint models/flowers/latest.pt`. An evaluation bundle in the run root can be older than the latest checkpoint.

**Historical runs.** Both manifests report ParticleGAN `0.17.0` from an editable install. Its recorded package checksum matches the local install. The local Git history places the checkout at [78216de8](https://github.com/HyperGAN/ParticleGAN/commit/78216de8cf6cf7e810dc5cd78437538de92fd90a) when both runs began. All 263 ParticleGAN module hashes in each saved checkpoint match that revision and [v0.18.0](https://github.com/HyperGAN/ParticleGAN/tree/v0.18.0). The published 0.17.0 package defaults to `unified_v19`. Keep the original environment for exact resume of those runs. Loading the EMA weights verifies inference only. The corrected negative sampling policy changes the data identity, so start a new run to adopt it.

```bash
# Train from scratch on GPU 0 (headless; watch live in an existing Observatory viewer):
hypergan train examples/text2img-flowers102-jev3way-centered-128.toml \
  --run-dir runs/t2i-flowers102-jev3way-centered-128 -d 0 --no-server

# Resume a run created with this loader and the same dependencies
hypergan resume runs/t2i-flowers102-jev3way-centered-128

# Live prompt sampling, slerp interpolation, intra-prompt diversity & MoE health probe:
CUDA_VISIBLE_DEVICES=0 python scripts/sample_text2img.py \
  --run runs/t2i-flowers102-jev3way-centered-128 \
  --prompts "A bright red rose" "A yellow sunflower" "A deep purple iris" "A pure white lily"
```

---

## Compute Bottleneck & Next-Session Speedup Roadmap

Each `unified_v20` step currently runs frozen `Jev-Vision-0.8B` (`18` GatedDeltaNet + `6` GQA layers, `T ≈ 145–179`) **6+ times per step** (primary D `real`/`fake`, mismatch D `real`/`wrong_real`, conditional `fwAD` R1 on `real` and `fake`, and G-step `fake` backward) using `transformers`' pure-PyTorch `chunk_gated_delta_rule` and `causal_conv1d_fn` fallbacks (`~6.2–7.6 s/step` at `B = 16`).

Highest-leverage follow-ups when returning to this track:
1. **Cache or fuse `D_real` between the primary and mismatch terms** (currently `D(batch.real, cap)` is forwarded twice per step — caching saves 1 full Jev pass every step).
2. **Install/compile optimized kernels for non-`fwAD` passes** (`flash-linear-attention` + `causal-conv1d` or `torch.compile` on `D_real`/`D_fake`/`G_bwd`, keeping pure-PyTorch fallback strictly for `fwAD` dual passes).
3. **Federated / multi-GPU scaling** (frozen Jev is never transmitted across federated syncs — only the `36.5M` `G` + `1.7M` trainable `D` weights sync!).
4. **Deeper text conditioning** (zero-norm cross-attention into learned dense text tokens at `8×8` / `16×16` once throughput supports 10k–25k step sweeps).
5. **Hybrid VLM + high-res vision critic** (combine `Jev-Vision-0.8B` with frozen `DINOv3-ViT-S/16` + `D_pixel` to accelerate fine-grained natural-image petal fidelity alongside Jev's multimodal alignment).
