# Building and deploying generators

Use `hypergan build` (`hg.build`) to pack a trained run or standalone `.pt` bundle into verified, privacy-clean edge-compute artifacts. Every built artifact strips training-only components (`discriminator`, preview/evaluation helpers), training datasets, and local host paths, omits raw training example pixels by default, writes atomic files with SHA-256 checksums, and verifies ONNX outputs against the FP32 PyTorch eager generator in ONNX Runtime.

## Produce the artifacts

Run these commands with the `build` (or `all`) extra installed. The CPU `gaussian-grid` example maps four latent coordinates to a point in two dimensions.

```sh
hypergan train gaussian-grid --device cpu --run-dir runs/toy --stop-after-steps 1 --checkpoint-every 1 --no-server

# Canonical hypergan-artifact/1 edge-compute directory bundle (default target)
hypergan build runs/toy -o dist/toy

# Browser WebGPU/WASM static app + SDK & thin game-engine kits (auto static:1 batch)
hypergan build runs/toy -t bundle,web,unity,unreal,godot -o dist/toy-edge

# Single-file targets with atomic SHA-256 sidecars
hypergan build runs/toy -t pt -o models/bundle/toy.pt
hypergan build runs/toy -t pt2 -o models/pt2/toy.pt2
hypergan build runs/toy -t onnx --precision fp16 --opset 20 -o models/onnx/toy.onnx
hypergan build runs/toy -t safetensors -o models/weights/toy.safetensors
```

Keep sibling `.sha256` sidecars (`toy.sha256`, `toy.safetensors.sha256`, `toy.pt2.sha256`, `toy.onnx.sha256`, and `toy.onnx_data.sha256` when split) alongside their artifacts, or verify a full `hypergan-artifact/1` directory with `sha256sum -c SHA256SUMS`.

Use a fresh Python 3.12 environment for each serving example. Run the Python snippets from the directory containing `models/` or `dist/`.

## Canonical edge bundle (`-t bundle`)

The default `bundle` target emits a self-contained `hypergan-artifact/1` directory:

- `manifest.json` — redacted inference config, versions, model summary, verification report, and SHA-256 file inventory
- `schema.json` — exact input/output tensor contracts, batch mode, output adapter/layout, prior, and conditioner metadata
- `SHA256SUMS` & `README.md` — verifiable checksums and generated model card
- `models/generator.onnx` — Opset-20 `dynamo=True` ONNX graph (with selective FP16 mixed-precision keeping `g_rgb`, `palette_head`, colorization 7-face luminance lock, norms/softmax, and overflow-flagged blocks in FP32 by default)
- `prior/prior.bin` & `prior/prior.safetensors` — pre-standardized FP16 particle centers + `sigma` (or inline deterministic `Gather+Mul+Add` via `--bake-prior inline|both`; auto-skipped for `fresh_gaussian`/`gaussian`)
- `conditioner/spec.json` — split conditioning contract (BT.601 luma spec for colorization, SigLIP2 `train_mean.bin` + optional `--prompt-bank` / `--remote-endpoint` for text-to-image, or generic tensor specs)
- `verification/report.json` & `verification/smoke_grid.png` — ORT parity (`PSNR`, `SSIM`, `max_abs_err`), colorization BT.601 luminance-lock check (`<= 1e-4`), latency p50/p95, and size/FLOP metrics

## Browser WebGPU / WASM app & SDK (`-t web`)

Layering `-t web` onto a build automatically resolves `--batch auto` to `static:1` (enabling ONNX Runtime Web `enableGraphCapture` and static GPU buffer reuse) and emits a self-contained offline static app plus standalone ES module SDK under `targets/web/`:

```sh
# Emit offline WebGPU/WASM app + hypergan-web.mjs SDK (optionally vendoring onnxruntime-web dist/)
hypergan build runs/toy -t bundle,web -o dist/toy-web
hypergan build runs/toy -t bundle,web --ort-web-dir node_modules/onnxruntime-web/dist -o dist/toy-web-offline --force
```

- **Zero-CDN offline assets**: copies 255labs v2 tokens, self-hosted Manrope & IBM Plex Mono `.woff2` fonts, and lockups directly from `hypergan.web_assets` into `targets/web/assets/`.
- **`targets/web/hypergan-web.mjs` SDK**: importable in Three.js, Babylon.js, or custom WebGPU apps via `HyperGANModel.load(manifestUrl, { gpuDevice, cache: "opfs", ortBaseUrl })`. Supports shared `GPUDevice` + `ort.Tensor.fromGpuBuffer()` zero-copy IO binding, explicit `adapter.limits.maxBufferSize` request, `shader-f16` capability check with FP32/WASM fallback, runtime `window.crossOriginIsolated` guard (multi-threaded WASM when isolated; silent `numThreads = 1` fallback on GitHub Pages, iframes, or OBS Browser Source), deterministic JS PCG32 + Box-Muller + FP16 `prior.bin` sampling (`sidecar`, `inline`, and `fresh_gaussian`), SLERP/LERP interpolation, `.onnx_data` external-data fetch, OPFS caching keyed by manifest SHA-256, and `blit_nchw_to_rgba.wgsl`.
- **Schema-driven demo & static headers**: `index.html`, `app.mjs`, `worker.mjs`, and `style.css` adapt automatically to unconditional (seed + SLERP walk), colorization (drag-and-drop image -> client-side BT.601 luma + white alpha composite), and text-to-image (`prompt_bank.json`, remote endpoint, or opt-in lazy Transformers.js SigLIP2 + `train_mean.bin` centering) models, accompanied by `_headers` (COOP/COEP/CORP + CSP) and `nginx.conf.snippet`.

## Game-engine runtime kits (`-t unity`, `-t unreal`, `-t godot`)

Game-engine targets default `--batch auto` to `static:1` and `--precision auto` to `fp16`, parameterizing thin runtime wrappers directly from `schema.json` with deterministic PCG32 + Box-Muller + FP16 `prior.bin` loaders (and inline prior bindings when built with `--bake-prior inline`):

```sh
hypergan build runs/toy -t bundle,unity,unreal,godot -o dist/toy-games
```

- **Unity (`targets/unity/`)**: UPM `package.json` (`com.unity.ai.inference >= 2.6.0`), `HyperGANGenerator.cs` (`BackendType.GPUCompute`, frame-budgeted `Worker.ScheduleIterable()`, `TextureConverter.RenderToTexture`, FP16 `prior.bin` + PCG32/Box-Muller/SLERP), `HyperGANBlit.compute` HLSL shader, and `README.md`.
- **Unreal Engine 5.5–5.8 (`targets/unreal/`)**: `HyperGANGenerator.h/.cpp` (`UNNEModelData`, `NNERuntimeTRT` [TensorRT-RTX] and `NNERuntimeORT`, with explicit caveats against `NNERuntimeRDG` op coverage on Opset-20 Transformer/MoE graphs, plus `FFloat16` `prior.bin` loader) and `README.md`.
- **Godot 4 (`targets/godot/`)**: `plugin.cfg`, `hypergan_generator.gd` (`WorkerThreadPool` + `RenderingDevice` / `Texture2DRD`), `HyperGANGenerator.cs` (`Microsoft.ML.OnnxRuntime` C# runner), `shaders/nchw_to_rgba.glsl` compute shader, and `README.md`.

## Standalone Python `.pt` bundle (`-t pt`)

For an HNDL generator, install CPU Torch, HyperGAN, NumPy and HNDL. HyperGAN rebuilds the component graph on load. Models with custom Python factories also need their importable modules and runtime dependencies. The `.pt` bundle contains the learned prior used by `sample`.

```sh
python -m pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "hypergan==2.10.1" "hndl>=0.19.1,<1" "numpy>=1.26,<3"
```

```python
import hypergan as hg
import torch

generator = hg.load_bundle("models/bundle/toy.pt", device="cpu")
with torch.inference_mode():
    points = generator.sample(count=4, seed=42)
    assert points.shape == (4, 2)
    latent = generator.sample_latents(count=4, seed=42)
    torch.testing.assert_close(generator(z=latent), points)
    walk = generator.interpolate(seed_a=100, seed_b=200, steps=20, mode="slerp")
```

For conditional models, pass the model's named batch inputs to `generator.sample(count=..., inputs={...})`. A model binding `batch.gray` expects a batch under the key `gray`. For offline sampling directly from a run, see the [sampling guide](https://github.com/HyperGAN/HyperGAN/blob/c667a8eb5d4be43484be6c519d378f53c1d8f1ac/README.md#sampling-evaluation--building-artifacts).

## PyTorch exported program (`-t pt2`)

Install the same Torch version used to build the `.pt2` archive. Dynamic batch (`--batch dynamic`, default for `pt2`) traces with `Dim("batch", min=1)` so any batch size works; use `--batch static:1` for fixed single-sample graphs.

```sh
python -m pip install "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
```

```python
import torch

model = torch.export.load("models/pt2/toy.pt2").module()
with torch.inference_mode():
    assert model(torch.zeros(4, 4)).shape == (4, 2)
```

## ONNX Runtime (`-t onnx` / `-t bundle`)

Install ONNX Runtime and NumPy on the serving host. Inspect the session (or `schema.json` in a `bundle` build) for the exact input names, shapes, and optional `--output-adapter` / `--layout` transforms.

```sh
python -m pip install "onnxruntime>=1.20,<2.0" "numpy>=1.26,<3"
```

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("models/onnx/toy.onnx", providers=["CPUExecutionProvider"])
latent = np.zeros((4, 4), dtype=np.float32)
points, = session.run(["output"], {"latent": latent})
assert points.shape == (4, 2)
```

## SafeTensors weights and metadata (`-t safetensors`)

The consumer constructs the generator from the redacted configuration and applies its named component weights. Inspect the tensor names, prior, and configuration before mapping them into that implementation.

```sh
python -m pip install "safetensors>=0.8,<1" "numpy>=1.26,<3"
```

```python
import json
from safetensors import safe_open

with safe_open("models/weights/toy.safetensors", framework="numpy") as weights:
    config = json.loads(weights.metadata()["config"])
    for name in weights.keys():
        print(name, weights.get_tensor(name).shape)
```
