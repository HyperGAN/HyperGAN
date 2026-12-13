# {{MODEL_NAME}} — Godot 4 ONNX Runtime + RenderingDevice Kit

Thin, schema-parameterized Godot 4 (.NET / C# + GDScript `WorkerThreadPool` + `RenderingDevice` / `Texture2DRD`) kit layered onto this `hypergan-artifact/1` bundle.

## Requirements

- **Godot**: 4.3+ (.NET edition for `HyperGANGenerator.cs`)
- **NuGet Package**: `Microsoft.ML.OnnxRuntime` (or `Microsoft.ML.OnnxRuntime.DirectML` / `Microsoft.ML.OnnxRuntime.Gpu`)
- **Model**: `{{PRIMARY_ONNX}}` (Opset `{{OPSET}}`, Precision `{{PRECISION}}`, Batch `{{BATCH}}`){{EXTERNAL_DATA_NOTE}}

## Setup

1. Copy `targets/godot/` into your project's `addons/hypergan/` directory and enable the plugin in **Project Settings -> Plugins** (`plugin.cfg`).
2. Add the `Microsoft.ML.OnnxRuntime` NuGet package to your Godot `.csproj`.
3. Copy `{{PRIMARY_ONNX}}`{{EXTERNAL_DATA_COPY_NOTE}} into `res://models/`.
4. {{PRIOR_SETUP_NOTE}}
5. Add a `HyperGANGenerator` (C#) node and a `HyperGANGeneratorGD` (GDScript) node pointing `onnx_runner_node` to the C# runner, then call `request_sample_async(seed)`. Inference runs off the main thread on `WorkerThreadPool` and blits output tensors to a `Texture2DRD` via `shaders/nchw_to_rgba.glsl`.

## Tensor Contract (`schema.json`)

- **Latent / Prior**: `{{PRIOR_SUMMARY}}` (`UsesInlinePrior = {{USES_INLINE_PRIOR}}`)
- **Conditioner**: `{{CONDITIONER_KIND}}`{{CONDITIONER_INPUT_NOTE}}
- **Output**: `{{OUTPUT_NAME}}` `{{OUTPUT_SHAPE}}` (`{{OUTPUT_DTYPE}}`, layout `{{OUTPUT_LAYOUT}}`, adapter `{{OUTPUT_ADAPTER}}`)
