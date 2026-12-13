# {{MODEL_NAME}} — Unreal Engine NNE Runtime Kit (UE 5.5–5.8, Opset {{OPSET}})

Thin, schema-parameterized Unreal Engine C++ (`UHyperGANGenerator`) kit layered onto this `hypergan-artifact/1` bundle.

## Requirements & Runtime Caveats

- **Unreal Engine**: UE 5.5 – 5.8 with Neural Network Engine (`NNE`) enabled
- **Recommended Runtimes**:
  - `NNERuntimeTRT` (NVIDIA TensorRT-RTX plugin) for lowest-latency FP16 GPU inference
  - `NNERuntimeORT` (`NNERuntimeORTDml` on DirectX 12 GPU, `NNERuntimeORTCpu` portable CPU fallback)
- **Explicit `NNERuntimeRDG` Caveat**: Unreal's built-in `NNERuntimeRDG` shader runtime has partial ONNX Opset-20 operator coverage and frequently lacks support for Transformer / 2D-windowed Attention / Mixture-of-Experts / LayerNorm / Gather ops emitted by modern HyperGAN generators. Prefer `NNERuntimeORT` or `NNERuntimeTRT` in `PreferredRuntimes`.
- **Model**: `{{PRIMARY_ONNX}}` (Opset `{{OPSET}}`, Precision `{{PRECISION}}`, Batch `{{BATCH}}`){{EXTERNAL_DATA_NOTE}}

## Setup

1. Enable plugins `NNE` and `NNERuntimeORT` (and optionally `NNERuntimeTRT` for TensorRT-RTX) in your `.uproject`, and add `"NNE"` to `PublicDependencyModuleNames` in your `*.Build.cs`.
2. Copy `HyperGANGenerator.h` and `HyperGANGenerator.cpp` into your game or plugin module.
3. Import `{{PRIMARY_ONNX}}` into Unreal Content Browser as a `UNNEModelData` asset and assign it to `UHyperGANGenerator::ModelData`.{{EXTERNAL_DATA_COPY_NOTE}}
4. {{PRIOR_SETUP_NOTE}}
5. Call `RunSample(Seed, OutTensor)` from a worker task (`AsyncTask` / `UE::Tasks::Launch`) and upload the converted BGRA8 pixels via `ConvertOutputToBGRA8(...)` into a dynamic `UTexture2D`.

## Tensor Contract (`schema.json`)

- **Latent / Prior**: `{{PRIOR_SUMMARY}}` (`bUsesInlinePrior = {{USES_INLINE_PRIOR}}`)
- **Conditioner**: `{{CONDITIONER_KIND}}`{{CONDITIONER_INPUT_NOTE}}
- **Output**: `{{OUTPUT_NAME}}` `{{OUTPUT_SHAPE}}` (`{{OUTPUT_DTYPE}}`, layout `{{OUTPUT_LAYOUT}}`, adapter `{{OUTPUT_ADAPTER}}`)
