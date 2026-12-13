# {{MODEL_NAME}} — Unity Inference Engine Kit (`com.unity.ai.inference >= 2.6.0`)

Thin, schema-parameterized Unity 6 runtime kit layered on top of this `hypergan-artifact/1` bundle.

## Requirements

- **Unity**: 6000.0+ (or 2023.2+ with Unity Inference Engine)
- **Package**: `com.unity.ai.inference >= 2.6.0` (declared in `package.json`)
- **Model**: `{{PRIMARY_ONNX}}` (Opset `{{OPSET}}`, Precision `{{PRECISION}}`, Batch `{{BATCH}}`){{EXTERNAL_DATA_NOTE}}

## Setup

1. Install `com.unity.ai.inference` (`>= 2.6.0`) via Unity Package Manager, or add `targets/unity/package.json` as a local UPM package.
2. Copy `{{PRIMARY_ONNX}}`{{EXTERNAL_DATA_COPY_NOTE}} into `Assets/Models/` so Unity imports it as a `ModelAsset`.
3. {{PRIOR_SETUP_NOTE}}
4. Attach `HyperGANGenerator.cs` to a GameObject, assign `modelAsset`, `blitShader` (`HyperGANBlit.compute`), and a target `RenderTexture` (with `enableRandomWrite = true`).
5. Call `StartCoroutine(generator.GenerateCoroutine(seed))` for frame-budgeted `Worker.ScheduleIterable()` execution on `BackendType.GPUCompute`, or `generator.GenerateImmediate(seed)` for single-frame generation.

## Tensor Contract (`schema.json`)

- **Latent / Prior**: `{{PRIOR_SUMMARY}}` (`usesInlinePrior = {{USES_INLINE_PRIOR}}`)
- **Conditioner**: `{{CONDITIONER_KIND}}`{{CONDITIONER_INPUT_NOTE}}
- **Output**: `{{OUTPUT_NAME}}` `{{OUTPUT_SHAPE}}` (`{{OUTPUT_DTYPE}}`, layout `{{OUTPUT_LAYOUT}}`, adapter `{{OUTPUT_ADAPTER}}`)
  - Tip: When built with `--output-adapter rgb01` or `--output-adapter rgba01`, `HyperGANGenerator` uses zero-copy `TextureConverter.RenderToTexture` directly; for default `[-1, 1]` outputs, assign `HyperGANBlit.compute`.
