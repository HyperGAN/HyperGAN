# HyperGAN quality audit · December 11, 2026

**Fix the Python export overwrite first.** A caller can name a checkpoint as the source and lose the ability to resume it. The next priorities are making the image starters runnable and making failures explicit when loading a model. The CPU reference workflow worked from setup through deployment.

I reviewed [develop at ea6e227f](https://github.com/HyperGAN/HyperGAN/tree/ea6e227fbe63b26b0129390d2589ea6ab1316ee7) from a clean worktree and tested the wheel built from its source distribution. The checkout was on [PR #509 at 6ba42364](https://github.com/HyperGAN/HyperGAN/pull/509), so its results appear separately. The export, checkpoint and starter implementations cited below are unchanged from the [2.5.0 tag](https://github.com/HyperGAN/HyperGAN/tree/v2.5.0). I tested the local build, not a downloaded PyPI wheel.

## Protect saved work

### 1. Critical · An export can replace its input checkpoint

On a disposable copy of a five-step Gaussian run, I passed the step-1 `state.pt` as the **keyword** argument `checkpoint=` to `hg.export`, leaving `output` unset. The call returned the input path. Its 1,824,377-byte training state became a 344,145-byte `ema-inference` bundle from **step 5**. Reading step 1 then failed with `Training checkpoint digest mismatch`. The original fixture remained readable.

[The wrapper](../src/hypergan/api.py#L1793-L1801) treats a filename ending in `.pt` as a positional output shortcut even when passed by keyword. It resets the source to `latest`. [The resolver](../src/hypergan/checkpoints.py#L943-L960) accepts `state.pt` as an input, and [the writer](../src/hypergan/artifacts.py#L792-L820) replaces the destination. The [positional shortcut test](../tests/unit/test_documentation_snippets.py#L213-L238) covers a fresh output filename.

**Safe usage today** selects the step and gives the export its own destination.

```python
import hypergan as hg

hg.export("runs/toy", checkpoint=1, output="models/step-1/generator.pt")
```

**Fix and test.** Separate the legacy positional output from the keyword-only checkpoint selector. Protect training state files from replacement in the shared writer, including explicit destinations. Test two distinct steps on a temporary run. Verify the exported step, unchanged source digests and successful restore of both states. Retain a test for the positional shortcut.

### 2. High · Loading "latest" can silently serve an older model

With a step-1 `model.pt`, a valid step-5 checkpoint and no manifest `bundle_path`, `hg.load_bundle(run, checkpoint="latest")` returned step 5. I changed just the step-5 digest in a copied checkpoint manifest. The same call silently returned **step 1**. Selecting step 5 explicitly reported the digest mismatch.

[The fallback](../src/hypergan/api.py#L1849-L1871) catches `ValueError` from both discovery and extraction, including [failed digest verification](../src/hypergan/checkpoints.py#L57-L77). Limit automatic fallback to runs with no checkpoint. Propagate a failed verification and identify the affected step. Test an inference-only directory, a valid checkpoint and a damaged checkpoint beside an older bundle. Until then, select an explicit step when its identity matters.

### 3. High · Two documented exports share one checksum

The [Python export example](../docs/python-api.md#L169-L182) writes `gen.pt` and `gen.safetensors` together. Both [the bundle writer](../src/hypergan/artifacts.py#L817-L820) and [the SafeTensors writer](../src/hypergan/artifacts.py#L875-L879) write `gen.sha256`. I could sample the bundle before the second export. Afterwards `hypergan sample` exited 1 with `Inference artifact hash mismatch`, while `hg.load_bundle` still loaded it. [CLI sampling](../src/hypergan/artifacts.py#L239-L247) checks an adjacent digest and [the Python loader](../src/hypergan/artifacts.py#L530-L536) skips that check.

Use separate directories as in [the deployment guide](../docs/deployment.md#produce-the-artifacts). Give each format an unambiguous digest filename, keep compatibility with existing bundle sidecars and share verification across readers. Export both formats in either order, verify both digests, then check that CLI and Python agree on a deliberately mismatched sidecar.

## Make the first training step reliable

### 4. High · Four of seven generated image starters fail before step 1

All seven passed structural validation. Runtime validation constructs the trainer and [deliberately skips drawing a batch](../src/hypergan/execution_preflight.py#L149-L153). Three failures first appeared during training.

| Generated starter on develop | Runtime validation | One CPU update |
| --- | --- | --- |
| `dcgan`, `resnet`, `tiny-transformer` | Passed | All three saved step 1 |
| `conditional`, `paired-image` | Passed | Both failed on missing `batch.condition` |
| `colorization` | Passed | Grayscale input had 2 rows, critic expected 32 |
| `transgan` | Failed | Initializer rejected four RMSNorm weights |

Reproduce from an empty directory with the training and image extras. Put copies of the repository's `docs/assets/hypergan-logo.png` and `hypergan-logo-grid.png` in `rgb/`. Set `t` to each starter in turn.

```sh
t=conditional
hypergan new --project "$t" --template "$t" --dataset ./rgb --device cpu --resolution 32
model="$t/configs/$t.toml"
hypergan validate "$model" -s train.batch_size=2
hypergan validate "$model" -s train.batch_size=2 --runtime
hypergan train "$model" -s train.batch_size=2 --steps 1 --no-server --run-dir "try/$t"
```

- **Paired and conditional inputs.** [Both templates](../src/hypergan/recipe_generator.py#L697-L701) request `batch.condition` from [an image folder](../src/hypergan/recipe_generator.py#L751-L766) that [returns `real` and optional `labels`](../src/hypergan/data.py#L621-L625). Generate a valid paired data source and explain the layout, or reject an ordinary folder during setup with instructions for supplying the missing field. Verify the condition reaches both networks.
- **Colorization.** At the generated default batch of 64, the critic expected 128 grayscale rows and received 64. The [penalty call](../src/hypergan/objective_program.py#L940-L942) passes only the real and fake samples. [PR #509 forwards the conditioning tensors](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/src/hypergan/objective_program.py#L898-L902). The same batch-2 starter completed step 1 there. Add this generated case to the regression suite. The separate packaged `colorization-128` recipe completed step 1 on both revisions at batch 2.
- **TransGAN.** [The generated RMSNorm calls](../src/hypergan/recipe_generator.py#L467-L486) create trainable scales with no rule in [deterministic initialization](../src/hypergan/training.py#L254-L272). Setting `affine=False` on those four calls in a scratch recipe, as in [packaged CIFAR TransGAN](../src/hypergan/models/cifar10-transgan.toml#L30), allowed step 1 to complete. Adopt that change if the scales are optional, or explicitly initialize them.

Make a first-update test part of the starter catalog check. Assert a finite loss and a readable step-1 checkpoint for each supported starter. Keep construction-only validation fast and state its scope in the success message.

## Make the instructions work as written

### 5. Medium · The early-stop example misses a high discriminator loss

The [Python callback](../docs/python-api.md#L92-L107) reads `metrics["loss_d"]` with a default of zero. A real step-1 event contained `metrics["loss/d_total"] = 0.685747` and top-level `d_loss`. Replaying that event with both recorded values set to 11 still returned `True` from the example despite its threshold of 10. The separate step limit still works.

Read [the published metric](../src/hypergan/metrics.py#L133) with `loss = event.get("metrics", {}).get("loss/d_total")` and check `loss is not None and loss > 10`. Test the published snippet with missing, ordinary and high values. Explain that the callback sees published events, so its step limit fires at the next observed update.

### 6. Medium · The image quickstart can leave a half-created project

With the core wheel and a valid PNG folder, `hypergan new --project my_gan --dataset ./images` exited with `No module named 'PIL'`. It had already created `hypergan.toml`, `configs/` and `runs/`. [Project setup](../src/hypergan/recipe_generator.py#L835-L867) writes the workspace before [image inspection](../src/hypergan/recipe_generator.py#L22-L28) imports Pillow. The [quickstart](../README.md#60-second-quickstart) mentions the training extra for image validation. Scaffolding from images also needs the image extra.

Lead with a self-contained CPU toy path through a saved checkpoint. Put the image path next, with `hypergan[train,image]` or `hypergan[all]`, a folder prerequisite and one working starter. Check dependencies and input paths before writing project files. Test that a failed setup names the missing extra, leaves no new workspace and succeeds on retry after installing it.
