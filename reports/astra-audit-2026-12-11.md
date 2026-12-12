# HyperGAN quality audit · December 11, 2026

**Protect training checkpoints before the next release.** A Python export can replace its own input and destroy the ability to resume. Until the fix ships, select a step by number and set `output=` to a separate path outside the run.

Two other results matter for new users. Only **3 of 7 image starters** completed a first CPU update. The Gaussian toy completed the full stop, resume and export workflow, and its Python, PT2 and ONNX outputs agreed to within 1.5e-8 on the test inputs. Lead the quickstart with that path.

I reviewed [develop at ea6e227f](https://github.com/HyperGAN/HyperGAN/tree/ea6e227fbe63b26b0129390d2589ea6ab1316ee7) from a clean worktree and tested the wheel built from its source distribution. The original checkout was on [PR #509 at 6ba42364](https://github.com/HyperGAN/HyperGAN/pull/509), so its results appear separately. The export, checkpoint and starter implementations cited below are unchanged from the [2.5.0 tag](https://github.com/HyperGAN/HyperGAN/tree/v2.5.0). I did not test a published HyperGAN wheel.

## Protect saved work

### 1. Critical · An export can replace its input checkpoint

On a disposable copy of a five-step Gaussian run, I passed the step-1 `state.pt` as the **keyword** argument `checkpoint=` to `hg.export`, leaving `output` unset. The call returned the input path. Its 1,824,377-byte training state became a 344,145-byte `ema-inference` bundle from **step 5**. Reading step 1 then failed with `Training checkpoint digest mismatch`. The original fixture remained readable.

[The wrapper](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/api.py#L1793-L1801) treats a filename ending in `.pt` as a positional output shortcut even when passed by keyword. It resets the source to `latest`. [The resolver](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/checkpoints.py#L943-L960) accepts `state.pt` as an input, and [the writer](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/artifacts.py#L792-L820) replaces the destination. The [positional shortcut test](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/tests/unit/test_documentation_snippets.py#L213-L238) covers a fresh output filename.

This call exported step 1 and left the source readable.

```python
import hypergan as hg

hg.export("runs/toy", checkpoint=1, output="models/step-1/generator.pt")
```

**Recommended fix.** Distinguish the legacy positional output argument from an explicit `checkpoint=` selection. Protect training state files from replacement in the shared writer, including explicit destinations. Test two distinct steps on a temporary run. Verify the exported step, unchanged source digests and successful restore of both states. Retain a test for the positional shortcut.

### 2. High · Loading "latest" can silently serve an older model

With a step-1 `model.pt`, a valid step-5 checkpoint and no manifest `bundle_path`, `hg.load_bundle(run, checkpoint="latest")` returned step 5. I changed just the step-5 digest in a copied checkpoint manifest. The same call silently returned **step 1**. Selecting step 5 explicitly reported the digest mismatch.

[The fallback](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/api.py#L1849-L1871) catches `ValueError` from both discovery and extraction, including [failed digest verification](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/checkpoints.py#L57-L77). Limit automatic fallback to runs with no checkpoint. Propagate a failed verification and identify the affected step. Test an inference-only directory, a valid checkpoint and a damaged checkpoint beside an older bundle. Until then, select an explicit step when its identity matters.

### 3. High · Two documented exports share one checksum

The [Python export example](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/docs/python-api.md#L169-L182) writes `gen.pt` and `gen.safetensors` together. Both [the bundle writer](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/artifacts.py#L817-L820) and [the SafeTensors writer](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/artifacts.py#L875-L879) write `gen.sha256`. I could sample the bundle before the second export. Afterwards `hypergan sample` exited 1 with `Inference artifact hash mismatch`, while `hg.load_bundle` still loaded it. [CLI sampling](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/artifacts.py#L239-L247) checks an adjacent digest and [the Python loader](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/artifacts.py#L530-L536) skips that check.

Use separate directories as in [the deployment guide](../docs/deployment.md#produce-the-artifacts). Give each format an unambiguous digest filename, keep compatibility with existing bundle sidecars and share verification across readers. Export both formats in either order, verify both digests, then check that CLI and Python agree on a deliberately mismatched sidecar.

## Make the first training step reliable

### 4. High · Four of seven generated image starters fail before step 1

All seven passed structural validation. Runtime validation constructs the trainer and [deliberately skips drawing a batch](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/execution_preflight.py#L149-L153). Three failures first appeared during training.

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

- **Paired and conditional inputs.** [Both templates](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/recipe_generator.py#L697-L701) request `batch.condition` from [an image folder](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/recipe_generator.py#L751-L766) that [returns `real` and optional `labels`](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/data.py#L621-L625). Generate a valid paired data source and explain the layout, or reject an ordinary folder during setup with instructions for supplying the missing field. Verify the condition reaches both networks.
- **Colorization.** At the generated default batch of 64, the critic expected 128 grayscale rows and received 64. The [penalty call](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/objective_program.py#L940-L942) passes only the real and fake samples. [PR #509 forwards the conditioning tensors](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/src/hypergan/objective_program.py#L898-L902). The batch-2 starter completed step 1 using that branch with develop’s dependencies. A scratch combination of both revisions’ runtime code also completed the default batch of 64. Add this generated case to the regression suite. The separate packaged `colorization-128` recipe completed step 1 on both revisions at batch 2.
- **TransGAN.** [The generated RMSNorm calls](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/recipe_generator.py#L467-L486) create trainable scales with no rule in [deterministic initialization](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/training.py#L254-L272). Setting `affine=False` on those four calls in a scratch recipe, as in [packaged CIFAR TransGAN](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/models/cifar10-transgan.toml#L30), allowed step 1 to complete. Adopt that change if the scales are optional, or explicitly initialize them.

Make a first-update test part of the starter catalog check. Assert a finite loss and a readable step-1 checkpoint for each supported starter. Keep construction-only validation fast and state its scope in the success message.

## Make the instructions work as written

### 5. Medium · The early-stop example misses a high discriminator loss

The [Python callback](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/docs/python-api.md#L92-L107) reads `metrics.get("loss_d", 0.0)`. A real step-1 event contained `metrics["loss/d_total"] = 0.685747` and top-level `d_loss`. Replaying that event with both recorded values set to 11 still returned `True` from the example despite its threshold of 10. The separate step limit remains effective.

Read [the published metric](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/metrics.py#L133) with `loss = event.get("metrics", {}).get("loss/d_total")` and check `loss is not None and loss > 10`. Test the published snippet with missing, ordinary and high values. Explain that the callback sees published events, so its step limit fires at the next observed update.

### 6. Medium · The image quickstart can leave a half-created project

With the core wheel and a valid PNG folder, `hypergan new --project my_gan --dataset ./images` exited with `No module named 'PIL'`. It had already created `hypergan.toml`, `configs/` and `runs/`. [Project setup](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/recipe_generator.py#L835-L867) writes the workspace before [image inspection](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/recipe_generator.py#L22-L28) imports Pillow. The [quickstart](../README.md#60-second-quickstart) mentions the training extra for image validation. Scaffolding from images also needs Pillow, provided by the image extra.

Lead with a self-contained CPU toy path through a saved checkpoint. Put the image path next, with `hypergan[train,image]` or `hypergan[all]`, a folder prerequisite and one working starter. Check dependencies and input paths before writing project files. Test that a failed setup names the missing extra, leaves no new workspace and succeeds on retry after installing it.

## Separate findings for the text-to-image branch

These three issues concern [PR #509](https://github.com/HyperGAN/HyperGAN/pull/509) at `6ba42364`. Both Flowers recipes passed structural validation, and the four tests in `test_text2img_conditional_fwad.py` passed. Neither check exercises the documented sampler against a saved run.

### 7. High · The documented sampler fails on both saved checkpoints

I ran the [sampler's discovery and loading functions](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/scripts/sample_text2img.py#L31-L76) on CPU against the existing runs, without generating images. Both selected `checkpoints/…/state.pt` and raised `KeyError: 'config'`. [Training state](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/checkpoints.py#L154-L174) stores the weights. [EMA extraction](https://github.com/HyperGAN/HyperGAN/blob/ea6e227fbe63b26b0129390d2589ea6ab1316ee7/src/hypergan/checkpoints.py#L1058-L1069) recovers the configuration from metadata. Selecting the root bundle instead would silently move the user back to the last evaluation.

| Saved run | Latest durable step | Root `model.pt` step | Step loaded after EMA extraction |
| --- | ---: | ---: | ---: |
| Match only, `655c9534` | 2,116 | 2,000 | 2,116 |
| Three-way, centered text, `72349d7f` | 1,250 | 1,000 | 1,250 |

Use `hg.resolve_checkpoint(run, "latest")` and `hg.extract_ema_bundle(directory)` in the script. I saved those extracted dictionaries to temporary files and the script loaded both, preserving the centering flag. Test discovery with a newer checkpoint next to an older export, and assert the selected step before encoding prompts.

For the centered run I also verified that this CLI export loads at step 1,250. Pass the file to the sampler with `--checkpoint models/flowers/latest.pt`.

```sh
hypergan export runs/t2i-flowers102-jev3way-centered-128 --checkpoint latest -o models/flowers/latest.pt
```

### 8. High for sharded training · A negative example can equal its positive

The [loader](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/src/hypergan/text2img.py#L188-L257) slices the global batch by rank before choosing `wrong_real`. A one-row slice always maps to itself. In a two-row sequential CPU fixture with distinct classes and colors, flips disabled and `include_wrong_real=True`, one rank swapped the rows correctly. Calling the loader for ranks 0 and 1 with `batch_size=2`, `world_size=2` gave **two self-pairs out of two**. The [mismatch loss](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/examples/text2img-flowers102-jev3way-centered-128.toml#L176-L185) would train against the same matched pair on both sides.

Choose negative image IDs globally before slicing, or reject unsupported local batch sizes. Check image identity when sampling with replacement. Require identical positive and negative row assignments when reassembling shards of a fixed global draw. This was a loader test with simulated ranks. The two single-GPU runs above used larger batches.

### 9. High · A fresh feature install selects a different training formulation

The [guide](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/docs/text-to-image-jev-siglip2.md#L52) associates ParticleGAN 0.17.0 with `unified_v20`. Both saved run manifests record that combination. The [feature branch’s training extra](https://github.com/HyperGAN/HyperGAN/blob/6ba42364e1ff97db02c9e795ca3ec4be99aa2169/pyproject.toml#L29-L34) selects 0.17.x. With the public 0.17.0 package, `hypergan validate FILE --json` resolved **both** Flowers files to `recipe.name = "unified_v19"`. All four feature tests still passed. Using develop’s ParticleGAN 0.18.0 resolved both to `unified_v20`.

Keep develop’s 0.18.x requirement on integration, explicitly select the intended formulation in both examples and assert the resolved recipe name in tests. Record the source revision for the historical 0.17.0 build. Verify exact resume separately before advising users to change dependencies on those runs.

## Windows CI follow-up

**Concurrent evaluation imports can fail while publishing the metric catalog.** The [Windows job on the audited develop commit](https://github.com/HyperGAN/HyperGAN/actions/runs/48925244526/job/150474036763) failed `test_import_scores_without_checkpoint_or_factory_is_atomic_and_idempotent`. Four threads imported the same scores eight times. Windows denied a catalog replacement, then denied the immediate read in the `PermissionError` handler in `evaluation_results.write_catalog`. The [preceding PR job](https://github.com/HyperGAN/HyperGAN/actions/runs/48924571407/job/150471784838) passed on the identical Git tree (`ccc78f28`). The test also passed locally on Linux.

Treat this as an intermittent Windows failure. Add a deterministic test that temporarily denies both replacement and the first read. Retry only transient access errors within a short bound and verify that every caller receives one identical receipt. Preserve errors for conflicting data and persistent permission failures.

## Verification record

The main test environment used Linux, Python 3.12.14, CPU Torch 2.14.0, TorchVision 0.29.0, HNDL 0.18.1, ParticleGAN 0.18.0 and Foldlite DB 0.6.0. Tests imported the installed wheel outside the checkout. The feature tests used an archive of the feature commit with the develop dependencies and separately with ParticleGAN 0.17.0, HNDL 0.18.0 and Foldlite DB 0.5.2. The two saved-run loader checks used the existing Python 3.14 environment with Transformers 5.20.2 and CPU mapping.

| Check | Result |
| --- | --- |
| `uv build`, `twine check --strict`, `uv pip check` | Wheel and sdist passed, both stamped `ea6e227f` and clean. Core and full environments had compatible dependencies. |
| Core wheel, `tests/foundation -m ""` | 1,506 passed, 3 skipped for optional training dependencies. The toy project scaffolded and validated. |
| Fast CPU reference, unit, playbook and end-to-end tests | 2,315 passed across runs, 2 CUDA cases skipped. Of these, 2,313 passed initially. One signal test failed in a background shell that ignored SIGINT and passed in the foreground. The Zstandard case passed separately with `zstandard` 0.26.0. |
| Structural checks with training dependencies | All 5 packaged recipes and all 17 top-level example TOMLs validated. |
| Viewer, reducers and integration | 245 passed together. The one skipped teardown test passed separately with Wasmtime 51.0.0 installed. |
| Browser and frontend | 66 Chromium tests passed with Playwright 1.64.1. All 29 Node tests passed and `npm run check` verified the bundled viewer. |
| Documentation and repository checks | All 16 site tests passed. Strict site verification checked 59 HTML files with zero errors. All 12 repository consistency checks passed. |
| CPU lifecycle and serving | Stopped `gaussian-grid` after step 1 and resumed to step 5. Read all four exports. On zero latents, maximum absolute differences from the Python bundle were 1.49e-8 for ONNX Runtime (four rows) and 1.12e-8 for PT2 (one row). SafeTensors exposed seven tensors and configuration metadata. |

**Scope.** This review covers first use, training, recovery, serving and viewer checks. It excludes GPU and multi-host qualification, paid infrastructure, the heavy CPU reference selection and model-quality experiments. A successful update establishes that the workflow runs. It says little about training quality or convergence.
