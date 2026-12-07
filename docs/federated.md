# Hierarchical Asynchronous Federated Training

HyperGAN supports hierarchical asynchronous federated training across independent GPUs, heterogeneous hosts, or multi-GPU/multi-node megacluster islands over plain TCP. One active **Master** island owns the run directory, checkpoints, previews, evaluations, and a non-blocking binary TCP coordinator; one or more **Worker** islands train in parallel on independent data streams and periodically exchange trainable-only weight deltas (or weights) with the Master.

Unlike synchronous data parallelism ([distributed numerical groundwork](distributed.md), [replicated CUDA training](replicated-cuda.md)), federated islands do not all-reduce gradients every step and do not stall on slow or dropped peers. Each island can itself be a single device (`SingleDeviceIsland`) or a fast intra-island NCCL/Gloo cluster (`ReplicatedIsland`), combining synchronous intra-island scaling with asynchronous inter-island federation.

---

## Architecture and Lifecycle

```text
Master island (owns run_dir, checkpoints, EMA, evals, TCP coordinator)
  1. Warmup (master-only, `warmup_steps`)  ──► Workers connect (`REGISTER`) & wait (`POLL_WARMUP`)
  2. Broadcast `v0` (trainable-only)       ──► Workers pull `v0`, seed RNGs by `worker_id`
  3. Parallel staggered training           ◄── Worker k trains `X + (k-1)*stagger_offset` (round 1),
                                               then `X = sync_every_steps` steps per round
  4. Non-blocking TCP FIFO queue           ◄── Worker sends zero-pickle `SYNC` frame (`HGFD` v1)
  5. Outer merge & reply                   ──► Master drains queue between local steps, validates
                                               finiteness, applies `merge_rule` + prior row mask,
                                               increments `master_version`, returns latest state
  6. Optional solo cooldown                ──► Master sets `phase = "cooldown"`, workers exit cleanly
                                               and write `worker_receipt.json`; Master runs
                                               `cooldown_steps` solo steps, then `phase = "stopped"`
```

### Phase transitions and stopping

- **Warmup (`phase = "warmup"`)**: Master runs `warmup_steps` local updates solo so critic/generator dynamics and optimizer moments stabilize before branching. Workers that connect early register with `config_sha256` and `frozen_sha256` and long-poll `POLL_WARMUP` without burning GPU steps. When `warmup_steps = 0` (or when resuming past warmup), Master publishes `v0` and enters `"active"` immediately.
- **Active (`phase = "active"`)**: Master and all workers train concurrently. Every worker deterministically offsets its data, prior, penalty, noise, and global RNG streams by `worker_id` (and resets stateful dataset permutations) so islands draw independent batches. To avoid thundering-herd sync collisions, round 1 runs `sync_every_steps + (worker_id - 1) * stagger_offset` local steps on worker `worker_id`; subsequent rounds run `sync_every_steps`.
- **Non-blocking coordinator queue**: The coordinator (`FederatedCoordinatorServer`) handles TCP framing and serialization on per-connection worker threads and appends incoming sync requests to a thread-safe FIFO queue (`PendingSync`). Master's training loop drains ready entries between local steps without blocking on slow networks.
- **Stopping (`stop_on`)**:
  - `stop_on = "effective_steps"` (default): total progress is `master_step + federated_merged_steps`.
  - `stop_on = "master_steps"`: total progress counts Master's own steps.
- **Cooldown (`phase = "cooldown"`)**: Once progress reaches `target_steps - cooldown_steps`, Master switches the coordinator to `"cooldown"`. Workers finishing their current round receive `phase = "cooldown"` (or `"stopped"`), deregister cleanly, and write `worker_receipt.json`. Master completes the remaining `cooldown_steps` solo to polish EMA weights before transitioning to `"stopped"`.

---

## Frozen-Weight Exclusion and Prior Participation Masking

### Zero frozen bytes on the wire (`frozen_sha256`)

Modern HyperGAN recipes frequently pair compact trainable heads with large frozen feature extractors (for example, `examples/cifar10-pure-transformer-dinov3-nonorm.toml` pairs a 10.90M generator and 5.05M critic head with a frozen 21.60M DINOv3 ViT-S/16 backbone). Transmitting frozen backbones wastes bandwidth and risks silent drift.

`FederatedStateSpec` partitions model and optimizer state strictly before extraction:

- **Excluded (0 wire bytes)**: every parameter with `requires_grad = False`, every buffer inside a frozen submodule or `Pretrained` subtree, frozen particle clouds, and frozen keys inside critic EMA copies (`regularizer["ema"]`).
- **Verified once at handshake**: `compute_frozen_digest` computes a deterministic SHA-256 hex digest (`frozen_sha256`) over all frozen parameter and buffer names, shapes, dtypes, and raw bytes. Master rejects any worker whose `config_sha256` or `frozen_sha256` disagrees during `REGISTER`.
- **Auditable savings**: Master's `federated.json`, `manifest.json["federated"]`, and each worker's `worker_receipt.json` report `trainable_bytes` and `excluded_frozen_bytes`.

### Prior participation masking (`prior_touched_rows`)

Learned particle tables (`[prior] kind = "particles"` or `"mog"`, e.g. `16,384 × 128`) are sparse per sync window: during `sync_every_steps`, a worker samples and updates only a subset of particle rows.

Naive federated averaging or outer momentum causes **untouched-row drag**:

- Under `weight_average`, blending an untouched worker row with Master pulls Master's particle back toward the stale snapshot `v_base` that the worker started from.
- Under `delayed_nesterov` / `quorum_diloco`, decaying outer velocity on untouched rows erodes momentum accumulated by other islands.
- Under `sync_optimizer_state = "merge"`, blending per-particle Adam moments (`exp_avg`, `exp_avg_sq`) or ParticleGAN per-row regularizer buffers (`row_m`, `row_v`, `row_n`) across untouched rows corrupts statistics for unvisited particles.

HyperGAN eliminates this drag across every merge rule:

1. **Exact row tracking**: `compute_touched_prior_rows` records the exact sorted `int64` row indices (`prior_touched_rows`) that changed (or became non-finite) between the worker's `base_state` and current state.
2. **Automatic sparse wire encoding**: in `compute_delta`, whenever strictly fewer than 50% of particle rows changed, HyperGAN transmits only `(touched_indices, delta_rows)` (`sparse_delta_params`) instead of the dense particle table.
3. **Strict masked updates**: across `delta_sgd`, `delayed_nesterov`, `weight_average`, and `quorum_diloco`, only rows in `prior_touched_rows` are updated in `prior.z`, outer Nesterov velocity buffers, EMA particle tables, per-particle optimizer moments, and `prior_regularizer` per-row tensors. Untouched rows remain bit-for-bit identical on Master.
4. **Per-row participating-worker normalization**: in `quorum_diloco`, each particle row is averaged over only the workers in the quorum that actually touched that row, so non-participating workers never dilute another island's update. Non-particle subtrees (`ema`, `chart_state`, `atlas`, `record`, quantizer/chart prototypes) are explicitly exempt from row masking so they blend densely even if a layer width happens to equal `num_particles`.

---

## Hierarchical Megacluster Islands

Federated training composes orthogonally with HyperGAN's intra-island trainers through the `IslandBackend` abstraction:

| Island backend | Wraps | Intra-island sync | Use case |
| :--- | :--- | :--- | :--- |
| `SingleDeviceIsland` | `SingleProcessExecution` (`ReferenceTrainer`) | None (1 GPU or CPU) | Single-GPU workers, heterogeneous workstations, local 2-GPU loopback mirror |
| `ReplicatedIsland` | `ReplicatedExecution` (`ReplicatedTrainer`) | Fast NCCL (CUDA) or Gloo (CPU) | Multi-GPU node or multi-node megacluster acting as one federated island |

Inside a `ReplicatedIsland`:

- On **extract** (`fed-extract`), if intra-island local-SGD aggregation is unsynced, replicas synchronize first; rank 0 extracts strictly trainable state and hands it to the federated coordinator/client.
- On **apply** (`fed-apply`), rank 0 applies the merged `TrainableState` and broadcasts trainable parameters, mutable buffers, optimizer moments, regularizer records, `prior_regularizer`, and optional EMA/step across the island's NCCL/Gloo process group so all intra-island ranks stay bit-identical.
- On **seed** (`fed-seed`), the island offsets its shared intra-island data stream by `worker_id` while keeping per-rank prior/penalty/noise RNGs distinct.

Ready-to-use profiles live in `examples/execution/` (see [execution profiles](execution-profiles.md)):

- [federated-local-2gpu.toml](../examples/execution/federated-local-2gpu.toml): local 2-GPU separate-process loopback TCP mirror (`role = "local"`, `islands = ["0", "1"]`).
- [federated-master.toml](../examples/execution/federated-master.toml): 2-GPU NCCL Master island serving TCP on `0.0.0.0:29600` (scale to multi-node megaclusters with `execution.nodes > 1` and `execution.rendezvous = "tcp://<node-0>:29500"`).
- [federated-worker.toml](../examples/execution/federated-worker.toml): remote 2-GPU NCCL Worker island connecting to `tcp://127.0.0.1:29600`.

---

## Merge Rules and Optimizer Synchronization

### Built-in merge rules (`merge_rule`)

Let $\Delta = \theta_{\text{worker}} - \theta_{\text{base}}$ be a worker's trainable delta computed over $L$ local steps starting from Master version $v_{\text{base}}$, let staleness be $\tau = \max(0, v_{\text{master}} - v_{\text{base}})$, let $s(\tau) \in (0, 1]$ be the staleness factor, and let $f_{\text{step}} = \min(1, L / X)$ when `step_scale_deltas = true` (else $1$). Optional global L2 norm clipping (`max_delta_norm > 0`) scales the delta before application.

| `merge_rule` | Wire payload | Master outer update | Key knobs | Best for |
| :--- | :--- | :--- | :--- | :--- |
| **`delta_sgd`** *(default)* | `delta` | $\theta \leftarrow \theta + (\eta_{\text{out}} s(\tau) f_{\text{step}})\,\Delta$ | `outer_lr` (`0.5`), `staleness_decay`, `max_delta_norm` | Default robust async GAN merging; zero outer-buffer memory |
| **`delayed_nesterov`** | `delta` | $u \leftarrow \mu u + g,\; \theta \leftarrow \theta + \eta_{\text{out}}(\mu u + g)$ with $g = s(\tau) f_{\text{step}}\,\Delta$ | `outer_lr` (`0.5`), `outer_momentum` (`0.9`), `staleness_decay` | Accelerating outer progress across frequent async syncs (DiLoCo-style per-arrival Nesterov) |
| **`weight_average`** | `weights` | $\theta \leftarrow (1 - \alpha_{\text{eff}})\,\theta + \alpha_{\text{eff}}\,\theta_{\text{worker}}$ with $\alpha_{\text{eff}} = \alpha s(\tau) f_{\text{step}}$ | `mix_alpha` (`0.25`), `staleness_decay` | Conservative FedAsync-style interpolation (strictly masked on `prior_touched_rows`) |
| **`quorum_diloco`** | `delta` | Buffers up to `quorum` submissions (or flushes after `quorum_grace_seconds`), averages deltas with step×staleness weights, applies outer Nesterov (or SGD if $\mu = 0$) | `quorum` (`1`), `quorum_grace_seconds` (`5.0`), `outer_lr`, `outer_momentum` | Multi-island clusters wanting lower variance than 1-by-1 async merges without full lockstep barriers |

Custom merge rules can also be registered programmatically via `register_federated_merge_rule(name, cls)` (which registers the name for config validation automatically).

### Staleness weighting (`staleness_decay`)

| Mode | Formula for lag $\tau = \max(0, v_{\text{master}} - v_{\text{base}})$ | Knobs |
| :--- | :--- | :--- |
| `constant` | $s(\tau) = 1$ | — |
| `polynomial` *(default)* | $s(\tau) = (1 + \tau)^{-p}$ | `staleness_exponent` $p$ (default `0.5`) |
| `hinge` | $s(\tau) = 1$ for $\tau \le h$, else $(1 + (\tau - h))^{-p}$ | `staleness_hinge` $h$ (default `2`), `staleness_exponent` $p$ |

### Optimizer state, EMA, and wire precision

| Option | Choices | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `sync_optimizer_state` | `merge`, `master`, `local` | `merge` | **`merge`**: recursively blends floating optimizer moments, ParticleGAN step records, and `prior_regularizer` stats (strictly row-masked for particles, keeping monotonic counters/phases/ledgers on Master and re-normalizing unit `*sketch*` vectors). **`master`**: broadcasts Master's optimizer state to workers without merging worker moments. **`local`**: keeps each island's inner optimizer state local (weights/buffers still sync). |
| `ema_mode` | `master`, `merge` | `master` | **`master`**: Master maintains the canonical EMA generator centrally. **`merge`**: blends worker EMA generator/prior weights into Master's EMA (row-masked for particles). |
| `wire_dtype` | `float32`, `bfloat16`, `float16` | `float32` | Serialization precision for parameter deltas on the wire; Master always accumulates merges in float32/float64. |

---

## CLI Quickstart and Schema Introspection

### Local 2-GPU loopback TCP mirror

`--federated local` spawns real separate OS processes (Master on island 0, Workers on islands `1..K-1`) with isolated `CUDA_VISIBLE_DEVICES`, a fresh ephemeral `HYPERGAN_FED_TOKEN` passed via environment variable, and real loopback TCP (`127.0.0.1:0`), mirroring multi-machine training on a single workstation:

```sh
hypergan train examples/cifar10-pure-transformer-dinov3-nonorm.toml \
  --set defaults=particlegan:unified_v18 \
  --devices 0,1 \
  --federated local \
  --fed-merge delta_sgd \
  --fed-warmup 200 \
  --fed-sync-every 100 \
  --fed-stagger 25 \
  --fed-cooldown 100 \
  --steps 10000
```

Multi-GPU local islands or CPU smoke tests use `--fed-islands` with `;`-separated island groupings:

```sh
# Two 2-GPU NCCL islands on a 4-GPU host
hypergan train model.toml --federated local --fed-islands "0,1;2,3" --fed-merge delayed_nesterov

# Two isolated CPU processes over real loopback TCP
hypergan train model.toml --federated local --fed-islands "cpu;cpu" --steps 50
```

Or launch directly with an execution profile:

```sh
hypergan train examples/cifar10-pure-transformer-dinov3-nonorm.toml \
  --profile examples/execution/federated-local-2gpu.toml \
  --steps 10000
```

### Multi-machine Master and Worker launch

Set a shared bearer secret via `HYPERGAN_FED_TOKEN` (never pass tokens on the CLI where process tables are visible to other users):

```sh
# On Master host (single GPU, or add `--devices 0,1` for a ReplicatedIsland master)
export HYPERGAN_FED_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
hypergan train model.toml \
  --devices 0,1 \
  --federated master \
  --fed-bind 0.0.0.0:29600 \
  --fed-warmup 200 \
  --fed-sync-every 100 \
  --fed-cooldown 100 \
  --fed-merge delta_sgd \
  --steps 50000
```

```sh
# On each Worker host (single GPU or multi-GPU `--devices 0,1`)
export HYPERGAN_FED_TOKEN="<same secret as master>"
hypergan train model.toml \
  --devices 0 \
  --federated worker \
  --fed-master tcp://<master-host>:29600 \
  --fed-sync-every 100 \
  --fed-stagger 25
```

### Resuming a federated Master

```sh
hypergan resume <run_dir> --federated master --fed-bind 0.0.0.0:29600
```

Master persists `federated_state.json` and optional `federated_outer.pt` (`merge_rule.state_dict()`, including outer Nesterov velocity buffers) alongside its checkpoint. Resuming skips already-completed warmup, restores `master_version` and `federated_merged_steps`, and immediately accepts workers on the configured bind address.

### AI-agent and programmatic introspection

All `[federated]` fields, types, choices, defaults, and descriptions are exposed without importing PyTorch:

```sh
hypergan schema --section federated --json
hypergan train --help
```

See [configuration](configuration.md) and the [glossary](../GLOSSARY.md) for the complete model-file and execution-profile schemas.

### Run artifacts and telemetry

During federated runs, HyperGAN writes:

- `<run_dir>/federated.json`: live coordinator endpoint (`host`, `port`, `uri`), `phase`, `config_sha256`, `frozen_sha256`, `trainable_bytes`, `excluded_frozen_bytes`, and PID.
- `<run_dir>/manifest.json` (`manifest["federated"]`): durable summary of federated config, counts, and frozen exclusion stats.
- `events.jsonl` / `summary.json` (`federated/*` scalars): `federated/version`, `federated/syncs`, `federated/effective_steps`, `federated/merged_worker_steps`, `federated/active_workers`, `federated/staleness`, `federated/wire_mb_in`, `federated/wire_mb_out`, and `federated/rejected`.
- `<run_dir>/federated-workers/worker-<k>/worker_receipt.json` (or `<worker_run_dir>/worker_receipt.json`): per-worker step count, sync count, wire bytes sent/received, excluded frozen bytes, and exit reason.

### Dual-GPU diagnostic benchmark

[scripts/benchmark_federated_2gpu.py](../scripts/benchmark_federated_2gpu.py) runs a fixed-initialization, equal-`effective_steps`, VRAM-headroom-guarded comparison of `single_gpu` vs `delta_sgd`, `weight_average`, and `delayed_nesterov` (and optionally Inception FID via `--eval-fid`). Inspect the execution plan without allocating GPUs:

```sh
python scripts/benchmark_federated_2gpu.py --plan
python scripts/benchmark_federated_2gpu.py --synthetic --devices cpu,cpu --plan
```

See [scaling benchmark](scaling-benchmark.md) for synchronous NCCL scaling comparisons on the same host class.

---

## Security and Fault Tolerance

- **Zero-pickle wire protocol (`HGFD` v1)**: Every TCP message uses an explicit binary envelope: `[4B magic "HGFD"][2B version][4B header_len][UTF-8 JSON header][8B blob_len][raw contiguous tensor bytes][32B SHA-256]`. Python `pickle` is never invoked anywhere in transport or state serialization.
- **Pre-allocation size guard**: `max_payload_bytes` (default `2 GiB`) is validated against `header_len` and `blob_len` *before* allocating frame buffers, preventing memory exhaustion from malformed headers.
- **Per-frame SHA-256 integrity**: Every frame carries a trailing SHA-256 digest covering prefix, JSON header, blob length, and tensor bytes, verified in constant time via `hmac.compare_digest`.
- **Constant-time bearer auth (`HYPERGAN_FED_TOKEN`)**: When a token is configured via `HYPERGAN_FED_TOKEN` (or `federated.token`), every RPC validates `auth_token` using `hmac.compare_digest`. Prefer the environment variable over `--fed-token` so secrets stay out of command-line arguments and logs. In `--federated local` mode, HyperGAN generates a fresh ephemeral token automatically and passes it strictly via environment variable.
- **Handshake parity**: `REGISTER` rejects any worker whose `config_sha256` or `frozen_sha256` differs from Master before exchanging tensors.
- **Worker dropout and late-join resilience**: Workers are decoupled from Master's training loop. If a worker crashes or disconnects mid-run, Master and remaining workers finish cleanly (set `fail_on_worker_error = true` / `--fed-fail-on-worker-error` to abort immediately on worker failures). New workers can join at any `master_version >= 1`, pull the latest Master state, and contribute immediately.
- **Non-finite payload rejection**: Master recursively checks every incoming dense delta, sparse particle row, buffer, EMA tensor, optimizer state, and `prior_regularizer` entry for NaN/Inf before mutating any state. Corrupted submissions are rejected (`federated/rejected` increments), Master stays completely unmutated, and Master replies with its healthy state so the worker recovers on the next round.
