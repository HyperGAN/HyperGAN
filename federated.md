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
- **Active (`phase = "active"`)**: Master and all workers train concurrently. Every worker deterministically offsets its data, prior, penalty, noise, and global RNG streams by `worker_id` (and resets stateful dataset permutations) so islands draw independent batches. To avoid thundering-herd sync collisions, round 1 runs `sync_every_steps + (worker_id - 1) * stagger_offset` local steps on worker `worker_id` (bounded modulo `sync_every_steps`), and when time-bounded rounds (`max_round_seconds > 0`) are active, round 1 also applies a deterministic worker-dependent phase shift to its wall-clock cap (with low-discrepancy wrap subdivision for large swarms while still respecting `min_round_steps`) so co-launched time-capped GPUs desynchronize immediately and never convoy; subsequent rounds run the full `sync_every_steps` / `max_round_seconds`.
- **Non-blocking coordinator queue**: The coordinator (`FederatedCoordinatorServer`) handles TCP framing and serialization on per-connection worker threads, caches immutable read-only pre-packed snapshot bytes and pre-encoded header metadata once per `(master_version, strip_opt)` (invalidated cleanly when `master_version` advances) so concurrent `REGISTER`/`POLL_WARMUP`/`SYNC` replies reuse the exact encoded buffer without re-serializing under the GIL, and appends incoming sync requests to a thread-safe FIFO queue (`PendingSync`). Master's training loop drains ready entries between local steps without blocking on slow networks.
- **Stopping (`stop_on`)**:
  - `stop_on = "effective_steps"` (default): total progress is `master_step + federated_merged_steps`.
  - `stop_on = "master_steps"`: total progress counts Master's own steps.
- **Cooldown (`phase = "cooldown"`)**: Once progress reaches `target_steps - cooldown_steps`, Master switches the coordinator to `"cooldown"`. Workers finishing their current round receive `phase = "cooldown"` (or `"stopped"`), deregister cleanly, and write `worker_receipt.json`. Master completes the remaining `cooldown_steps` solo to polish EMA weights before transitioning to `"stopped"`.

---

## Embedding federation in an existing training loop

Use `hypergan.federated.EmbeddedMaster` and `EmbeddedWorker` when the application owns its optimizer, step counter and checkpoints. This single-host API uses the HyperGAN TLS coordinator and delta SGD. The coordinator only binds a numeric loopback address. Use trusted local workers and distribute a fresh random token and the pinned URI through a private channel. An allocation label identifies a slot for accounting and revocation. Anyone with the run token can claim a new label, so keep this API off external networks.

Give each process a separate model and optimizer. Pass a mapping of named live floating-point trainables with exactly one entry per storage. Exclude frozen weights, buffers, optimizer state and aliases. Compute the same contract locally in each process from the verified frozen model, input cache, recipe, batch size and runtime identity. The handshake checks this value and the tensor names, shapes and dtypes. The host retains responsibility for validating the underlying files.

Run the master and workers concurrently. In the master process, after loading any native checkpoint, use the following pattern.

```python
import secrets
from hypergan.federated import EmbeddedMaster

token = secrets.token_urlsafe(32)
with EmbeddedMaster(
    owner.live_parameters(), contract=contract, token=token,
    step=owner.step, checkpoint=saved_federation, max_workers=2,
) as master:
    announce_privately(master.uri, token)
    while owner.step < target:
        owner.update()
        events = master.advance(step=owner.step)
        save_generation(owner, master.state_dict(), events)
```

The example uses application functions for announcing a private endpoint and saving a complete generation. Set `saved_federation=None` on a fresh run. Call `advance` once per native step, including when no workers are available. It drains ready deltas without waiting for stragglers. Each accepted delta is applied once with outer learning rate 0.5 and polynomial staleness decay. A round based on the last published snapshot has zero lag. Older snapshots are rejected beyond `max_staleness` master steps (default 16). A rejected round earns no credit and receives a fresh snapshot. A delta that leaves the live parameters unchanged after dtype conversion also earns no credit. If a sync times out during a merge, retry that same round without taking another local step. Its sync ID stays reserved until the master finishes. The master returns one record per processed submission, including its sync and allocation IDs, credited steps, lag, delta norm, bytes received and merge status.

In each worker, use independent local sampling streams and a fresh allocation ID. For example, the worker can execute a bounded number of local rounds.

```python
from hypergan.federated import EmbeddedWorker

with EmbeddedWorker(
    owner.live_parameters(), contract=contract, token=token,
    master_uri=uri, allocation_id=allocation_id,
) as worker:
    for _ in range(rounds):
        for _ in range(steps_per_round):
            owner.update()
        result = worker.sync(local_steps=steps_per_round)
        if result["phase"] != "active":
            break
```

Joining copies the latest master trainables into existing storage. Each `sync` blocks until the master drains the worker delta and publishes its updated snapshot. Neither side replaces local optimizer state or advances its own training clock for remote work. Treat a transport error or expired lease as the end of the assignment. Rejoin with a fresh identity. From the master training thread, `master.revoke(allocation_id)` retires a slot and rejects work queued under that label. A zero worker limit provides a master-only control. A background heartbeat renews the worker lease (45 seconds by default) during local updates. A worker that stops making progress is retired at a master boundary once the round exceeds `max_round_seconds` (default 300 seconds). A late submission exceeding this bound receives no credit.

Read `master.status()` for active worker count, queue depth, accepted and rejected syncs, master steps and effective steps. Each round's `start_ms` and `end_ms` belong to the coordinator's monotonic clock. The interval includes state transfer and worker computation through receipt of the delta, excluding time waiting for the master to drain it. It measures elapsed wall time only. Persist events with their matching generation for later attribution.

Commit the native checkpoint and JSON returned by `master.state_dict()` together. The JSON stores counters, revoked labels, a digest of the last published trainables and a metadata checksum. Authenticate the whole checkpoint in the host, since a checksum protects against accidental corruption only. On resume, restore the native model and optimizer first, then pass the matching step and JSON. A changed contract, tensor digest, step or staleness policy fails validation. Resume generates a new coordinator epoch and TLS identity. Issue a new token and allocate fresh workers.

### Requiring a minimum number of accepted worker updates

An embedded host can use `AcceptedSyncGoal` to require both local training and worker contributions. Each worker delta that changes the master parameters counts once in `accepted_syncs`. For example, a merged four-step round adds one accepted sync and four `worker_steps`. Rejections, queued work and duplicate replies add zero accepted syncs. Several workers can cross the threshold in a single `advance`.

Replace the master loop above with the following example. Check the restored counters before the first update, then check again after each complete generation is committed. The limits apply across resumes, so save them with the host recipe.

```python
from hypergan.federated import AcceptedSyncGoal

goal = AcceptedSyncGoal(min_master_steps=100, min_accepted_syncs=200, max_master_steps=300)
while (reason := goal.stop_reason(master.status())) is None:
    owner.update()
    events = master.advance(step=owner.step)
    save_generation(owner, master.state_dict(), events)

if reason == "max_master_steps":
    raise RuntimeError("Master reached its step limit with too few accepted worker updates")
```

`target_met` means both minima were reached, including on the final allowed step. If workers disappear, the master keeps training up to the limit. **`max_master_steps` means the contribution requirement remains unmet.** The host decides how to handle that checkpoint. Neither outcome measures model quality. This optional rule leaves the standalone `stop_on` settings unchanged.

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

- [federated-local-2gpu.toml](https://github.com/HyperGAN/HyperGAN/blob/c667a8eb5d4be43484be6c519d378f53c1d8f1ac/examples/execution/federated-local-2gpu.toml): local 2-GPU separate-process loopback TCP mirror (`role = "local"`, `islands = ["0", "1"]`).
- [federated-master.toml](https://github.com/HyperGAN/HyperGAN/blob/c667a8eb5d4be43484be6c519d378f53c1d8f1ac/examples/execution/federated-master.toml): 2-GPU NCCL Master island serving TCP on `0.0.0.0:29600` (scale to multi-node megaclusters with `execution.nodes > 1` and `execution.rendezvous = "tcp://<node-0>:29500"`).
- [federated-worker.toml](https://github.com/HyperGAN/HyperGAN/blob/c667a8eb5d4be43484be6c519d378f53c1d8f1ac/examples/execution/federated-worker.toml): remote 2-GPU NCCL Worker island connecting to `tcp://127.0.0.1:29600`.

---

## Merge Rules and Optimizer Synchronization

### Built-in merge rules (`merge_rule`)

Let $\Delta = \theta_{\text{worker}} - \theta_{\text{base}}$ be a worker's trainable delta computed over $L$ local steps starting from Master version $v_{\text{base}}$, let staleness be $\tau = \max(0, v_{\text{master}} - v_{\text{base}})$, let $s(\tau) \in (0, 1]$ be the staleness factor, and let $f_{\text{step}} = \min(1, L / X)$ when `step_scale_deltas = true` (else $1$). Optional global L2 norm clipping (`max_delta_norm > 0`) scales the delta before application.

| `merge_rule` | Wire payload | Master outer update | Key knobs | Best for |
| :--- | :--- | :--- | :--- | :--- |
| **`delta_sgd`** *(default)* | `delta` | $\theta \leftarrow \theta + (\eta_{\text{out}} s(\tau) f_{\text{step}})\,\Delta$ | `outer_lr` (`0.5`), `staleness_decay`, `max_delta_norm` | Default robust async GAN merging; zero outer-buffer memory |
| **`delayed_nesterov`** | `delta` | $u \leftarrow \mu u + g,\; \theta \leftarrow \theta + \eta_{\text{out}}(\mu u + g)$ with $g = s(\tau) f_{\text{step}}\,\Delta$ | `outer_lr` (`0.5`), `outer_momentum` (`0.9`), `staleness_decay` | Accelerating outer progress across frequent async syncs (DiLoCo-style per-arrival Nesterov) |
| **`weight_average`** | `weights` | $\theta \leftarrow (1 - \alpha_{\text{eff}})\,\theta + \alpha_{\text{eff}}\,\theta_{\text{worker}}$ with $\alpha_{\text{eff}} = \alpha s(\tau) f_{\text{step}}$ | `mix_alpha` (`0.25`), `staleness_decay` | Conservative FedAsync-style interpolation (strictly masked on `prior_touched_rows`) |
| **`quorum_diloco`** | `delta` | Buffers up to `quorum` submissions (or flushes after `quorum_grace_seconds`), averages deltas with step×staleness weights, applies outer SGD (default $\mu = 0.0$ for GAN saddle-point stability) or Nesterov when `--fed-outer-momentum > 0` | `quorum` (`1`), `quorum_grace_seconds` (`5.0`), `outer_lr`, `outer_momentum` (`0.0`) | Multi-island clusters wanting lower variance than 1-by-1 async merges without full lockstep barriers |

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
| `sync_optimizer_state` | `merge`, `moments_only`, `master`, `local` | `merge` | **`merge`**: recursively blends floating optimizer moments, ParticleGAN step records, and `prior_regularizer` stats (strictly row-masked for particles, keeping monotonic counters/phases/ledgers on Master and re-normalizing unit `*sketch*` vectors). **`moments_only`**: blends Adam/RMS preconditioner moments and masked `prior_regularizer` rows (capped at `opt_blend_cap`) while keeping all ParticleGAN `unified_v18` scalar feedback controllers and step-record subtrees strictly Master-owned. **`master`**: broadcasts Master's optimizer state to workers without merging worker moments. **`local`**: keeps each island's inner optimizer state local (weights/buffers still sync; joiners still warm-start from Master's snapshot). |
| `ema_mode` | `master`, `merge` | `master` | **`master`**: Master maintains the canonical EMA generator centrally. **`merge`**: blends worker EMA generator/prior weights into Master's EMA (row-masked for particles). |
| `wire_dtype` | `float32`, `bfloat16`, `float16` | `float32` | End-to-end wire precision for parameter deltas, outbound Master snapshots (`REGISTER` / `POLL_WARMUP` / `SYNC`), EMA weights, and multi-element (`numel >= 64`) floating optimizer/regularizer moments; scalar counters, small vectors, non-floating tensors, and positive/simplex prototype vectors remain native precision, and Master always upcasts to float32/float64 before merging. |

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
export HYPERGAN_FED_TOKEN="<same secret as master>"
hypergan resume <run_dir>
```

Master persists `federated_state.json` (including the non-secret `federated_config` policy—bearer `token` is **never** written to disk), `manifest.json["federated"]["config"]`, and optional `federated_outer.pt` (`merge_rule.state_dict()`, including outer Nesterov velocity buffers) alongside its checkpoint. Running bare `hypergan resume <run_dir>` (or `hypergan resume <run_dir> --federated master`) automatically restores the saved non-secret swarm policy (`bind`, `tls`, `merge_rule`, `sync_optimizer_state`, `wire_dtype`, `sync_every_steps`, `max_round_seconds`, `stagger_offset`, `heartbeat_interval`, `worker_lease_seconds`, `max_concurrent_transfers`, etc.) while reading `HYPERGAN_FED_TOKEN` from the environment; any explicit `--fed-*` CLI flags override only the specified fields. Resuming skips already-completed warmup, restores `master_version` and `federated_merged_steps`, and immediately accepts workers on the configured bind address.

### AI-agent and programmatic introspection

All `[federated]` fields, types, choices, defaults, and descriptions are exposed without importing PyTorch:

```sh
hypergan schema --section federated --json
hypergan train --help
```

See [configuration](configuration.md) and the [glossary](https://github.com/HyperGAN/HyperGAN/blob/c667a8eb5d4be43484be6c519d378f53c1d8f1ac/GLOSSARY.md) for the complete model-file and execution-profile schemas.

### Run artifacts and telemetry

During federated runs, HyperGAN writes:

- `<run_dir>/federated.json`: live coordinator endpoint (`host`, `port`, `uri`), `phase`, `config_sha256`, `frozen_sha256`, `trainable_bytes`, `excluded_frozen_bytes`, and PID.
- `<run_dir>/manifest.json` (`manifest["federated"]`): durable summary of federated config, counts, and frozen exclusion stats.
- `events.jsonl` / `summary.json` (`federated/*` scalars): `federated/version`, `federated/syncs`, `federated/effective_steps`, `federated/merged_worker_steps`, `federated/active_workers`, `federated/staleness`, `federated/wire_mb_in`, `federated/wire_mb_out`, and `federated/rejected`.
- `<run_dir>/federated-workers/worker-<k>/worker_receipt.json` (or `<worker_run_dir>/worker_receipt.json`): per-worker step count, sync count, wire bytes sent/received, excluded frozen bytes, and exit reason.

### Dual-GPU diagnostic benchmark

[scripts/benchmark_federated_2gpu.py](https://github.com/HyperGAN/HyperGAN/blob/c667a8eb5d4be43484be6c519d378f53c1d8f1ac/scripts/benchmark_federated_2gpu.py) runs a fixed-initialization, equal-`effective_steps`, VRAM-headroom-guarded comparison of `single_gpu` vs `delta_sgd`, `weight_average`, and `delayed_nesterov` (and optionally Inception FID via `--eval-fid`). Inspect the execution plan without allocating GPUs:

```sh
python scripts/benchmark_federated_2gpu.py --plan
python scripts/benchmark_federated_2gpu.py --synthetic --devices cpu,cpu --plan
```

See [scaling benchmark](scaling-benchmark.md) for synchronous NCCL scaling comparisons on the same host class.

---

## Resilient Swarm Mode

HyperGAN's federated runtime is built for unreliable, preemptible cloud spot GPUs as well as dedicated multi-GPU clusters:

- **Heartbeats, in-flight transfer lease protection, and bounded transfer concurrency (`--fed-heartbeat`, `--fed-lease`, `max_concurrent_transfers`)**: Workers send periodic `HEARTBEAT` RPCs (default every `10s`) reporting live step progress and local throughput. Master's background lease sweeper transitions silent workers from `active` → `stale` (after `2 × heartbeat_interval`) → `dropped` (after `worker_lease_seconds`, default `45s`), freeing `node_id` slots and dynamically clamping `quorum_diloco`'s effective quorum to surviving active workers so dead peers never stall the swarm. While a worker has an active in-flight `REGISTER`/`POLL_WARMUP`/`SYNC` RPC (including large WAN snapshot downloads), Master tracks per-worker in-flight RPC counts, refreshes `last_seen` / `lease_deadline` during chunked outbound writes and after transfer completion, and suppresses false lease drops up to a generous dead-socket cap (`>= 300s`). Heavy outbound state frames are serialized through a bounded semaphore (`max_concurrent_transfers = 4` by default) while small control RPCs (`HEARTBEAT`, `STATUS`, `DEREGISTER`, rejections) bypass it immediately, preventing thundering-herd TCP starvation during mass reconnects.
- **Idempotent sync retries and Master restart recovery**: Every worker round carries a deterministic `sync_id` (`<session_id>:<round_seq>`). Master keeps a bounded LRU of applied syncs so if a TCP link drops after Master merges a delta but before the reply reaches the worker, the worker retries with the exact same `sync_id` and receives `duplicate_applied` + the latest Master state instead of double-applying its update. On a non-terminal Master shutdown (operator `SIGTERM`/`SIGINT` for a rolling restart before `training_complete`), Master broadcasts non-terminal `phase = "restarting"` (reserving terminal `phase = "stopped"` strictly for true training completion); workers receiving `phase = "restarting"` on `HEARTBEAT`, `SYNC`, `POLL_WARMUP`, or `REGISTER` stay alive and enter reconnect/re-register backoff up to `--fed-reconnect-max` (default `600s`; exiting cleanly with `master_restarting` only if `reconnect_max_seconds <= 0`). When Master resumes with a fresh `coordinator_epoch` (or if a worker's lease expired mid-outage), Master replies with `re_register_required` and the worker waits a small random jitter (up to `2s`, scaled with heartbeat interval), transparently re-registers (incrementing `stream_epoch` so RNG streams offset by `stream_epoch * 7919` and never replay step-0 data batches), pulls a fresh snapshot, and resumes training.
- **Spot preemption weights-only fast-flush (`SIGTERM`)**: When a cloud provider sends `SIGTERM` before reclaiming a spot GPU, the worker intercepts the signal and—if at least `min_flush_steps` (default `5`) local steps completed—extracts strictly parameter/buffer/EMA deltas (`include_optimizer=False`, omitting optimizer moments) and sends one fast `SYNC` with `final_flush=True, want_state=False` bounded by `preemption_flush_timeout` (default `20s`), skips downloading the reply state, and writes `worker_receipt.json` cleanly before exiting. Master merges weights-only preemption payloads cleanly across all merge rules and optimizer sync modes while preserving Master's optimizer state intact.
- **Worker lifecycle logging and GPU event telemetry**: Workers emit concise, flushed single-line `[hypergan-worker]` lifecycle logs to `stderr` (register, warmup complete, sync merged/rejected, reconnect backoff, re-register, preemption flush, and exit; suppressed via `--quiet` while keeping `--json` stdout pure JSON). Coordinator and Observatory swarm events (`worker_deregistered`, `worker_dropped`, `worker_quarantined`, `worker_stale`) include `gpu_name` and `gpu_count` in `federated.json` and `events.jsonl`.
- **Fresh late-join snapshots and bounded stagger**: When a worker joins after Master has advanced more than `max_snapshot_lag` steps (default `25`) past the cached snapshot, Master refreshes the snapshot before completing registration and assigns a bounded initial stagger strictly `< sync_every_steps`.

---

## Heterogeneous Cloud Workers and Outlier Guards

Swarm mode lets mixed GPUs (for example, a T4 running `float32` with batch size 16 alongside an A6000 running `bf16_channels_last` with batch size 64) train the same model safely:

- **3-tier handshake contracts**: By default (`strict_config_parity = false`), Master validates three independent digests on `REGISTER`:
  1. `model_contract_sha256` (Tier-1): pins architecture, prior formulation, optimizer hyperparameters, objectives, and step-dependent schedules while ignoring host-local placement/tuning keys (`data`, `sampling`, `training.device`, `training.backend`, `training.batch_size`, `training.precision`, and `training.steps` when LR is constant).
  2. `frozen_sha256`: pins exact raw bytes of every frozen weight, frozen buffer, and frozen particle cloud.
  3. `data_contract_sha256` (Tier-2): hashes `data_contract(...)["identity"]` so workers with relocated dataset directories (`--data-root /mnt/fast/data`) match while any image byte, split, resolution, or preprocessing mismatch is rejected. Pass `--fed-strict-config` to enforce exact legacy `config_sha256` parity instead.
- **Time-bounded rounds and work-conserving heterogeneous math**: Setting `--fed-max-round-seconds` (with `--fed-min-round-steps`, default `5`) caps slow GPUs by wall-clock time so they sync at the same cadence as fast GPUs without accumulating high staleness. Merge rules compute the work ratio $w_{\text{ratio}} = \frac{L \cdot B_w}{X \cdot B_m}$, report `batch_normalized_steps`, scale parameter deltas via `--fed-step-scale-mode` (`auto` selects `sqrt` when `max_round_seconds > 0`, preserving exact `linear` legacy behavior when `0`; explicit `linear`, `sqrt`, or `none` are also supported), keep absolute-state blend alphas (`buffers`, `ema`, `optimizers`) linearly work-scaled, and apply fractional outer velocity decay $\mu_{\text{eff}} = \mu^{\min(1, L/X)}$ in `delayed_nesterov` so short time-capped rounds do not over-decay momentum.
- **`moments_only` controller protection (`unified_v18`)**: Use `--fed-opt-sync moments_only` (also applied automatically when a heterogeneous-batch or heterogeneous-precision worker submits to a `merge` Master) to blend Adam/preconditioner moment tensors and masked `prior_regularizer` rows (`row_m`, `row_v`, `row_n`, capped at `opt_blend_cap`) while keeping all ParticleGAN `unified_v18` scalar feedback controllers (`ema_func_gain`, `g_func_gain`, `ema_margin`, `p_mem`, `ds_drop`, `thermal_scale`, `constraint_geometry`, `proto_w`, `record`, etc.) strictly Master-owned.
- **4-stage Byzantine & flaky-GPU guard (`SwarmSubmissionGuard`)**:
  1. **Pre-unpack `round_metrics` gate**: rejects submissions reporting `nan_steps > 0`, non-finite loss/GP scalars, or GP spikes—gating round-mean GP (`gp_mean`) against `threshold = max_gp_spike_ratio * max(master_ema_gp, 1.0)` plus a `10×` catastrophic single-step `gp_max` ceiling (`10 * threshold`, tolerating normal heavy-tailed single-batch R1 noise while catching genuine explosions; legacy callers sending only `gp_max` keep the direct `gp_max > threshold` check).
  2. **Per-component step-normalized rolling MAD guard (`--fed-outlier-mad`)**: tracks rolling log-norm windows (`r_c = ||Δ_c||_2 / sqrt(max(1, L))`) independently for `generator`, `critic`, `prior`, `other`, and `all` (bootstrapped by Master's own local warmup norms). Moderate spikes above `outlier_soft_sigma` (`3.5`) are soft-clipped; severe spikes above `outlier_mad_sigma` (`5.0`) are hard-rejected.
  3. **Probation and auto-quarantine (`--fed-strike-limit`)**: a rejection halves that worker's `trust_weight` to `0.5` for 2 probation rounds; hitting `worker_strike_limit` (default `3`) consecutive rejections—or >50% rejection rate over `max(6, 2 * worker_strike_limit)` submissions—auto-quarantines the worker.
  4. **Trimmed-mean quorum (`--fed-quorum-agg trimmed_mean`)**: under `quorum_diloco`, drops the single highest-delta-norm submission whenever a quorum batch has 3 or more arrivals.

---

## Running on Cheap Cloud GPUs (`tls://` and `hypergan join`)

### Direct TLS with SHA-256 certificate pinning

Enable `--fed-tls auto` on Master to generate an ephemeral self-signed X.509 certificate and print its SHA-256 pin (or supply your own PEM files with `--fed-tls cert --fed-tls-cert cert.pem --fed-tls-key key.pem`):

```sh
# On Master (exposes TCP/TLS on port 29600)
export HYPERGAN_FED_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
hypergan train model.toml \
  --devices 0 \
  --federated master \
  --fed-bind 0.0.0.0:29600 \
  --fed-tls auto \
  --fed-opt-sync moments_only \
  --fed-max-round-seconds 60 \
  --fed-heartbeat 10 \
  --fed-lease 45 \
  --steps 50000
```

Workers verify the Master's peer certificate DER SHA-256 in constant time *before* transmitting bearer tokens or tensor frames. If a host sits behind NAT or a firewall, forward the coordinator port externally with standard tools outside HyperGAN (for example `ssh -R 29600:127.0.0.1:29600`, Tailscale, WireGuard, or a cloud provider's TCP port mapping like RunPod/Vast.ai TCP proxies).

### One-line worker onboarding with `hypergan join`

Remote workers do not need a local copy of `model.toml`—`hypergan join` fetches the resolved contract over `FETCH_CONTRACT`, applies local hardware/dataset overrides, and starts training immediately:

```sh
# On a cheap spot GPU (e.g. T4 running float32, batch 16, local dataset copy)
export HYPERGAN_FED_TOKEN="<same secret as master>"
hypergan join "tls://<master-host>:29600?pin=sha256:<64hex>" \
  --devices 0 \
  --batch-size 16 \
  --precision float32 \
  --data-root /workspace/datasets/cifar10 \
  --label spot-t4-01 \
  --max-round-seconds 60
# On a multi-GPU node (e.g. 4× PCIe GPUs using intra-island local-SGD parameter averaging every 8 steps)
hypergan join "tls://<master-host>:29600?pin=sha256:<64hex>" \
  --devices 0,1,2,3 \
  --strategy parameter_average \
  --island-sync-every 8 \
  --label pcie-4gpu-01
```

- **Intra-island aggregation (`--strategy`, `--island-sync-every`)**: When joining with multiple local devices (`-d 0,1,2,3` or `-d cpu,cpu`), pass `--strategy {gradient_allreduce,parameter_average,pseudo_gradient}` (default `gradient_allreduce`) and optional `--island-sync-every K` (default `8` for local-SGD strategies; must be `1` for `gradient_allreduce`) to configure the replicated island's `aggregation` table (`strategy` + `sync_every_steps`).
- **Security (`--trust-remote-config`)**: Before constructing any model or dataset from the fetched contract, `validate_remote_contract_config` allows built-in component/objective/data IDs (`hndl`, `mlp`, `linear`, `identity`, `reuse`, `mse`, `l1`, `gaussian_grid`, `paired_linear`, `image_folder`) and `hypergan.*` modules, and refuses arbitrary third-party `module:object` import paths unless `--trust-remote-config` is explicitly passed.

---

## Observatory Swarm Dashboard

When the Web Observatory viewer is enabled on Master, federated runs automatically expose a live **Swarm** section alongside Learning Curves and Evaluations (for detached cloud Masters without local browser access, stream the Master's run directory—including live `federated.json` Swarm telemetry—to a local Observatory via `--mirror`; see [Detached remote mirror](remote-mirror.md)):

- **Live Swarm endpoint & SSE**: Master updates `<run_dir>/federated.json` (served at `GET /api/v1/runs/{run_id}/federated` and pushed via coalescable SSE `'federated'` events) with coordinator phase, `summary`, `master` stats, `guard` MAD thresholds, `recent_events`, and the live `workers` roster.
- **Swarm topology & KPIs**: Tracks total active GPUs (`federated/total_gpus`), active islands, effective steps vs Master steps, trailing effective throughput (`federated/effective_steps_per_second`) and speedup vs Master (`federated/speedup_ratio`, smoothed over a trailing window of at least two `sync_every_steps` cycles, bounded to `[25, 1000]` samples), pending queue depth (`federated/queue_depth`), dropped/quarantined worker counts (`federated/workers_dropped`, `federated/workers_quarantined`), and mean worker RTT (`federated/mean_worker_rtt_ms`).
- **Live Worker Roster & Scatter Charts**: Displays per-worker GPU model/count, precision, batch size, state pill (`warmup`, `training`, `syncing`, `stale`, `dropped`, `deregistered`, `quarantined`), round progress, local `it/s`, heartbeat/lease age, RTT, staleness $\tau$, last $\Delta$-norm, accepted/rejected counts, and wire MB, plus inline per-worker $\Delta$-norm outlier scatter and staleness/speed charts.
- **Chart event markers**: Toggle **Swarm markers** (`off`, `churn`, `all`) in the chart controls to overlay vertical join, drop, rejection, quarantine, and merge markers directly on Learning Curves and Evaluation charts.

---

## Security and Fault Tolerance

- **Zero-pickle wire protocol (`HGFD` v1)**: Every TCP message uses an explicit binary envelope: `[4B magic "HGFD"][2B version][4B header_len][UTF-8 JSON header][8B blob_len][raw contiguous tensor bytes][32B SHA-256]`. Python `pickle` is never invoked anywhere in transport or state serialization.
- **Pre-allocation size guard**: `max_payload_bytes` (default `2 GiB`) is validated against `header_len` and `blob_len` *before* allocating frame buffers, preventing memory exhaustion from malformed headers.
- **Per-frame SHA-256 integrity**: Every frame carries a trailing SHA-256 digest covering prefix, JSON header, blob length, and tensor bytes, verified in constant time via `hmac.compare_digest`.
- **Constant-time bearer auth (`HYPERGAN_FED_TOKEN`)**: When a token is configured via `HYPERGAN_FED_TOKEN` (or `federated.token`), every RPC validates `auth_token` using `hmac.compare_digest`. Prefer the environment variable over `--fed-token` so secrets stay out of command-line arguments and logs. In `--federated local` mode, HyperGAN generates a fresh ephemeral token automatically and passes it strictly via environment variable.
- **Handshake parity**: `REGISTER` rejects any worker whose `config_sha256` or `frozen_sha256` differs from Master before exchanging tensors.
- **Worker dropout and late-join resilience**: Workers are decoupled from Master's training loop. If a worker crashes or disconnects mid-run, Master and remaining workers finish cleanly (set `fail_on_worker_error = true` / `--fed-fail-on-worker-error` to abort immediately on worker failures). New workers can join at any `master_version >= 1`, pull the latest Master state, and contribute immediately.
- **Non-finite payload rejection**: Master recursively checks every incoming dense delta, sparse particle row, buffer, EMA tensor, optimizer state, and `prior_regularizer` entry for NaN/Inf before mutating any state. Corrupted submissions are rejected (`federated/rejected` increments), Master stays completely unmutated, and Master replies with its healthy state so the worker recovers on the next round.
