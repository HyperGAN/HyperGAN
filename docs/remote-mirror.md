# Detached Remote Mirror (`hypergan mirror`)

HyperGAN Mirror decouples **where training runs** (for example, a remote Google Colab GPU, cloud VM, or federated Master) from **where runs are stored and observed** (your laptop, workstation, or team server). A remote Master streams live metrics, previews, snapshot evaluations, checkpoints, and control acknowledgements outbound over HTTP(S) into a local `hypergan mirror` process, which materializes a byte-faithful local `runs/` directory immediately readable by `hypergan view`, `hypergan ps`, `hypergan status`, `hypergan compare`, `hypergan build`, and `hypergan resume`.

---

## Architecture & Composable Topologies

HyperGAN separates detached remote training into three independent, composable components:

1. **Master (`hypergan train` / `hypergan resume --mirror <URL>`)**: Runs training (single-GPU, multi-GPU replicated, or `--federated master`) and embeds a non-blocking, stdlib-only **Mirror Uplink** (`MirrorPublisher`) pushing outbound over HTTP(S). Requires **zero inbound ports** on the training host.
2. **Mirror (`hypergan mirror [root]`, default port `8766`)**: Authenticates outbound Master streams, materializes byte-exact local run directories under `runs_root`, manages liveness leases (`.run.lock` + `mirror.json`), drives Foldlite DB projections, relays browser/CLI control actions back to Masters, and serves an authenticated **Mirror Feed API** for downstream mirrors.
3. **Web Observatory (`hypergan view [root]`, default `127.0.0.1:8765`)**: Stays Torch-free and loopback-only, live-streaming mirrored runs via SSE and the WebAssembly reducer.

### 2-Tier Direct Mirror (Colab / Cloud GPU -> Local Workstation)

```text
Remote Master (Colab / Cloud GPU)             Local Workstation / Server
┌──────────────────────────────────┐          ┌──────────────────────────────────┐
│ hypergan train model.toml        │          │ hypergan mirror runs/            │
│   --mirror https://mirror...     │  HTTPS   │   --port 8766 --auth token       │
│                                  │ ═══════► │   └─ RunRecorder -> runs/<id>/   │
│  Lane 1: events, state, controls │ (outbound│   └─ Foldlite DB Projector       │
│  Lane 2: previews, checkpoints   │   only)  └───────────────┬──────────────────┘
└──────────────────────────────────┘                          │ local runs/
                                                              ▼
                                              ┌──────────────────────────────────┐
                                              │ hypergan view runs/              │
                                              │   127.0.0.1:8765 (loopback-only) │
                                              └──────────────────────────────────┘
```

### 3-Tier Relay & Multi-Viewer Fan-Out (`--from <URL>`)

```mermaid
flowchart LR
    M["Remote Master (Colab / Cloud GPU)\nhypergan train --mirror https://vps.example.com"]
    V["VPS Mirror\nhypergan mirror /srv/runs --port 8766 --auth token"]
    L1["Laptop 1 (Mirror + Observatory)\nhypergan mirror runs/ --from https://vps.example.com --view"]
    L2["Laptop 2 (Mirror + Observatory)\nhypergan mirror runs/ --from https://vps.example.com --view"]
    M -- "Outbound HTTPS push\n(Lane 1 telemetry + Lane 2 artifacts)" --> V
    L1 -- "Authenticated pull/follow\n(Mirror Feed API + Range resume)" --> V
    L2 -- "Authenticated pull/follow\n(Mirror Feed API + Range resume)" --> V
```

---

## Naming Rationale: Why `mirror`?

During design, four names were evaluated for the intermediate service (`relay`, `recorder`, `collector`, and `mirror`):

| Candidate | Primary Implication | What It Misses | Verdict |
| :--- | :--- | :--- | :--- |
| **`relay`** | Stateless pass-through network hop | Hides durable local materialization of byte-exact `events.jsonl`, previews, evaluations, and resumable checkpoints on disk | Rejected |
| **`recorder`** | Passive one-way archival capture | Hides live real-time Observatory streaming, bidirectional controls (`stop`/`checkpoint`/`sample`), and 3-tier downstream fan-out | Rejected |
| **`collector`** | Metrics-only telemetry aggregator | Implies scalar logging only rather than a complete, resumable local HyperGAN run directory | Rejected |
| **`mirror`** | Live, byte-faithful local copy + fan-out | Accurately names both responsibilities: mirroring complete remote runs onto local disk (`hypergan view`/`ps`/`compare`/`build`/`resume`) and mirroring upstream feeds downstream (`--from`) | **Selected** |

---

## Colab GPU Quickstart

Colab runtimes sit behind NAT and cannot accept inbound connections. Because the Master's Mirror Uplink is **strictly outbound HTTP(S)**, you expose only your Mirror endpoint through a tunnel (Cloudflare Tunnel, Tailscale, or SSH reverse port forward) and authenticate with a shared bearer token in `HYPERGAN_MIRROR_TOKEN`.

### 1. Start the Mirror locally (and keep the Observatory loopback-only)

Generate a strong secret once and start `hypergan mirror` on port `8766`:

```sh
export HYPERGAN_MIRROR_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"

# Terminal 1: Start Mirror on loopback port 8766 (token auth enabled by default)
hypergan mirror runs/ --port 8766 --auth token

# Terminal 2: Start Web Observatory on loopback 127.0.0.1:8765 (never exposed publicly)
hypergan view runs/ --open
```

### 2. Expose port `8766` to Colab via your preferred tunnel

Choose any outbound-compatible tunnel:

- **Cloudflare Tunnel** (zero open router ports, automatic HTTPS):
  ```sh
  cloudflared tunnel --url http://127.0.0.1:8766
  ```
- **Tailscale Funnel** (HTTPS on your tailnet hostname):
  ```sh
  tailscale funnel --bg 8766
  ```
- **SSH Reverse Tunnel** (via a jump host or directly into a Colab SSH session):
  ```sh
  ssh -N -R 8766:127.0.0.1:8766 user@remote-host
  ```

### 3. Launch training on Colab with `--mirror`

On Colab, export the same `HYPERGAN_MIRROR_TOKEN` environment variable (never pass raw secrets as CLI arguments) and pass `--mirror <URL>` (or set `HYPERGAN_MIRROR_URL`):

```sh
export HYPERGAN_MIRROR_TOKEN="paste-your-shared-token-here"
hypergan train cifar10-tiny-transformer \
  --mirror https://mirror.example.com \
  --mirror-checkpoints latest
```

When `--mirror` (or `HYPERGAN_MIRROR_URL`) is active:

- Local web viewer autostart on the remote host automatically defaults to **OFF** (`--no-server` behavior) unless `--server` is explicitly passed, avoiding wasted memory and unused sockets on Colab.
- If the Colab network blips or the tunnel reconnects, `MirrorPublisher` automatically reconnects, queries `/register` for the exact `events_offset` and `known_files`, and resumes with zero duplicates, zero gaps, and zero re-uploads.

See [Google Colab benchmark orchestrator](colab.md) for automated Colab VM provisioning and crash-proof teardown.

---

## Deployment Modes

### Standalone Mirror + Loopback Observatory (Recommended Security Boundary)

Run `hypergan mirror` and `hypergan view` as separate processes so your browser Observatory (`127.0.0.1:8765`) is **never** reachable through the public tunnel used by remote Masters:

```sh
export HYPERGAN_MIRROR_TOKEN="your-secret-token"
hypergan mirror runs/ --host 127.0.0.1 --port 8766 --auth token
hypergan view runs/ --host 127.0.0.1 --port 8765
```

### One-Command Combined Mode (`--view --open`)

For trusted private networks or local tunnel workflows, launch both the Mirror (`:8766`) and the local Web Observatory (`127.0.0.1:8765`) in one command with direct in-process projection wakeups:

```sh
export HYPERGAN_MIRROR_TOKEN="your-secret-token"
hypergan mirror runs/ --view --open
```

Customize the co-launched Observatory with `--view-host`, `--view-port`, `--view-auth`, and `--public-origin`:

```sh
hypergan mirror runs/ --view --view-port 8765 --view-auth token --public-origin https://workstation.tailnet.ts.net
```

### 3-Tier Relay / Multi-Viewer Fan-Out (`--from`)

When you do not want to expose your laptop via a tunnel—or when multiple team members want live local copies—run a lightweight Torch-free Mirror on a VPS and follow it from one or more laptops using `--from`:

```sh
# On VPS (Torch-free install: `pip install "hypergan[web]"`)
export HYPERGAN_MIRROR_TOKEN="your-secret-token"
hypergan mirror /srv/hypergan-runs --host 0.0.0.0 --port 8766 --auth token

# On Colab / Cloud GPU
export HYPERGAN_MIRROR_TOKEN="your-secret-token"
hypergan train model.toml --mirror https://vps.example.com

# On Laptop 1 (pulls/follows live events, previews, and latest checkpoints + opens Observatory)
export HYPERGAN_MIRROR_TOKEN="your-secret-token"
hypergan mirror runs/ --from https://vps.example.com --checkpoints latest --view --open

# Optional: filter specific runs when following a shared VPS
hypergan mirror runs/ --from https://vps.example.com --runs run-alpha,run-beta --view
```

---

## Federated Master + Mirror

Remote Mirror composes cleanly with [hierarchical asynchronous federated training](federated.md). Attach `--mirror` to the federated **Master** so your local Observatory receives live Swarm telemetry (`federated.json`, worker roster, MAD outlier scatter, and all `federated/*` scalars) alongside standard metrics, previews, and checkpoints:

```sh
export HYPERGAN_FED_TOKEN="your-federated-secret"
export HYPERGAN_MIRROR_TOKEN="your-mirror-secret"
hypergan train model.toml \
  --devices 0 \
  --federated master \
  --fed-bind 0.0.0.0:29600 \
  --mirror https://mirror.example.com \
  --mirror-checkpoints latest
```

`--mirror` is **refused on `--federated worker`**: only the federated Master owns canonical run state (`manifest.json`, `events.jsonl`, `federated.json`, checkpoints, previews, and evaluations). In `--federated local` mode, `--mirror` is forwarded strictly to the Master subprocess (with bearer secrets kept in `HYPERGAN_MIRROR_TOKEN` and stripped from worker subprocess environments).

---

## Local Recording Fidelity & Bidirectional Controls

Every mirrored run directory under `runs/<run_id>/` is a first-class HyperGAN run:

- **Byte-exact `events.jsonl` and local `hypergan resume`**: Lane 1 streams raw `\n`-aligned slices of `events.jsonl` without re-serializing JSON. Mirrored checkpoints therefore preserve exact byte offsets and SHA-256 digests, passing `validate_event_boundary()` so you can resume a preempted Colab run locally with `hypergan resume runs/<run_id>` (or inspect it with `hypergan ps`, `hypergan status`, `hypergan compare`, and `hypergan build`).
- **Strict atomic publish ordering (`RunRecorder`)**:
  1. `metrics/catalog-<sha256>.json` is committed before any `events.jsonl` batch or evaluation referencing it.
  2. Preview image/JSON payloads are committed on Lane 2 before `previews/index.json` is atomically updated.
  3. Evaluation `events.jsonl`, `receipt.json`, and catalog files are committed before atomic `stream.json`.
  4. Checkpoint members stage under `.mirror_staging/` and commit atomically into `checkpoints/<name>/` (or `distributed-checkpoints/<name>/`) with `state_sha256` verification before `latest.json` advances.
- **Portable paths without breaking fingerprints**: `RunRecorder` rewrites remote `run_dir`-prefixed paths (`checkpoint_path`, `bundle_path`, `sample_path`, etc.) in `manifest.json` and `summary.json` to local mirrored paths while leaving `config` and `config_sha256` untouched and never overwriting local `tag.json`.
- **Exact lease-based liveness (`mirror.json`)**: While a remote Master is connected, `RunRecorder` holds `.run.lock` and updates `mirror.json` (`state: "live"`). If the Master disconnects or misses heartbeats for `--lease-seconds` (default `30`), the Mirror immediately releases `.run.lock` and marks `mirror.json` `state: "disconnected"`, so the Observatory reflects disconnects within seconds rather than waiting for the 3600s shared-FS stale timeout.
- **Checkpoint policies (`--mirror-checkpoints` / `--checkpoints`)**:
  - `latest` *(default)*: Always mirrors the newest checkpoint; if a newer checkpoint finishes while an older one is still uploading, the older upload is superseded immediately.
  - `all`: Mirrors every checkpoint in order, temporarily pinning at most one active upload against local checkpoint pruning (with a bounded pin timeout so a dead network never fills remote disk).
  - `bundle`: Mirrors only EMA `model.pt` and `model.sha256` inference bundles (skips full optimizer checkpoints).
  - `none`: Mirrors telemetry, previews, evaluations, and metadata only (zero checkpoint transfers).
- **Bidirectional controls without inbound ports**: Clicking **Checkpoint**, **Sample**, or **Stop** in the local [Web Observatory](local-web.md) (or running `hypergan checkpoint` / `hypergan stop` against the local mirrored run) writes a standard file-backed request under `checkpoint_requests/pending/`. `MirrorServer` piggybacks pending requests onto the Master's next `/events`, `/state`, or `/heartbeat` response; `MirrorPublisher` submits them via `run_requests.submit_request()` on the Master, and pushes the resulting `checkpoint_requests/receipts/request-*.json` back once executed at an update boundary.

---

## Performance Design & Security Model

### Zero-Bottleneck Performance Contract

- **Zero Torch coupling & zero CUDA syncs**: `hypergan.mirror` is pure Python stdlib on the Master (`MirrorPublisher`, `protocol`, `recorder`, `follower`). It never imports `torch`, never touches CUDA tensors, and never adds synchronization points to training steps.
- **Zero training-thread network I/O**: `ObservationIO` notifies `MirrorPublisher` from its own background writer thread after disk flush via a lock-free `threading.Event.set()` (`< 1 µs`).
- **Dual-lane head-of-line isolation**:
  - **Lane 1 (Telemetry & Control)** uses a dedicated keep-alive connection for gzipped `events.jsonl` slices (`<= 256 KiB`, throttled during bursts), coalesced JSON state snapshots, heartbeats, and control commands.
  - **Lane 2 (Binary Artifacts)** uses a separate keep-alive connection streaming `2 MiB` resumable chunks (previews first, then EMA `model.pt`, then checkpoints) with `O(1)` memory footprint so a 500 MiB checkpoint upload never delays live metrics or previews.
- **Fault isolation & bounded shutdown**: Network outages, DNS failures, and slow mirrors use bounded socket timeouts and jittered exponential backoff inside daemon threads—they never raise into `run_controller`, never stall training steps, and bound shutdown flush strictly by `--mirror-drain-timeout` (default `30.0` seconds).

### Security Model

- **Secret hygiene**: Bearer tokens are supplied exclusively via `HYPERGAN_MIRROR_TOKEN` or `--token-file` / `--mirror-token-file`—never via raw CLI flags (keeping secrets out of `ps` / shell history) and never written to `manifest.json` or `mirror.json`. URLs containing embedded `user:pass@` credentials are rejected.
- **Fail-closed authentication**: `hypergan mirror` defaults to `--auth token` (constant-time `hmac.compare_digest` verification, auto-generating a 32-byte random token if none is supplied) and **refuses `--auth none` on non-loopback binds** (`0.0.0.0`, `::`, LAN IPs).
- **Cross-site protection**: Every `/api/mirror/v1/*` route rejects requests carrying a browser `Origin` header (`403`), preventing cross-site browser requests against the Mirror API.
- **TLS & certificate pinning**: Supports HTTPS natively via stdlib `ssl` (TLS 1.2+ minimum), custom CA bundles (`--mirror-ca-cert` / `--ca-cert`), and constant-time leaf certificate SHA-256 pinning via `HYPERGAN_MIRROR_CERT_PIN=sha256:<64hex>`.
- **Path allowlist & size bounds**: `RunRecorder` enforces a strict POSIX relative-path allowlist, rejects `..`, control characters, symlinks, `.run.lock`, `tag.json`, and `views/*`, enforces bounded gzip decompression, and supports `--max-upload-gb` per-artifact caps.

---

## Python API

Start a Mirror server or attach a remote Mirror uplink directly from Python:

```python
import hypergan as hg

# 1. Start a local Mirror + Web Observatory (requires hypergan[web])
# hg.mirror("runs", port=8766, auth="token", view=True, open_browser=True)

# 2. Stream a training run to a remote Mirror (reads HYPERGAN_MIRROR_TOKEN from env)
if __name__ == "__main__":
    model = hg.packaged("gaussian-grid")
    run = hg.train(
        model,
        "runs/remote-demo",
        steps=100,
        mirror="https://mirror.example.com",
        mirror_checkpoints="latest",
        mirror_drain_timeout=30.0,
    )
```

For custom configuration objects, import `MirrorConfig` and `MirrorServerConfig` from `hypergan.mirror` (pure stdlib, Torch-free, and Starlette-free).
