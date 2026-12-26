"""Bounded observation services shared by HTTP, browser and agent consumers.

One tail per file fans unchanged frames out. Only explicit historical bootstrap
jobs reduce; connected viewers never create live reduced state on the server.
"""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from itertools import islice
import re
import stat as _stat
import threading
import time

from . import inspection as _insp_mod
from .federated.guard import step_normalized_delta_norm
from .event_views import (
    MapSpec,
    ViewSpec,
    _FAST_DECODER,
    _b64decode_urlsafe,
    read_projection_page,
)
from .run_events import read_event_page
from .stream_cadence import (
    AdaptiveStreamPacer,
    DEFAULT_STREAM_TARGET_FPS,
    MAX_BATCH_BYTES,
    MAX_CATCHUP_LAG_FRAMES,
    MAX_STREAM_FPS,
    MIN_STREAM_FPS,
    build_frame_batch,
    validate_target_fps,
)
from .summary import is_fid_metric
from .web_files import artifact_files_signature, read_json, read_bytes, _open

MAX_QUEUE_BYTES = 1048576
MAX_SUBSCRIBERS = 32
MAX_BOOTSTRAP_BYTES = 1048576
MAX_GROUPS = 2048
MAX_STREAMS = 4096
MAX_ATTEMPTS = 4096
MAX_BOOTSTRAPS = 8
# Preview retention spans the whole run (thinned to --preview-keep, 128 by
# default), and --preview-keep all keeps every generation: a 100k-step run at
# --preview-every 100 then publishes a thousand of them. The index stays bounded
# and validated, with room for several times that.
MAX_PREVIEWS = 4096
PREVIEW_INDEX_BYTES = 16 * 1048576
# Historical bootstrap caches kept per run and map revision, and runs kept in
# the cache root; the least recently used beyond either bound are deleted.
MAX_VIEW_CACHES = 16
MAX_VIEW_CACHE_RUNS = 64
TAIL_CACHE_MIN_SEQUENCE = 64
VIEW_CACHE_ENV = 'HYPERGAN_VIEWER_CACHE'
_VIEW_CACHE_PRUNE_LOCK = threading.Lock()
_HEX = re.compile('[0-9a-f]{64}\\Z')
_EVAL_DIR_RE = re.compile(r'^(?:step-\d+-[A-Za-z0-9_.-]+|[0-9a-f]{32})\Z')


def _fast_cursor_offset(cursor):
    if cursor is None:
        return 0
    if type(cursor) is not str or len(cursor) > 4096:
        raise ValueError('Invalid stream cursor')
    try:
        data = _FAST_DECODER.decode(_b64decode_urlsafe(cursor).decode('utf-8'))
        offset = data['offset']
        if type(offset) is not int or offset < 0:
            raise ValueError('Invalid stream offset')
        return offset
    except (ValueError, TypeError, KeyError, UnicodeError) as exc:
        raise ValueError('Invalid stream cursor') from exc


_MISSING = object()


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


_SAMPLE_NAME = re.compile('[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}')


def view_cache_root():
    """Private per-user directory for derived viewer state, never a run directory.

    Viewing must not write into runs: a shared or read-only run still charts,
    and reloading a page does not leave files behind in the experiment.
    """
    configured = os.environ.get(VIEW_CACHE_ENV)
    if configured:
        return Path(configured)
    return Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'hypergan' / 'viewer'


def _sample_name(*candidates):
    """Short bounded group name for the viewer; never a path or artifact identity."""
    for value in candidates:
        if isinstance(value, str) and _SAMPLE_NAME.fullmatch(value):
            return value
    return 'sample'


def _positive_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _nonneg_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _finite_float(*candidates) -> float | None:
    for value in candidates:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fval = float(value)
            if math.isfinite(fval):
                return fval
    return None


def _finite_nonneg_float(*candidates) -> float | None:
    for value in candidates:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fval = float(value)
            if math.isfinite(fval) and fval >= 0.0:
                return fval
    return None


def _clean_gpu_name(raw: str) -> str:
    """Strip leading vendor prefix from GPU device names (e.g. 'NVIDIA RTX A6000' -> 'RTX A6000')."""
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    if cleaned.upper().startswith("NVIDIA "):
        cleaned = cleaned[7:].strip()
    return cleaned


def _format_gpu_inventory(inventory: object) -> tuple[str | None, str | None]:
    """Format a federated GPU inventory mapping into (gpu_name, detail)."""
    if not isinstance(inventory, dict):
        return None, None
    counts: OrderedDict[str, int] = OrderedDict()
    for raw_name, raw_count in inventory.items():
        if not isinstance(raw_name, str):
            continue
        cnt = _positive_int(raw_count)
        if cnt is None:
            continue
        cleaned = _clean_gpu_name(raw_name) or raw_name.strip()
        if not cleaned:
            continue
        counts[cleaned] = counts.get(cleaned, 0) + cnt
    if not counts:
        return None, None
    if len(counts) == 1:
        name, cnt = next(iter(counts.items()))
        return name, (name if cnt == 1 else f"{cnt}× {name}")
    gpu_name = " + ".join(counts.keys())
    detail = " + ".join(f"{cnt}× {name}" for name, cnt in counts.items())
    return gpu_name, detail


def _classify_device_token(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    token = raw.strip().lower()
    if not token or token in ("unknown", "auto", "none"):
        return None
    base = token.split(":", 1)[0].split("-", 1)[0]
    if base in ("rocm", "hip") or "rocm" in token:
        return "rocm"
    if base == "xpu" or "xpu" in token:
        return "xpu"
    if base == "mps" or "mps" in token:
        return "mps"
    if base in ("cuda", "gpu", "nccl") or "cuda" in token or "nccl" in token:
        return "cuda"
    if base == "cpu" or "cpu" in token:
        return "cpu"
    return None


def extract_topology_and_batch(manifest: dict, summary: dict | None = None) -> dict:
    """Extract canonical hardware topology and batch hierarchy from run metadata."""
    manifest = manifest if isinstance(manifest, dict) else {}
    summary = summary if isinstance(summary, dict) else None
    execution = manifest.get("execution") if isinstance(manifest.get("execution"), dict) else {}
    runtime = manifest.get("runtime") if isinstance(manifest.get("runtime"), dict) else {}
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    training_cfg = config.get("training") if isinstance(config.get("training"), dict) else {}
    rt_cuda = runtime.get("cuda") if isinstance(runtime.get("cuda"), dict) else None

    has_cuda_dict = bool(rt_cuda)
    device_kind: str | None = None
    if has_cuda_dict and rt_cuda.get("hip"):
        device_kind = "rocm"
    else:
        for clue in (runtime.get("device"), execution.get("name"), training_cfg.get("device")):
            classified = _classify_device_token(clue)
            if classified is not None:
                device_kind = classified
                break
        if device_kind is None and has_cuda_dict:
            device_kind = "cuda"

    raw_world_size = (
        _positive_int(execution.get("world_size"))
        or _positive_int(runtime.get("world_size"))
        or _positive_int(manifest.get("world_size"))
        or _positive_int((summary or {}).get("world_size"))
    )
    world_size = raw_world_size if raw_world_size is not None else (1 if device_kind is not None else None)
    raw_nodes = _positive_int(execution.get("nodes"))
    nodes = raw_nodes if raw_nodes is not None else (1 if world_size is not None else None)
    raw_rpn = _positive_int(execution.get("ranks_per_node"))
    if raw_rpn is not None:
        ranks_per_node = raw_rpn
    elif world_size is not None and nodes is not None:
        ranks_per_node = max(1, world_size // nodes)
    else:
        ranks_per_node = None

    is_accelerator = device_kind in ("cuda", "mps", "rocm", "xpu")
    gpu_count = (world_size or 1) if is_accelerator else 0

    gpu_names: list[str] = []
    if rt_cuda:
        rank_devices = rt_cuda.get("rank_devices")
        if isinstance(rank_devices, list) and rank_devices:
            for dev in rank_devices:
                if isinstance(dev, dict) and isinstance(dev.get("name"), str):
                    cleaned = _clean_gpu_name(dev["name"])
                    if cleaned:
                        gpu_names.append(cleaned)
        if not gpu_names and isinstance(rt_cuda.get("name"), str):
            cleaned = _clean_gpu_name(rt_cuda["name"])
            if cleaned:
                gpu_names.append(cleaned)

    gpu_name: str | None = None
    topo_detail: str | None = None
    if gpu_names and is_accelerator:
        counts: OrderedDict[str, int] = OrderedDict()
        for n in gpu_names:
            counts[n] = counts.get(n, 0) + 1
        if len(counts) == 1:
            gpu_name = next(iter(counts))
            base_detail = gpu_name if gpu_count == 1 else f"{gpu_count}× {gpu_name}"
        else:
            gpu_name = " + ".join(counts.keys())
            parts = [f"{cnt}× {n}" if cnt > 1 else n for n, cnt in counts.items()]
            base_detail = " + ".join(parts)
        if (nodes or 1) > 1 and ranks_per_node:
            topo_detail = f"{base_detail} · {ranks_per_node}/node"
        else:
            topo_detail = base_detail
    elif device_kind is not None and (nodes or 1) > 1 and ranks_per_node:
        topo_detail = f"{ranks_per_node}/node"

    topo_label: str | None = None
    if device_kind == "cpu":
        ws = world_size or 1
        nd = nodes or 1
        if ws > 1 and nd > 1:
            topo_label = f"{ws} CPU ranks · {nd} nodes"
        elif ws > 1:
            topo_label = f"{ws} CPU ranks"
        else:
            topo_label = "CPU"
    elif device_kind == "mps":
        topo_label = "MPS"
    elif device_kind in ("cuda", "rocm", "xpu"):
        nd = nodes or 1
        if gpu_count == 1:
            topo_label = "1 GPU"
        elif nd > 1:
            topo_label = f"{gpu_count} GPUs · {nd} nodes"
        else:
            topo_label = f"{gpu_count} GPUs"

    topology = {
        "device_kind": device_kind,
        "world_size": world_size,
        "nodes": nodes,
        "ranks_per_node": ranks_per_node,
        "gpu_count": gpu_count,
        "gpu_name": gpu_name,
        "label": topo_label,
        "detail": topo_detail,
    }

    global_batch_size = (
        _positive_int(manifest.get("global_batch_size"))
        or _positive_int(execution.get("global_batch_size"))
        or _positive_int(summary.get("global_batch_size") if summary else None)
        or _positive_int(training_cfg.get("batch_size"))
    )
    ws_eff = world_size or 1
    exec_local = _positive_int(execution.get("local_batch_size"))
    if exec_local is not None:
        local_batch_size = exec_local
    elif global_batch_size is not None and ws_eff > 1 and global_batch_size % ws_eff == 0:
        local_batch_size = global_batch_size // ws_eff
    else:
        local_batch_size = global_batch_size

    accumulation_steps = _positive_int(execution.get("accumulation_steps")) or 1
    exec_micro = _positive_int(execution.get("microbatch_size"))
    if exec_micro is not None:
        microbatch_size = exec_micro
    elif local_batch_size is not None and accumulation_steps > 1 and local_batch_size % accumulation_steps == 0:
        microbatch_size = local_batch_size // accumulation_steps
    else:
        microbatch_size = local_batch_size

    batch_label = f"Batch {global_batch_size}" if global_batch_size is not None else None
    batch_detail: str | None = None
    if ws_eff > 1 and local_batch_size is not None:
        unit = "GPU" if gpu_count > 1 else "rank"
        batch_detail = f"{local_batch_size} / {unit}"
        if accumulation_steps > 1:
            batch_detail = f"{batch_detail} · ×{accumulation_steps} accum"
    elif accumulation_steps > 1:
        batch_detail = f"×{accumulation_steps} accum"

    federated = manifest.get("federated") if isinstance(manifest.get("federated"), dict) else None
    if federated is None and isinstance(summary, dict) and isinstance(summary.get("federated"), dict):
        federated = summary["federated"]
    if federated is not None:
        fed_swarm_gpus = _nonneg_int(federated.get("active_swarm_gpus"))
        fed_active_workers = _nonneg_int(federated.get("active_workers"))
        fed_active_islands = _positive_int(federated.get("active_islands"))
        fed_master_gpus = _nonneg_int(federated.get("master_gpu_count"))
        fed_total_workers = _nonneg_int(federated.get("total_workers"))
        has_swarm = (
            (fed_swarm_gpus is not None and fed_swarm_gpus > 0)
            or (fed_active_workers is not None and fed_active_workers > 0)
            or (fed_active_islands is not None and fed_active_islands > 1)
            or (fed_total_workers is not None and fed_total_workers > 0)
        )
        if has_swarm:
            islands = fed_active_islands or (1 + (fed_active_workers or 0))
            island_word = "island" if islands == 1 else "islands"
            if fed_swarm_gpus is not None:
                swarm_gpu_count = fed_swarm_gpus
            elif is_accelerator or (fed_master_gpus is not None and fed_master_gpus > 0):
                base_master_gpus = fed_master_gpus if fed_master_gpus is not None else gpu_count
                swarm_gpu_count = base_master_gpus + (fed_active_workers or 0)
            else:
                swarm_gpu_count = 0

            inv_name, inv_detail = _format_gpu_inventory(federated.get("gpu_inventory"))
            swarm_device_kind = device_kind
            if swarm_gpu_count > 0 and swarm_device_kind in (None, "cpu"):
                swarm_device_kind = "cuda"
            elif swarm_gpu_count == 0 and swarm_device_kind is None:
                swarm_device_kind = "cpu"

            if swarm_gpu_count > 0:
                gpu_word = "GPU" if swarm_gpu_count == 1 else "GPUs"
                swarm_label = f"{swarm_gpu_count} {gpu_word} · {islands} {island_word} (swarm)"
            else:
                swarm_label = f"CPU · {islands} {island_word} (swarm)"

            topology["device_kind"] = swarm_device_kind
            topology["gpu_count"] = swarm_gpu_count
            topology["nodes"] = islands
            topology["world_size"] = swarm_gpu_count if swarm_gpu_count > 0 else max(world_size or 1, islands)
            topology["label"] = swarm_label
            if swarm_gpu_count > 0 and inv_name is not None:
                topology["gpu_name"] = inv_name
                topology["detail"] = inv_detail

    return {
        "topology": topology,
        "global_batch_size": global_batch_size,
        "local_batch_size": local_batch_size,
        "microbatch_size": microbatch_size,
        "accumulation_steps": accumulation_steps,
        "batch_label": batch_label,
        "batch_detail": batch_detail,
    }


def _is_stale_unmodified_dir(run_dir: Path, max_idle_seconds: float = 3600.0) -> bool:
    latest_mtime = 0.0
    for candidate in (run_dir / ".run.lock", run_dir / "summary.json", run_dir / "manifest.json", run_dir / "events.jsonl"):
        try:
            if candidate.exists():
                latest_mtime = max(latest_mtime, candidate.stat().st_mtime)
        except OSError:
            pass
    if latest_mtime <= 0.0:
        return False
    return (time.time() - latest_mtime) > max_idle_seconds


def compute_throughput_and_eta(
    *,
    active: bool,
    step: object,
    total_steps: object,
    steps_per_second: object,
    global_batch_size: int | None,
    summary: dict | None = None,
    federated: dict | None = None,
) -> tuple[float | None, float | None]:
    """Compute samples_per_second and active-only eta_seconds consistently."""
    sps = _finite_nonneg_float(steps_per_second)
    if sps is not None and isinstance(global_batch_size, int) and not isinstance(global_batch_size, bool) and global_batch_size > 0:
        samples_per_second: float | None = float(sps) * global_batch_size
    else:
        samples_per_second = None

    eta_seconds: float | None = None
    if active:
        fed = federated if isinstance(federated, dict) else (
            summary.get("federated") if isinstance(summary, dict) and isinstance(summary.get("federated"), dict) else None
        )
        total_int = _positive_int(total_steps)
        if isinstance(fed, dict) and fed.get("stop_on") == "effective_steps":
            eff_step = _nonneg_int(fed.get("effective_steps"))
            if eff_step is None:
                eff_step = _nonneg_int(step)
            eff_sps = _finite_nonneg_float(fed.get("effective_steps_per_second"))
            if eff_sps is None or eff_sps <= 0.0:
                eff_sps = sps
            if eff_sps is not None and eff_sps > 0.0 and eff_step is not None and total_int is not None and total_int > eff_step:
                eta_seconds = round((total_int - eff_step) / float(eff_sps), 2)
            elif eff_step is not None and total_int is not None and total_int <= eff_step:
                eta_seconds = None
            elif isinstance(summary, dict):
                eta_seconds = _finite_nonneg_float(summary.get("eta_seconds"))
        else:
            step_int = _nonneg_int(step)
            if sps is not None and sps > 0.0 and step_int is not None and total_int is not None and total_int > step_int:
                eta_seconds = round((total_int - step_int) / float(sps), 2)
            elif isinstance(summary, dict):
                eta_seconds = _finite_nonneg_float(summary.get("eta_seconds"))
    return samples_per_second, eta_seconds


def extract_fid_and_health(manifest: dict, summary: dict | None = None) -> dict:
    """Extract canonical FID, best metric/step, health_alerts, and warnings."""
    manifest = manifest if isinstance(manifest, dict) else {}
    summary = summary if isinstance(summary, dict) else None

    best = summary.get("best") if (summary and isinstance(summary.get("best"), dict)) else None
    if best is None and isinstance(manifest.get("best_checkpoint"), dict):
        best = manifest["best_checkpoint"]

    best_metric: str | None = None
    if best and isinstance(best.get("metric"), str) and best["metric"].strip():
        best_metric = best["metric"].strip()
    elif summary and isinstance(summary.get("best_metric"), str) and summary["best_metric"].strip():
        best_metric = summary["best_metric"].strip()

    best_is_fid = False
    if best is not None:
        raw_unit = best.get("unit")
        if isinstance(raw_unit, str) and raw_unit.strip():
            best_is_fid = raw_unit.strip().upper() == "FID"
        elif best.get("metric"):
            best_is_fid = is_fid_metric({"metric": best.get("metric")})
        else:
            best_is_fid = True

    best_fid = _finite_float(
        summary.get("best_fid") if summary else None,
        summary.get("fid_best") if summary else None,
        best.get("value") if (best and best_is_fid) else None,
        manifest.get("best_fid"),
        manifest.get("fid_best"),
    )

    best_step = _nonneg_int(best.get("step") if best else None)
    if best_step is None and summary:
        best_step = _nonneg_int(summary.get("best_step"))
    if best_step is None:
        best_step = _nonneg_int(manifest.get("best_step"))

    metrics_dict = summary.get("metrics") if (summary and isinstance(summary.get("metrics"), dict)) else {}
    latest_dict = summary.get("latest") if (summary and isinstance(summary.get("latest"), dict)) else {}
    latest_fid = _finite_float(
        summary.get("latest_fid") if summary else None,
        summary.get("fid_latest") if summary else None,
        metrics_dict.get("fid50k_train"),
        metrics_dict.get("fid"),
        latest_dict.get("fid50k_train"),
        latest_dict.get("fid"),
        manifest.get("latest_fid"),
        manifest.get("fid_latest"),
    )

    from .summary import filter_health_alerts
    raw_alerts = summary.get("health_alerts") if (summary and isinstance(summary.get("health_alerts"), list)) else None
    if raw_alerts is None and isinstance(manifest.get("health_alerts"), list):
        raw_alerts = manifest.get("health_alerts")
    health_alerts = filter_health_alerts(raw_alerts or [], summary=summary)

    raw_warnings = manifest.get("warnings")
    warnings = [str(w) for w in raw_warnings if isinstance(w, str)] if isinstance(raw_warnings, list) else []

    return {
        "best_fid": best_fid,
        "latest_fid": latest_fid,
        "best_step": best_step,
        "best_metric": best_metric,
        "health_alerts": health_alerts,
        "warnings": warnings,
    }


_FEDERATED_PHASE_ORDER = {'warmup': 0, 'active': 1, 'restarting': 1, 'cooldown': 2, 'stopped': 3}


def _federated_progress_key(fed: dict) -> tuple[int, int, int, int, int]:
    return (
        _nonneg_int(fed.get('effective_steps')) or 0,
        _nonneg_int(fed.get('master_version')) or 0,
        _nonneg_int(fed.get('syncs')) or 0,
        _FEDERATED_PHASE_ORDER.get(str(fed.get('phase') or '').lower(), -1),
        _nonneg_int(fed.get('total_workers')) or 0,
    )


def select_freshest_federated(
    manifest_fed: dict | None,
    summary_fed: dict | None,
    fed_doc: dict | None,
) -> dict | None:
    """Select the freshest compact federated summary across manifest, summary.json, and federated.json."""
    file_v2_summary = fed_doc['summary'] if (isinstance(fed_doc, dict) and isinstance(fed_doc.get('summary'), dict)) else None
    candidates: list[tuple[tuple[int, int, int, int, int], int, dict]] = []
    # Tie-breaker priority: live federated.json["summary"] (2) > summary.json (1) > manifest.json (0).
    if isinstance(manifest_fed, dict):
        candidates.append((_federated_progress_key(manifest_fed), 0, manifest_fed))
    if isinstance(summary_fed, dict):
        candidates.append((_federated_progress_key(summary_fed), 1, summary_fed))
    if isinstance(file_v2_summary, dict):
        candidates.append((_federated_progress_key(file_v2_summary), 2, file_v2_summary))
    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        merged: dict = {}
        for _, _, doc in candidates:
            merged.update(doc)
        return merged
    if isinstance(fed_doc, dict):
        compact = {
            k: fed_doc[k]
            for k in ('role', 'phase', 'uri', 'trainable_bytes', 'excluded_frozen_bytes', 'tls_pin')
            if k in fed_doc
        }
        return compact or dict(fed_doc)
    return None


from foldlitedb.streaming import Subscriber, Stream, cursor_offset, sse, stream_events

VALID_STREAM_FRAMING = ('raw', 'adaptive')
_COALESCABLE_CONTROLS = frozenset({'heartbeat', 'artifacts', 'federated'})


def _cursor_sequence(cursor: str | None) -> int:
    if cursor is None:
        return 0
    if not isinstance(cursor, str) or len(cursor) > 4096:
        raise ValueError('Invalid stream cursor')
    import base64
    try:
        data = json.loads(base64.b64decode(cursor.encode('ascii'), altchars=b'-_', validate=True))
        seq = data.get('sequence', 0)
        if type(seq) is not int or seq < 0:
            raise ValueError('Invalid stream sequence')
        return seq
    except (ValueError, TypeError, KeyError, UnicodeError) as exc:
        raise ValueError('Invalid stream cursor') from exc


class _ControlSubscriber:
    """Bounded control-channel subscriber for control-only and framed SSE streams.

    Never accepts raw ``frame`` pushes from ``_tail()``; coalesces redundant
    ``heartbeat``/``artifacts`` updates while preserving ordered critical events
    (``metadata``, ``stream_added``, ``bootstrap_ready``, ``discovery_error``,
    ``reset_required``).
    """

    def __init__(self, stream_id, *, max_bytes=MAX_QUEUE_BYTES, max_items=256):
        self.stream_id = stream_id
        self.queue = asyncio.Queue(maxsize=max_items)
        self.size = 0
        self.max_bytes = max_bytes
        self._closed = False
        self._wakeup = asyncio.Event()
        self._coalesced: OrderedDict[str, bytes] = OrderedDict()

    @property
    def closed(self):
        return self._closed

    @closed.setter
    def closed(self, value):
        self._closed = bool(value)
        if self._closed:
            self._coalesced.clear()
            self._wakeup.set()

    def close(self):
        self.closed = True

    def accepts(self, stream_id):
        # Raw frame fanout never enters the control channel.
        return False

    def has_pending(self) -> bool:
        return not self.queue.empty() or bool(self._coalesced)

    def offer(self, event, data):
        if self._closed or event == 'frame':
            return
        encoded = sse(event, data)
        if event in _COALESCABLE_CONTROLS:
            if len(encoded) > self.max_bytes:
                return
            self._coalesced[event] = encoded
            self._coalesced.move_to_end(event)
            self._wakeup.set()
            return
        if self.size + len(encoded) > self.max_bytes or self.queue.full():
            while not self.queue.empty():
                self.queue.get_nowait()
            self._coalesced.clear()
            overflow = sse('reset_required', {'reason': 'control_queue_exceeded'})
            self.size = len(overflow)
            self.queue.put_nowait(overflow)
            self.closed = True
            return
        self.size += len(encoded)
        self.queue.put_nowait(encoded)
        self._wakeup.set()

    def pop_nowait(self) -> bytes | None:
        if not self.queue.empty():
            result = self.queue.get_nowait()
            self.size = max(0, self.size - len(result))
            if not self.has_pending() and not self._closed:
                self._wakeup.clear()
            return result
        if self._coalesced:
            _, result = self._coalesced.popitem(last=False)
            if not self.has_pending() and not self._closed:
                self._wakeup.clear()
            return result
        return None

    async def get(self):
        while True:
            item = self.pop_nowait()
            if item is not None:
                return item
            if self._closed:
                return None
            self._wakeup.clear()
            if self.has_pending() or self._closed:
                continue
            await self._wakeup.wait()

    async def _poll(self, timeout):
        while not self.has_pending():
            if self._closed:
                return None
            self._wakeup.clear()
            if self.has_pending() or self._closed:
                break
            await asyncio.wait_for(self._wakeup.wait(), timeout=timeout)
        return self.pop_nowait()


@dataclass
class BootstrapJob:
    key: str
    query: dict
    task: object = None
    result: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.monotonic)
    completed: float | None = None
    delivered: bool = False


class ObservationService:
    def __init__(self, run_dir, *, poll_seconds=.25, history_timeout=180, cache_dir=None):
        self.root = Path(run_dir).resolve()
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if type(history_timeout) not in (int, float) or not math.isfinite(history_timeout) or not 1 <= history_timeout <= 3600:
            raise ValueError('history timeout must be finite seconds in 1..3600')
        if type(poll_seconds) not in (int, float) or not math.isfinite(poll_seconds) or not .005 <= poll_seconds <= 60:
            raise ValueError('poll interval must be finite seconds in .005..60')
        self.poll_seconds = poll_seconds
        self.history_timeout = history_timeout
        self.streams = {}
        self._failed = {}
        self._frame_waiters: dict[str, set[asyncio.Event]] = {}
        self.source_paths = {'training': 'events.jsonl'}
        self.subscribers = set()
        self.jobs = OrderedDict()
        self.attempts = {}
        self.artifacts = {}
        self._artifact_signature = None
        self._artifact_files_signature = None
        self._final_sample_cache = None
        self.artifact_error = None
        self._model_cache = None
        self._ideals_cache = None
        self._summary_cache = None
        self._federated_cache = None
        self._mirror_cache = None
        self._completed_eval_dirs = set()
        self._active_eval_cache = None
        self._active_eval_signature = None
        self._artifact_lock = asyncio.Lock()
        self.run_id = None
        self.manifest = {'status': 'waiting'}
        self.metadata_revision = None
        self._discovery = None
        self._watch_wakeup = asyncio.Event()
        self._tail_wakeups: dict[str, asyncio.Event] = {}
        self._closed = False
        self._history_slots = asyncio.Semaphore(1)
        self._catchup_lock = asyncio.Lock()
        self._source_revision = 0
        self.discovery_error = None

    def wake(self) -> None:
        """Immediately wake the metadata watcher and active stream tails (called on event-loop thread)."""
        self._watch_wakeup.set()
        for ev in list(self._tail_wakeups.values()):
            ev.set()

    async def start(self):
        await self._activate()
        self._discovery = asyncio.create_task(self._watch())
        return self

    async def _activate(self):
        if not (self.root / 'manifest.json').exists():
            return
        self.manifest = await asyncio.to_thread(read_json, self.root, 'manifest.json')
        await asyncio.to_thread(self._read_cached_summary)
        await asyncio.to_thread(self._read_cached_federated)
        mirror = await asyncio.to_thread(self._read_cached_mirror)
        self.run_id = self.manifest['run_id']
        self.metadata_revision = self._metadata_key(self.manifest, mirror)
        # Refresh artifacts before spawning CPU-heavy cold _tail catchup tasks
        # so initial /runs/{id} activation does not contend on the GIL.
        await self.refresh_artifacts()
        self._register('training')
        await self.discover()
        self.notify('metadata', {'run': self.public_manifest(), 'revision': self.metadata_revision})

    @staticmethod
    def _metadata_key(manifest, mirror=None):
        payload = {k: manifest.get(k) for k in ('run_id', 'attempt_id', 'metrics_catalog', 'status', 'recovery_parent')}
        if isinstance(mirror, dict):
            payload['mirror'] = {
                'state': mirror.get('state'),
                'connected': mirror.get('connected'),
                'remote_host': mirror.get('remote_host'),
            }
        return _digest(payload)

    def _read_cached_mirror(self) -> dict | None:
        try:
            info = (self.root / 'mirror.json').lstat()
            signature = (info.st_ino, info.st_mtime_ns, info.st_size) if _stat.S_ISREG(info.st_mode) else None
        except OSError:
            signature = None
        if self._mirror_cache is not None and self._mirror_cache[0] == signature:
            return self._mirror_cache[1]
        loaded = None
        if signature is not None:
            raw = _insp_mod.inspect_mirror_state(self.root)
            loaded = _insp_mod.public_mirror_summary(raw)
        self._mirror_cache = (signature, loaded)
        return loaded

    def _read_cached_summary(self) -> dict | None:
        try:
            info = (self.root / 'summary.json').lstat()
            signature = (info.st_mtime_ns, info.st_size) if _stat.S_ISREG(info.st_mode) else None
        except OSError:
            signature = None
        if self._summary_cache is not None and self._summary_cache[0] == signature:
            return self._summary_cache[1]
        loaded = None
        if signature is not None:
            try:
                candidate = read_json(self.root, 'summary.json')
                if isinstance(candidate, dict):
                    loaded = candidate
            except (OSError, ValueError):
                loaded = None
        self._summary_cache = (signature, loaded)
        return loaded

    def _read_cached_federated(self) -> dict | None:
        try:
            info = (self.root / 'federated.json').lstat()
            signature = (info.st_mtime_ns, info.st_size) if _stat.S_ISREG(info.st_mode) else None
        except OSError:
            signature = None
        if self._federated_cache is not None and self._federated_cache[0] == signature:
            return self._federated_cache[1]
        loaded = None
        if signature is not None:
            try:
                candidate = read_json(self.root, 'federated.json')
                if isinstance(candidate, dict):
                    loaded = candidate
            except (OSError, ValueError):
                loaded = None
        self._federated_cache = (signature, loaded)
        return loaded

    def federated_snapshot(self) -> dict | None:
        """Return live federated swarm snapshot from federated.json (with v1 & manifest fallback)."""
        raw = self._read_cached_federated()
        summary_doc = self._read_cached_summary()
        manifest_fed = self.manifest.get('federated') if isinstance(self.manifest.get('federated'), dict) else None
        if manifest_fed is None and isinstance(summary_doc, dict) and isinstance(summary_doc.get('federated'), dict):
            manifest_fed = summary_doc['federated']
        if raw is None and manifest_fed is None:
            return None

        now = time.time()
        if isinstance(raw, dict):
            is_v2 = (
                raw.get('schema_version') == 2
                or isinstance(raw.get('workers'), list)
                or isinstance(raw.get('summary'), dict)
            )
            if is_v2:
                snap = dict(raw)
                snap.setdefault('schema_version', 2)
                raw_summary = raw.get('summary') if isinstance(raw.get('summary'), dict) else {}
                snap['summary'] = {**(manifest_fed or {}), **raw_summary}
                snap['master'] = dict(raw['master']) if isinstance(raw.get('master'), dict) else {}
                raw_workers = raw.get('workers') if isinstance(raw.get('workers'), list) else []
                snap['guard'] = dict(raw['guard']) if isinstance(raw.get('guard'), dict) else {}
                snap['recent_events'] = [
                    dict(ev) for ev in (raw.get('recent_events') or ()) if isinstance(ev, dict)
                ]
            else:
                v1_summary = {
                    k: raw[k]
                    for k in ('role', 'phase', 'uri', 'trainable_bytes', 'excluded_frozen_bytes', 'tls_pin')
                    if k in raw
                }
                merged_summary = {**v1_summary, **(manifest_fed or {})}
                snap = {
                    **raw,
                    'schema_version': raw.get('schema_version', 1),
                    'role': raw.get('role') or merged_summary.get('role') or 'master',
                    'phase': raw.get('phase') or merged_summary.get('phase') or 'unknown',
                    'uri': raw.get('uri') or merged_summary.get('uri'),
                    'coordinator_epoch': raw.get('coordinator_epoch') or merged_summary.get('coordinator_epoch'),
                    'merge_rule': raw.get('merge_rule') or merged_summary.get('merge_rule'),
                    'stop_on': raw.get('stop_on') or merged_summary.get('stop_on'),
                    'updated_at': raw.get('updated_at'),
                    'trainable_bytes': raw.get('trainable_bytes', merged_summary.get('trainable_bytes')),
                    'excluded_frozen_bytes': raw.get('excluded_frozen_bytes', merged_summary.get('excluded_frozen_bytes')),
                    'summary': merged_summary,
                    'master': {
                        k: v
                        for k, v in (
                            ('hostname', raw.get('host')),
                            ('step', self.manifest.get('steps')),
                            ('steps_per_second', self.manifest.get('steps_per_second')),
                        )
                        if v is not None
                    },
                    'guard': {},
                    'recent_events': [],
                }
                raw_workers = []
        else:
            merged_summary = dict(manifest_fed)
            snap = {
                'schema_version': 2,
                'role': merged_summary.get('role') or 'master',
                'phase': merged_summary.get('phase') or 'unknown',
                'uri': merged_summary.get('uri'),
                'coordinator_epoch': merged_summary.get('coordinator_epoch'),
                'merge_rule': merged_summary.get('merge_rule'),
                'stop_on': merged_summary.get('stop_on'),
                'updated_at': None,
                'trainable_bytes': merged_summary.get('trainable_bytes'),
                'excluded_frozen_bytes': merged_summary.get('excluded_frozen_bytes'),
                'summary': merged_summary,
                'master': {
                    k: v
                    for k, v in (
                        ('step', merged_summary.get('master_step', self.manifest.get('steps'))),
                        ('steps_per_second', merged_summary.get('master_steps_per_second', self.manifest.get('steps_per_second'))),
                        ('gpu_count', merged_summary.get('master_gpu_count')),
                    )
                    if v is not None
                },
                'guard': {},
                'recent_events': [],
            }
            raw_workers = []

        latest_steps_by_worker: dict[Any, int] = {}
        latest_sync_steps: int | None = None
        enriched_events = []
        for ev in snap.get('recent_events') or ():
            if not isinstance(ev, dict):
                continue
            ev_entry = dict(ev)
            ev_steps_raw = _finite_nonneg_float(ev_entry.get('local_steps'))
            ev_steps = int(ev_steps_raw) if ev_steps_raw is not None and ev_steps_raw >= 1.0 else None
            raw_ev_norm = _finite_nonneg_float(ev_entry.get('delta_norm'))
            explicit_ev_step_norm = _finite_nonneg_float(ev_entry.get('step_delta_norm'))
            if (
                ev_entry.get('kind') in ('sync_merged', 'sync_rejected')
                and ev_steps is not None
                and (raw_ev_norm is not None or explicit_ev_step_norm is not None)
            ):
                latest_sync_steps = ev_steps
                wid = ev_entry.get('worker_id')
                if wid is not None:
                    latest_steps_by_worker[wid] = ev_steps
            if explicit_ev_step_norm is None and raw_ev_norm is not None:
                ev_entry['step_delta_norm'] = step_normalized_delta_norm(raw_ev_norm, ev_steps)
            enriched_events.append(ev_entry)
        snap['recent_events'] = enriched_events

        summary_obj = snap.get('summary') if isinstance(snap.get('summary'), dict) else {}
        default_sync_steps_raw = _finite_nonneg_float(summary_obj.get('sync_every_steps'))
        default_sync_steps = int(default_sync_steps_raw) if default_sync_steps_raw is not None and default_sync_steps_raw >= 1.0 else None

        enriched_workers = []
        for worker in raw_workers:
            if not isinstance(worker, dict):
                continue
            entry = dict(worker)
            last_seen = _finite_float(entry.get('last_seen_at'))
            lease = _finite_nonneg_float(entry.get('lease_seconds'))
            if last_seen is not None:
                age = round(max(0.0, now - last_seen), 2)
                entry['heartbeat_age_s'] = age
                entry['lease_remaining_s'] = round(max(0.0, lease - age), 2) if lease is not None else None
            else:
                entry.setdefault('heartbeat_age_s', None)
                entry.setdefault('lease_remaining_s', None)
            entry.setdefault('gpu_util_pct', None)
            entry.setdefault('sync_stall_ms_ema', None)
            entry.setdefault('transport_proto', 'tcp')
            entry['async_overlap_enabled'] = bool(entry.get('async_overlap_enabled', False))

            w_last_steps_raw = _finite_nonneg_float(entry.get('last_local_steps'))
            w_last_steps = int(w_last_steps_raw) if w_last_steps_raw is not None and w_last_steps_raw >= 1.0 else None
            if w_last_steps is None and entry.get('worker_id') in latest_steps_by_worker:
                w_last_steps = latest_steps_by_worker[entry['worker_id']]
            entry['last_local_steps'] = w_last_steps

            if _finite_nonneg_float(entry.get('last_step_delta_norm')) is None:
                raw_w_norm = _finite_nonneg_float(entry.get('last_delta_norm'))
                if raw_w_norm is not None:
                    w_round_raw = _finite_nonneg_float(entry.get('round_target_steps'))
                    w_round_steps = int(w_round_raw) if w_round_raw is not None and w_round_raw >= 1.0 else None
                    steps_hint = w_last_steps or w_round_steps or default_sync_steps
                    entry['last_step_delta_norm'] = step_normalized_delta_norm(raw_w_norm, steps_hint)
                else:
                    entry['last_step_delta_norm'] = None
            enriched_workers.append(entry)
        snap['workers'] = enriched_workers
        if isinstance(snap.get('summary'), dict):
            snap['summary'].setdefault('mean_worker_gpu_util_pct', None)
            snap['summary'].setdefault('mean_sync_stall_ms', None)
            snap['summary'].setdefault('delta_replies_sent', 0)
            snap['summary'].setdefault('full_replies_sent', 0)
            snap['summary'].setdefault('bytes_saved_delta', 0)
            snap['summary'].setdefault('bytes_saved_compression', 0)
            if _finite_nonneg_float(snap['summary'].get('last_step_delta_norm')) is None:
                raw_sum_norm = _finite_nonneg_float(snap['summary'].get('last_delta_norm'))
                if raw_sum_norm is not None:
                    sum_steps = latest_sync_steps or default_sync_steps
                    snap['summary']['last_step_delta_norm'] = step_normalized_delta_norm(raw_sum_norm, sum_steps)
                else:
                    snap['summary']['last_step_delta_norm'] = None
        return snap

    def _read_active_eval_entry(self, path, prev_entry=None, *, run_active=True):
        """Inspect one uncompleted evaluation directory; return (keep_watching, sig, entry)."""
        if path.is_symlink() or not path.is_dir():
            return False, None, None
        stream_path = path / 'stream.json'
        try:
            if _stat.S_ISREG(stream_path.lstat().st_mode):
                self._completed_eval_dirs.add(path.name)
                return False, None, None
        except OSError:
            pass
        receipt_path = path / 'receipt.json'
        progress_path = path / 'progress.json'
        try:
            r_st = receipt_path.lstat()
            if not _stat.S_ISREG(r_st.st_mode) or r_st.st_size > 65536:
                return True, None, None
            r_sig = (r_st.st_mtime_ns, r_st.st_size)
        except OSError:
            # Directory exists before receipt.json is published (snapshot persistence window);
            # keep watching so writing receipt.json inside this subdir is never missed.
            return True, None, None
        p_st = None
        try:
            cand_st = progress_path.lstat()
            if _stat.S_ISREG(cand_st.st_mode) and cand_st.st_size <= 16384:
                p_st = cand_st
                p_sig = (cand_st.st_mtime_ns, cand_st.st_size)
            else:
                p_sig = None
        except OSError:
            p_sig = None
        owner_lock_path = path / '.owner.lock'
        has_owner_lock = False
        try:
            has_owner_lock = _stat.S_ISREG(owner_lock_path.lstat().st_mode)
        except OSError:
            has_owner_lock = False
        owner_alive = False
        if has_owner_lock:
            from .metric_evaluation import _owner_alive
            owner_alive = _owner_alive(path)
        mirror = self._read_cached_mirror()
        mirror_live = bool(
            isinstance(mirror, dict)
            and mirror.get('connected') is True
            and str(mirror.get('state') or '').strip().lower() == 'live'
        )
        sig = (r_sig, p_sig, has_owner_lock, owner_alive, run_active, mirror_live)
        if prev_entry is not None and prev_entry[0] == sig:
            return True, sig, prev_entry[1]
        try:
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return True, None, None
        if not isinstance(receipt, dict) or receipt.get('status') != 'running':
            return True, sig, None
        if self.run_id is not None and receipt.get('run_id') != self.run_id:
            return False, None, None
        progress = {}
        if p_sig is not None:
            try:
                loaded_prog = json.loads(progress_path.read_text(encoding='utf-8'))
                if isinstance(loaded_prog, dict):
                    progress = loaded_prog
            except (OSError, ValueError):
                progress = {}
        hostname = progress.get('hostname') or receipt.get('hostname')
        if has_owner_lock and not owner_alive:
            # Non-NFS remote sync (e.g. rsync/Colab) or mirror copies .owner.lock without holding
            # a local flock: recognize active remote/mirrored hosts while progress.json is fresh.
            import socket
            remote_fresh = (
                p_st is not None
                and (time.time() - p_st.st_mtime) <= 120.0
                and (
                    mirror_live
                    or (isinstance(hostname, str) and hostname != socket.gethostname())
                )
            )
            if not remote_fresh:
                return True, sig, None
        elif not has_owner_lock and not (run_active or mirror_live):
            return True, sig, None
        training_paused = bool(receipt.get('training_paused', False))
        exec_mode = receipt.get('execution_mode')
        if not isinstance(exec_mode, str) or not exec_mode:
            exec_mode = 'external' if has_owner_lock else ('pause' if training_paused else 'parallel')
        entry = {
            'evaluation_id': str(receipt.get('evaluation_id') or path.name),
            'metric_id': str(receipt.get('metric_id') or ''),
            'status': 'running',
            'source_step': receipt.get('source_step'),
            'execution_mode': exec_mode,
            'configured_execution_mode': receipt.get('configured_execution_mode'),
            'training_paused': training_paused,
            'shared_gpu': bool(receipt.get('shared_gpu', False)),
            'device': progress.get('device') or receipt.get('device'),
            'hostname': hostname,
            'started_at': progress.get('started_at') or receipt.get('started_at'),
            'phase': progress.get('phase') or 'initializing',
            'samples_done': progress.get('samples_done', 0),
            'sample_count': progress.get('sample_count') or receipt.get('sample_count'),
            'progress': progress.get('progress', 0.0),
            'samples_per_second': progress.get('samples_per_second'),
            'elapsed_seconds': progress.get('elapsed_seconds'),
            'eta_seconds': progress.get('eta_seconds'),
        }
        return True, sig, {k: v for k, v in entry.items() if v is not None}

    def _scan_active_evaluations(self, *, run_active=True) -> list[dict]:
        """Cheap stat-cached scan of currently running evaluations (interval + external/multi-host)."""
        eval_root = self.root / 'metrics' / 'evaluations'
        try:
            root_st = eval_root.lstat()
            if not _stat.S_ISDIR(root_st.st_mode):
                self._active_eval_cache = None
                return []
            dir_mtime = root_st.st_mtime_ns
        except OSError:
            self._active_eval_cache = None
            return []

        if self._active_eval_cache is not None:
            cached_mtime, cached_watch_map, cached_list, cached_run_active = self._active_eval_cache
            if cached_mtime == dir_mtime and cached_run_active == run_active:
                if not cached_watch_map:
                    return cached_list
                updated_map = {}
                updated_list = []
                for name, prev in cached_watch_map.items():
                    keep, sig, entry = self._read_active_eval_entry(eval_root / name, prev, run_active=run_active)
                    if keep:
                        updated_map[name] = (sig, entry) if sig is not None else None
                    if entry is not None:
                        updated_list.append(entry)
                self._active_eval_cache = (dir_mtime, updated_map, updated_list, run_active)
                return updated_list

        prev_map = self._active_eval_cache[1] if self._active_eval_cache is not None else {}
        watch_map = {}
        active_list = []
        try:
            entries = sorted(islice(eval_root.iterdir(), MAX_STREAMS + 1), key=lambda p: p.name)
        except OSError:
            return []
        for path in entries:
            name = path.name
            if name in self._completed_eval_dirs or not _EVAL_DIR_RE.fullmatch(name):
                continue
            keep, sig, entry = self._read_active_eval_entry(path, prev_map.get(name), run_active=run_active)
            if keep:
                watch_map[name] = (sig, entry) if sig is not None else None
            if entry is not None:
                active_list.append(entry)
        self._active_eval_cache = (dir_mtime, watch_map, active_list, run_active)
        return active_list

    def public_manifest(self):
        summary = self._read_cached_summary()
        fields = ('schema_version', 'run_id', 'attempt_id', 'attempt_index', 'status', 'steps',
                  'total_steps', 'last_durable_step', 'seconds', 'metrics_catalog',
                  'observation_sha256', 'checkpoint_every', 'preview_every', 'stop_reason', 'possible_lost_steps',
                  'evaluation_schedule', 'training_seconds', 'steps_per_second', 'samples_seen',
                  'global_batch_size', 'hostname', 'remote', 'metric_cadence', 'estimated_training_flops',
                  'federated')
        result = {key: self.manifest[key] for key in fields if key in self.manifest}
        fed_doc = self._read_cached_federated()
        freshest_fed = select_freshest_federated(
            result.get('federated') if isinstance(result.get('federated'), dict) else None,
            summary.get('federated') if (summary and isinstance(summary.get('federated'), dict)) else None,
            fed_doc,
        )
        if isinstance(freshest_fed, dict):
            result['federated'] = freshest_fed
        cfg = self.manifest.get('config') if isinstance(self.manifest.get('config'), dict) else {}
        result['name'] = (
            cfg.get('name')
            or self.manifest.get('name')
            or (summary.get('name') if summary else None)
            or self.root.name
        )

        is_active = False
        try:
            is_active = bool(_insp_mod.check_run_active(self.root)[0])
        except Exception:
            is_active = False

        mirror = self._read_cached_mirror()
        if isinstance(mirror, dict):
            result['mirror'] = dict(mirror)

        raw_status = self.manifest.get('status') or (summary.get('status') if summary else None) or 'waiting'
        if (
            not is_active
            and str(raw_status).strip().lower() in ('running', 'initializing')
            and summary
            and str(summary.get('status') or '').strip().lower() in (
                'stopped', 'complete', 'completed', 'failed', 'interrupted', 'cancelled', 'canceled'
            )
        ):
            raw_status = summary['status']

        if is_active:
            status = 'running'
            active = True
        elif (
            str(raw_status).strip().lower() in ('running', 'initializing')
            and (
                (self.root / '.run.lock').exists()
                or _is_stale_unmodified_dir(self.root)
                or (isinstance(mirror, dict) and not mirror.get('connected'))
            )
        ):
            status = 'stopped'
            active = False
        else:
            status = raw_status
            active = str(status).strip().lower() in ('running', 'training', 'initializing', 'starting')
        running = bool(is_active)

        result['status'] = status
        result['active'] = active
        result['running'] = running

        if 'hostname' not in result or 'remote' not in result:
            try:
                host_info = _insp_mod.inspect_run_host(self.root)
                if host_info.get('hostname') and 'hostname' not in result:
                    result['hostname'] = host_info['hostname']
                if host_info.get('remote') and 'remote' not in result:
                    result['remote'] = True
            except Exception:
                pass
        if isinstance(mirror, dict) and mirror.get('remote_host') and 'hostname' not in result:
            result['hostname'] = mirror['remote_host']

        manifest_for_topo = (
            {**self.manifest, 'federated': result['federated']}
            if isinstance(result.get('federated'), dict)
            else self.manifest
        )
        topo_batch = extract_topology_and_batch(manifest_for_topo, summary)
        result['topology'] = topo_batch['topology']
        result['global_batch_size'] = topo_batch['global_batch_size']
        result['local_batch_size'] = topo_batch['local_batch_size']
        result['microbatch_size'] = topo_batch['microbatch_size']
        result['accumulation_steps'] = topo_batch['accumulation_steps']
        result['batch_label'] = topo_batch['batch_label']
        result['batch_detail'] = topo_batch['batch_detail']

        sps = _finite_nonneg_float(
            self.manifest.get('steps_per_second'),
            self.manifest.get('speed_its'),
            summary.get('steps_per_second') if summary else None,
            summary.get('speed_its') if summary else None,
            summary.get('steps_per_sec') if summary else None,
        )
        if sps is not None and 'steps_per_second' not in result:
            result['steps_per_second'] = sps

        step_val = self.manifest.get('steps')
        if step_val is None and summary:
            step_val = summary.get('step')
        if step_val is not None and 'steps' not in result:
            result['steps'] = step_val
        if 'last_durable_step' not in result and summary:
            durable_step = _nonneg_int(summary.get('last_durable_step'))
            if durable_step is not None:
                result['last_durable_step'] = durable_step
        training_cfg = cfg.get('training') if isinstance(cfg.get('training'), dict) else {}
        total_val = (
            self.manifest.get('total_steps')
            or (summary.get('total_steps') if summary else None)
            or self.manifest.get('max_steps')
            or (summary.get('max_steps') if summary else None)
            or self.manifest.get('target_steps')
            or (summary.get('target_steps') if summary else None)
            or _positive_int(training_cfg.get('steps'))
        )
        if total_val is not None and 'total_steps' not in result:
            result['total_steps'] = total_val

        samples_per_second, eta_seconds = compute_throughput_and_eta(
            active=active,
            step=step_val,
            total_steps=total_val,
            steps_per_second=sps,
            global_batch_size=topo_batch['global_batch_size'],
            summary=summary,
            federated=result.get('federated') if isinstance(result.get('federated'), dict) else None,
        )
        result['samples_per_second'] = samples_per_second
        result['eta_seconds'] = eta_seconds

        fid_health = extract_fid_and_health(self.manifest, summary)
        result['best_fid'] = fid_health['best_fid']
        result['latest_fid'] = fid_health['latest_fid']
        result['best_step'] = fid_health['best_step']
        result['best_metric'] = fid_health['best_metric']
        result['health_alerts'] = fid_health['health_alerts']
        result['warnings'] = fid_health['warnings']

        active_evals = self._scan_active_evaluations(run_active=active)
        result['active_evaluations'] = active_evals
        if active_evals and isinstance(result.get('evaluation_schedule'), dict):
            merged_schedule = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in result['evaluation_schedule'].items()
            }
            for ev in active_evals:
                mid = ev.get('metric_id')
                sched_entry = merged_schedule.get(mid)
                if isinstance(sched_entry, dict) and (
                    sched_entry.get('evaluation_id') == ev.get('evaluation_id')
                    or sched_entry.get('status') == 'running'
                ):
                    for key in ('phase', 'samples_done', 'sample_count', 'progress',
                                'samples_per_second', 'elapsed_seconds', 'eta_seconds',
                                'device', 'hostname', 'started_at', 'execution_mode',
                                'training_paused', 'shared_gpu'):
                        if key in ev:
                            sched_entry[key] = ev[key]
            result['evaluation_schedule'] = merged_schedule
        sched_map = result.get('evaluation_schedule') if isinstance(result.get('evaluation_schedule'), dict) else {}
        result['training_paused_for_evaluation'] = bool(
            any(ev.get('training_paused') for ev in active_evals)
            or any(isinstance(v, dict) and v.get('status') == 'running' and v.get('training_paused') for v in sched_map.values())
        )

        boundary = self.manifest.get('durable_event_boundary')
        if isinstance(boundary, dict):
            result['durable_event_boundary'] = boundary
        result['metric_consistency'] = self.metric_consistency()
        ideals = self._metric_ideals()
        if ideals:
            result['metric_ideals'] = ideals
        return result

    def _metric_ideals(self) -> dict:
        """Cached ideal direction/target map for this run's active catalog and formulation."""
        manifest = self.manifest if isinstance(self.manifest, dict) else {}
        revision = manifest.get('metrics_catalog')
        config_sha = manifest.get('config_sha256')
        cfg = manifest.get('config') if isinstance(manifest.get('config'), dict) else None
        if config_sha is None and cfg is not None:
            cfg_key = _digest({
                k: cfg.get(k)
                for k in ('recipe', 'adversarial', 'adversarial_terms', 'objectives', 'prior_regularizer', 'checkpoints')
                if k in cfg
            })
        else:
            cfg_key = config_sha
        cache_key = (revision, cfg_key)
        if self._ideals_cache is not None and self._ideals_cache[0] == cache_key:
            return self._ideals_cache[1]
        catalog = None
        if isinstance(revision, str) and _HEX.fullmatch(revision):
            try:
                from .metrics import read_catalog
                catalog = read_catalog(
                    self.root,
                    revision,
                    _open_file=lambda path: _open(self.root, path.relative_to(self.root).as_posix()),
                )
            except (OSError, ValueError, KeyError):
                catalog = None
        from .metric_ideals import catalog_metric_ideals
        ideals = catalog_metric_ideals(catalog, config=cfg)
        self._ideals_cache = (cache_key, ideals)
        return ideals

    def model_summary(self):
        """The run's formulation, losses, optimizers and networks (torch-free).

        Built from the recorded configuration plus, when training or a backfill
        wrote one for this exact configuration, the bounded model.json detail.
        Cached until the configuration, the catalog, that file or the attempt changes.
        """
        from .model_description import MAX_MODEL_BYTES, MODEL_FILE, describe_run
        from .metrics import read_catalog
        manifest = self.manifest
        if not isinstance(manifest.get('config'), dict):
            raise FileNotFoundError('No model configuration recorded for this run')
        try:
            info = (self.root / MODEL_FILE).lstat()
            signature = (info.st_mtime_ns, info.st_size)
        except OSError:
            signature = None
        # The document also carries per-attempt manifest fields (provenance,
        # warnings, attempt and step counts), so they are part of the key.
        attempt = json.dumps([manifest.get(k) for k in ('attempt_id', 'attempt_index', 'total_steps',
                                                         'global_batch_size', 'source', 'runtime', 'warnings')],
                             sort_keys=True, default=str)
        key = (manifest.get('config_sha256'), manifest.get('metrics_catalog'), signature, attempt)
        if self._model_cache is not None and self._model_cache[0] == key:
            return self._model_cache[1]
        recorded = None
        if signature is not None:
            try:
                recorded = read_json(self.root, MODEL_FILE, max_bytes=MAX_MODEL_BYTES)
            except ValueError:
                recorded = None
        catalog = None
        if manifest.get('metrics_catalog'):
            try:
                catalog = read_catalog(self.root, manifest['metrics_catalog'],
                    _open_file=lambda path: _open(self.root, path.relative_to(self.root).as_posix()))
            except (OSError, ValueError, KeyError):
                catalog = None
        result = describe_run(manifest, recorded=recorded, catalog=catalog)
        result['run_id'] = self.run_id
        if signature is not None and recorded is None:
            for entry in result['networks']:
                if 'reuse_of' not in entry:
                    entry['graph'] = {'status': 'unavailable', 'reason': 'model.json is unreadable or exceeds its byte budget'}
        self._model_cache = (key, result)
        return result

    def metric_consistency(self):
        """Report projection progress separately from the durable training prefix.

        This is server-observed projection progress, not an acknowledgement that
        a particular browser has rendered those frames or a new durability check.
        A caught-up training tail alone says nothing about the metric projector.
        """
        boundary = self.manifest.get('durable_event_boundary')
        result = {'status': 'unavailable', 'committed_step': None,
                  'committed_offset': None, 'projected_offset': None}
        if (not isinstance(boundary, dict) or boundary.get('run_id') != self.run_id
                or type(boundary.get('offset')) is not int or boundary['offset'] < 1
                or type(boundary.get('step')) is not int or boundary['step'] < 0):
            return result
        result.update(committed_step=boundary['step'], committed_offset=boundary['offset'])
        stream = self.streams.get('projection:' + MapSpec().revision)
        if stream is not None and stream.error:
            return result
        projected = stream.projected_offset if stream is not None else None
        result.update(projected_offset=projected,
                      status='caught_up' if projected is not None and projected >= boundary['offset'] else 'pending')
        return result

    def artifact_index(self):
        result = {'schema_version': 1, 'artifacts': {
            key: {name: value for name, value in record.items() if name != 'path'}
            for key, record in self.artifacts.items()}}
        if self.artifact_error:
            result['error'] = self.artifact_error
        return result

    def _relocator(self):
        """Map an indexed path to one relative to this run directory.

        Producers record paths relative to the run; older runs hold absolute
        paths, which name the old location once a run is moved, renamed or copied. The old run directory is the longest prefix
        whose remainder exists here; it is found once and reused for the index.
        """
        stale_prefixes = []

        def relative_path(value):
            path = Path(value)
            # A rooted path without a drive (`/x` on Windows) is not relative.
            if not path.root:
                return path.as_posix()
            try:
                return path.relative_to(self.root).as_posix()
            except ValueError:
                pass
            parts = path.parts
            for prefix in stale_prefixes:
                if parts[:len(prefix)] == prefix:
                    return Path(*parts[len(prefix):]).as_posix()
            for split in range(1, len(parts)):
                remainder = Path(*parts[split:])
                if (self.root / remainder).exists():
                    stale_prefixes.append(parts[:split])
                    return remainder.as_posix()
            raise ValueError(f'Indexed file {path.name!r} is not inside this run')
        return relative_path

    async def refresh_artifacts(self):
        async with self._artifact_lock:
            def inventory():
                signature = [self.manifest.get('sample_path')]
                for relative in ('previews/index.json', 'artifacts/index.json'):
                    path = self.root / relative
                    try:
                        stat = path.lstat()
                        signature.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
                    except FileNotFoundError:
                        signature.append(None)
                files_sig = artifact_files_signature(self.root)
                indexed_changed = signature != self._artifact_signature
                files_changed = files_sig != self._artifact_files_signature
                if not indexed_changed and not files_changed:
                    return None
                if not indexed_changed:
                    return signature, files_sig, self.artifacts, self.artifact_error
                try:
                    return signature, files_sig, collect(signature), None
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    # An optional bad index must not fail the run: keep what was
                    # served, report it once, and retry only when the files change.
                    return signature, files_sig, self.artifacts, f'Artifact index unavailable: {exc}'

            def collect(signature):
                records = {}
                relative_path = self._relocator()

                def placed(record, value):
                    # A file the index names but this run no longer holds is
                    # unavailable on its own; the rest of the index still serves.
                    try:
                        record['path'] = relative_path(value)
                    except ValueError as exc:
                        record.update(path=None, status='unavailable', reason=str(exc))
                    return record
                if signature[1] is not None:
                    index = read_json(self.root, 'previews/index.json',
                                      max_bytes=PREVIEW_INDEX_BYTES)
                    previews = index.get('previews')
                    if (index.get('schema_version') != 1 or index.get('run_id') != self.run_id
                            or not isinstance(previews, list) or len(previews) > MAX_PREVIEWS):
                        raise ValueError('Invalid bounded preview index')
                    for preview in previews:
                        identity = preview['identity']
                        # Digest keys stay the artifact identity; `name` indexes the
                        # source across steps so a viewer can group its history.
                        key = 'preview-' + _digest(identity)[:32]
                        name = _sample_name(preview.get('name'), identity.get('name'))
                        if preview.get('representation') != 'png':
                            records[key] = placed(dict(bytes=preview['bytes'],
                                sha256=preview.get('sha256'), role='sample', modality='tensor', name=name,
                                media_type='application/json', provenance=dict(identity, step=preview['step'], name=name),
                                shape=preview['shape']), preview['path'])
                            if not isinstance(records[key]['sha256'], str) and 'status' not in records[key]:
                                records[key].update(status='unavailable', reason='Preview predates indexed content digests')
                        from .previews import MAX_INPUT_GRIDS, MAX_EXTRA_GRIDS
                        grid_fields = (('image_grid', '-grid'), ('real_image_grid', '-real-grid')) + tuple(
                            (f'input_image_grid_{n}', f'-input-{n}') for n in range(MAX_INPUT_GRIDS)) + tuple(
                            (f'extra_image_grid_{n}', f'-extra-{n}') for n in range(MAX_EXTRA_GRIDS)) + (
                            ('comparison_image_grid', '-comparison'),)
                        for field, suffix in grid_fields:
                            grid = preview.get(field)
                            if grid is None:
                                continue
                            grid_name = _sample_name(grid.get('name'), name if field == 'image_grid' else 'x')
                            record = dict(bytes=grid['bytes'],
                                sha256=grid['sha256'], role='sample', modality='image', media_type='image/png',
                                name=grid_name,
                                provenance=dict(identity, step=preview['step'], name=grid_name),
                                width=grid['width'], height=grid['height'])
                            if field == 'image_grid':
                                record['shape'] = preview['shape']
                            records[key + suffix] = placed(record, grid['path'])
                if signature[2] is not None:
                    index = read_json(self.root, 'artifacts/index.json')
                    indexed = index.get('artifacts')
                    if index.get('schema_version') != 1 or not isinstance(indexed, dict) or len(indexed) > 256:
                        raise ValueError('Invalid bounded artifact index')
                    for key, record in indexed.items():
                        if key in records or not isinstance(key, str) or not 1 <= len(key) <= 128:
                            raise ValueError('Invalid/duplicate artifact ID')
                        # Explicit indexes may name their source; otherwise the stable
                        # artifact ID is its own group name.
                        records[key] = placed(dict(record, name=_sample_name(record.get('name'), key)),
                                              record['path'])
                if signature[0]:
                    try:
                        path = relative_path(signature[0])
                    except ValueError:
                        path = Path(signature[0]).name
                    key = 'final-sample-' + _digest(path)[:32]
                    sample_stat = None
                    try:
                        st = (self.root / path).lstat()
                        sample_stat = (path, st.st_ino, st.st_size, st.st_mtime_ns)
                    except OSError:
                        sample_stat = None
                    cached_sample = self._final_sample_cache
                    if (sample_stat is not None and cached_sample is not None
                            and cached_sample[0] == sample_stat):
                        records[key] = dict(cached_sample[1])
                    else:
                        try:
                            data = read_bytes(self.root, path, max_bytes=16 * 1048576)
                            payload = json.loads(data)
                            saved = payload.get('identity') if isinstance(payload.get('identity'), dict) else {}
                            name = _sample_name(payload.get('name'), saved.get('name'))
                            rec = dict(path=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                role='sample', modality='tensor', media_type='application/json', name=name,
                                # `final` marks the run's finished sample so a viewer can
                                # name it rather than showing another anonymous tensor.
                                provenance=dict(saved, step=payload.get('step'), name=name, final=True),
                                shape=payload.get('shape'))
                            records[key] = rec
                            if sample_stat is not None:
                                self._final_sample_cache = (sample_stat, dict(rec))
                        except (ValueError, OSError) as exc:
                            records[key] = dict(status='unavailable', role='sample', reason=str(exc), name='final')
                            self._final_sample_cache = None
                return records
            result = await asyncio.to_thread(inventory)
            if result is not None:
                previous = self.artifact_error
                self._artifact_signature, self._artifact_files_signature, self.artifacts, self.artifact_error = result
                if self.artifact_error != previous:
                    self.notify('discovery_error', {'reason': self.artifact_error or '',
                                                    'status': 'error' if self.artifact_error else 'available'})
                self.notify('artifacts', {
                    'revision': _digest(self.artifact_index()),
                    'files_revision': _digest(self._artifact_files_signature),
                })

    def retire(self, reason):
        """Stop serving this run: every subscriber is told to reconnect.

        A live view must never keep its heartbeat while its tails are gone, or
        the page would show a frozen run as "Live stream".
        """
        for subscriber in list(self.subscribers):
            # A closed subscriber delivers one queued frame, so drop pending
            # frames and leave only the reason the page must reconnect.
            while not subscriber.queue.empty():
                subscriber.queue.get_nowait()
            subscriber.size = 0
            subscriber.offer('reset_required', {'reason': reason})
            subscriber.closed = True
        self._closed = True
        for waiters in self._frame_waiters.values():
            for ev in list(waiters):
                ev.set()
        tasks = [s.task for s in self.streams.values()] + [job.task for job in self.jobs.values()]
        if self._discovery:
            tasks.append(self._discovery)
        for task in tasks:
            if task:
                task.cancel()

    async def close(self):
        self._closed = True
        for waiters in self._frame_waiters.values():
            for ev in list(waiters):
                ev.set()
        tasks = [s.task for s in self.streams.values()] + [job.task for job in self.jobs.values()]
        if self._discovery:
            tasks.append(self._discovery)
        for task in tasks:
            if task:
                task.cancel()
        await asyncio.gather(*(t for t in tasks if t), return_exceptions=True)

    def notify(self, event, value):
        for subscriber in list(self.subscribers):
            subscriber.offer(event, value)

    def _register(self, stream_id):
        if stream_id in self.streams:
            return
        if len(self.streams) >= MAX_STREAMS:
            raise ValueError(f'Run exceeds {MAX_STREAMS} registered observation streams')
        stream = Stream(stream_id)
        self.streams[stream_id] = stream
        self.notify('stream_added', {'stream_id': stream_id})
        stream.task = asyncio.create_task(self._tail(stream))

    def view_cache_dir(self, map_revision):
        """Where this run's bootstrap caches for one map revision live."""
        owner = _digest({'root': str(self.root), 'run_id': self.run_id})[:32]
        return (self.cache_dir or view_cache_root()) / owner / map_revision

    def _source_file(self, stream_id):
        if stream_id in self.source_paths:
            return self.root / self.source_paths[stream_id]
        return self.root / 'views' / stream_id[11:] / 'contributions.jsonl'

    def _file_identity(self, stream_id):
        try:
            stat = self._source_file(stream_id).stat()
        except OSError:
            return None
        return stat.st_dev, stat.st_ino, stat.st_size

    def _recover_failed_streams(self):
        """Re-register a failed stream once its file was replaced or truncated.

        A stream whose history became unreadable stays failed (and visible) while
        its file is unchanged; a rebuilt projection or a cleaned run gets a new
        tail from its start, and connected viewers are told to reload.
        """
        for stream_id, failed in list(self._failed.items()):
            current = self._file_identity(stream_id)
            if current is None or (current[:2] == failed[:2] and current[2] >= failed[2]):
                continue
            del self._failed[stream_id]
            self.streams.pop(stream_id, None)
            self._remove_tail_checkpoint(stream_id)
            if stream_id == 'training':
                self.attempts.clear()
            else:
                for job in self.jobs.values():
                    if job.task:
                        job.task.cancel()
                self.jobs.clear()
            self._register(stream_id)
            self.notify('reset_required', {'stream_id': stream_id, 'reason': 'Observation stream was rebuilt'})

    async def discover(self):
        # Bad/over-budget optional inventories must not freeze run metadata or
        # trigger endless bootstrap resets for already registered consumers.
        self._recover_failed_streams()
        previous = self.discovery_error
        try:
            await self._discover()
            self.discovery_error = None
        except (OSError, ValueError, KeyError) as exc:
            self.discovery_error = str(exc)
        if self.discovery_error != previous:
            self.notify('discovery_error', {'reason': self.discovery_error or '', 'status': 'error' if self.discovery_error else 'available'})

    async def _discover(self):
        known = set(self.streams)
        run_id = self.run_id
        root = self.root

        def scan():
            new_projections = []
            new_evaluations = []
            for relative, kind in (('views', 'projection'), ('metrics/evaluations', 'evaluation')):
                directory = root / relative
                if not directory.exists():
                    continue
                found = list(islice(directory.iterdir(), MAX_STREAMS + 1))
                if len(found) > MAX_STREAMS:
                    raise ValueError('Run exceeds bounded observation directory count')
                for path in sorted(found):
                    if kind == 'projection':
                        if not _HEX.fullmatch(path.name):
                            continue
                        stream_id = 'projection:' + path.name
                        if stream_id in known:
                            continue
                        if path.is_symlink() or not path.is_dir() or not (path / 'projection.json').is_file():
                            continue
                        new_projections.append(stream_id)
                    elif kind == 'evaluation':
                        if not _EVAL_DIR_RE.fullmatch(path.name):
                            continue
                        stream_id = 'evaluation:' + path.name
                        if stream_id in known:
                            continue
                        if path.is_symlink() or not path.is_dir() or not (path / 'stream.json').is_file():
                            continue
                        record = read_json(root, relative + '/' + path.name + '/stream.json')
                        expected = relative + '/' + path.name + '/events.jsonl'
                        if (record.get('schema_version') != 1 or record.get('run_id') != run_id
                                or record.get('stream_id') != stream_id or record.get('stream_generation') != path.name
                                or record.get('path') != expected):
                            raise ValueError('Invalid evaluation stream registration')
                        new_evaluations.append((stream_id, expected))
            return new_projections, new_evaluations

        new_projections, new_evaluations = await asyncio.to_thread(scan)
        for stream_id in new_projections:
            self._register(stream_id)
        for stream_id, expected in new_evaluations:
            self.source_paths[stream_id] = expected
            self._register(stream_id)

    async def _watch(self):
        while True:
            self._watch_wakeup.clear()
            try:
                if self.run_id is None:
                    await self._activate()
                    try:
                        await asyncio.wait_for(self._watch_wakeup.wait(), timeout=self.poll_seconds)
                    except asyncio.TimeoutError:
                        pass
                    continue
                await self.discover()
                manifest = await asyncio.to_thread(read_json, self.root, 'manifest.json')
                if manifest.get('run_id') != self.run_id:
                    raise ValueError('Observed run identity changed')
                prev_summary_sig = self._summary_cache[0] if self._summary_cache is not None else None
                await asyncio.to_thread(self._read_cached_summary)
                new_summary_sig = self._summary_cache[0] if self._summary_cache is not None else None
                prev_fed_sig = self._federated_cache[0] if self._federated_cache is not None else None
                await asyncio.to_thread(self._read_cached_federated)
                new_fed_sig = self._federated_cache[0] if self._federated_cache is not None else None
                fed_changed = new_fed_sig != prev_fed_sig
                prev_mirror_sig = self._mirror_cache[0] if self._mirror_cache is not None else None
                mirror = await asyncio.to_thread(self._read_cached_mirror)
                new_mirror_sig = self._mirror_cache[0] if self._mirror_cache is not None else None
                mirror_changed = new_mirror_sig != prev_mirror_sig
                if mirror is not None or (self.root / '.run.lock').exists():
                    run_active = await asyncio.to_thread(lambda: bool(_insp_mod.check_run_active(self.root)[0]))
                else:
                    run_active = str(manifest.get('status') or '').strip().lower() in ('running', 'training', 'initializing', 'starting')
                active_evals = await asyncio.to_thread(self._scan_active_evaluations, run_active=run_active)
                active_sig = json.dumps(active_evals, sort_keys=True, default=str)
                active_changed = active_sig != self._active_eval_signature
                self._active_eval_signature = active_sig
                revision = self._metadata_key(manifest, mirror)
                changed = (
                    manifest != self.manifest
                    or new_summary_sig != prev_summary_sig
                    or active_changed
                    or mirror_changed
                    or (fed_changed and not isinstance(manifest.get('federated'), dict))
                )
                self.manifest = manifest
                await self.refresh_artifacts()
                if fed_changed:
                    fed_snap = self.federated_snapshot()
                    if fed_snap is not None:
                        self.notify('federated', {'federated': fed_snap})
                if changed:
                    self.notify('heartbeat', {'run': self.public_manifest()})
                if revision != self.metadata_revision:
                    self.manifest, self.metadata_revision = manifest, revision
                    self.notify('metadata', {'run': self.public_manifest(), 'revision': revision})
            except (OSError, ValueError, KeyError) as exc:
                self.notify('reset_required', {'reason': str(exc)})
            try:
                await asyncio.wait_for(self._watch_wakeup.wait(), timeout=self.poll_seconds)
            except asyncio.TimeoutError:
                pass

    def _page(self, stream_id, cursor, *, limit=256, include_cursors=True, max_bytes=4 * 1048576,
              _source_offsets_out=None):
        def safe_open(path):
            return _open(self.root, Path(path).relative_to(self.root).as_posix())
        if stream_id in self.source_paths:
            source = self.root / self.source_paths[stream_id]
            if not source.exists():
                raise FileNotFoundError('Training event stream has not been published yet')
            page = read_event_page(source.parent, cursor, limit=limit, max_bytes=max_bytes,
                include_cursors=include_cursors, _open_file=safe_open,
                _stream_identity={'run_id': self.run_id, 'stream_id': stream_id,
                                  'stream_generation': self.run_id if stream_id == 'training' else stream_id[11:]})
            run_id = self.run_id
            for event in page['events']:
                if event.get('run_id') != run_id or event.get('stream_id', 'training') != stream_id:
                    raise ValueError('Source document run/stream identity differs from its registration')
            return page['events'], page.get('event_cursors', []), page
        if not stream_id.startswith('projection:') or not _HEX.fullmatch(stream_id[11:]):
            raise ValueError('Unknown stream selector')
        if not (self.root / 'views' / stream_id[11:] / 'contributions.jsonl').exists():
            raise FileNotFoundError('Projection log has not been published yet')
        page = read_projection_page(self.root, stream_id[11:], cursor, limit=limit,
            max_bytes=max_bytes, include_cursors=include_cursors, _open_file=safe_open,
            _source_offsets_out=_source_offsets_out)
        run_id = self.run_id
        if any(frame['source']['run_id'] != run_id for frame in page['frames']):
            raise ValueError('Projection document run identity differs from the selected run')
        return page['frames'], page['frame_cursors'], page

    def page(self, stream_id, cursor, *, limit=256):
        return self._page(stream_id, cursor, limit=limit, include_cursors=True, max_bytes=4 * 1048576)

    def _tail_cache_path(self, stream_id):
        if self.run_id is None or (stream_id != 'training' and not stream_id.startswith('projection:')):
            return None
        return self.view_cache_dir('_tail') / (_digest(stream_id)[:32] + '.json')

    def _remove_tail_checkpoint(self, stream_id):
        path = self._tail_cache_path(stream_id)
        if path is None:
            return
        try:
            if not path.is_symlink():
                path.unlink(missing_ok=True)
        except OSError:
            pass

    def _load_tail_checkpoint(self, stream_id):
        """Restore a persisted tail cursor only after verifying its authoritative boundary."""
        path = self._tail_cache_path(stream_id)
        if path is None:
            return None
        try:
            if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
                return None
            raw = path.read_bytes()
            if len(raw) > 262144:
                return None
            saved = json.loads(raw)
        except (OSError, ValueError):
            return None
        if (not isinstance(saved, dict) or saved.get('schema_version') != 1
                or saved.get('run_id') != self.run_id or saved.get('stream_id') != stream_id):
            return None
        cursor = saved.get('cursor')
        seq = saved.get('sequence')
        if type(cursor) is not str or not 1 <= len(cursor) <= 4096 or type(seq) is not int or seq < 1:
            return None
        if stream_id == 'training':
            gen = saved.get('generation')
            attempts = saved.get('attempts')
            if (gen is not None and (type(gen) is not str or not 1 <= len(gen) <= 128)) or not isinstance(attempts, dict) or len(attempts) > MAX_ATTEMPTS:
                return None
            for att_id, info in attempts.items():
                if (type(att_id) is not str or not 1 <= len(att_id) <= 128
                        or not isinstance(info, dict) or set(info) != {'parent', 'restored_step'}
                        or (info['parent'] is not None and type(info['parent']) is not str)
                        or type(info['restored_step']) is not int or info['restored_step'] < 0):
                    return None
        else:
            proj_offset = saved.get('projected_offset')
            if type(proj_offset) is not int or proj_offset < 1:
                return None
        try:
            # Validates file identity, offset <= size, stream generation, and 256-byte SHA256 anchor.
            self._page(stream_id, cursor, limit=1, include_cursors=False, max_bytes=65536)
        except (OSError, ValueError, FileNotFoundError):
            self._remove_tail_checkpoint(stream_id)
            return None
        return saved

    def _save_tail_checkpoint(self, stream_id, payload):
        if self._closed:
            return
        path = self._tail_cache_path(stream_id)
        if path is None:
            return
        try:
            with _VIEW_CACHE_PRUNE_LOCK:
                if self._closed:
                    return
                directory = path.parent
                owner = directory.parent
                for _ in range(2):
                    if directory.is_symlink() or owner.is_symlink():
                        return
                    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                if path.is_symlink():
                    return
                tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
                tmp.write_bytes(_json(payload).encode('utf-8'))
                os.replace(tmp, path)
                _prune_view_cache_runs_locked(owner)
        except OSError:
            pass

    def _index_source(self, event):
        if event.get('event') in ('start', 'resume'):
            attempt = event['attempt_id']
            if attempt in self.attempts or event['sequence'] != 1:
                raise ValueError('Duplicate or misplaced attempt lifecycle event')
            if event.get('parent_attempt_id') is not None and not isinstance(event['parent_attempt_id'], str):
                raise ValueError('Invalid recovery parent attempt identity')
            if attempt not in self.attempts and len(self.attempts) >= MAX_ATTEMPTS:
                raise ValueError('Run exceeds bounded lineage index of 4096 attempts')
            self.attempts[attempt] = {'parent': event.get('parent_attempt_id'),
                                     'restored_step': event.get('restored_step', 0)}
            self.notify('bootstrap_ready', {'status': 'lineage_ready'})

    def _tail_catchup_page(self, stream_id, cursor, generation, projected_offset, sequence):
        """Read and validate one large page off the event loop when no raw frame subscriber listens."""
        is_source = stream_id in self.source_paths
        is_training = stream_id == 'training'
        is_projection = stream_id.startswith('projection:')
        source_offsets = [] if is_projection else None
        frames, _, page = self._page(stream_id, cursor, limit=8192, include_cursors=False,
                                     max_bytes=8 * 1048576, _source_offsets_out=source_offsets)
        run_id = self.run_id
        lifecycle = []
        if is_projection:
            if source_offsets and len(source_offsets) == len(frames):
                for frame, offset in zip(frames, source_offsets, strict=True):
                    src = frame['source']
                    if src['stream_id'] != 'training' or src['stream_generation'] != run_id:
                        raise ValueError('Metric projection is not from the training stream')
                    if offset <= (projected_offset or 0):
                        raise ValueError('Projection source cursor did not advance')
                    projected_offset = offset
                    sequence = frame['projection_sequence']
            else:
                for frame in frames:
                    src = frame['source']
                    if src['stream_id'] != 'training' or src['stream_generation'] != run_id:
                        raise ValueError('Metric projection is not from the training stream')
                    offset = _fast_cursor_offset(frame['source_cursor'])
                    if offset <= (projected_offset or 0):
                        raise ValueError('Projection source cursor did not advance')
                    projected_offset = offset
                    sequence = frame['projection_sequence']
        else:
            for frame in frames:
                if is_source:
                    gen = frame.get('stream_generation', frame['run_id'])
                    if generation is not None and generation != gen:
                        raise ValueError('Source stream generation changed')
                    generation = gen
                if is_training and frame.get('event') in ('start', 'resume'):
                    lifecycle.append(frame)
                sequence = frame.get('projection_sequence', sequence + 1)
        return len(frames), lifecycle, generation, projected_offset, sequence, page['cursor'], page['has_more']

    def _wake_frame_waiters(self, stream_id):
        for ev in list(self._frame_waiters.get(stream_id, ())):
            ev.set()

    async def _tail(self, stream):
        saved_seq = 0
        last_saved_at = 0.0
        if stream.cursor is None and (stream.stream_id == 'training' or stream.stream_id.startswith('projection:')):
            restored = await asyncio.to_thread(self._load_tail_checkpoint, stream.stream_id)
            if restored is not None:
                stream.cursor = restored['cursor']
                stream.sequence = restored['sequence']
                saved_seq = stream.sequence
                last_saved_at = time.monotonic()
                if stream.stream_id == 'training':
                    stream.generation = restored.get('generation')
                    if restored.get('attempts'):
                        self.attempts.update(restored['attempts'])
                        self.notify('bootstrap_ready', {'status': 'lineage_ready'})
                else:
                    stream.projected_offset = restored['projected_offset']
        tail_wakeup = asyncio.Event()
        self._tail_wakeups[stream.stream_id] = tail_wakeup
        try:
            while True:
                tail_wakeup.clear()
                try:
                    wants_frames = any(
                        getattr(subscriber, '_deliver_frames', True) and subscriber.accepts(stream.stream_id)
                        for subscriber in self.subscribers
                    )
                    if not wants_frames:
                        # Serialize bulk cold catchup pages across streams on this run
                        # to avoid Python GIL thrashing between training & projection scans.
                        if not stream.caught_up:
                            async with self._catchup_lock:
                                count, lifecycle, generation, projected_offset, sequence, next_cursor, has_more = (
                                    await asyncio.to_thread(
                                        self._tail_catchup_page,
                                        stream.stream_id,
                                        stream.cursor,
                                        stream.generation,
                                        stream.projected_offset,
                                        stream.sequence,
                                    )
                                )
                        else:
                            count, lifecycle, generation, projected_offset, sequence, next_cursor, has_more = (
                                await asyncio.to_thread(
                                    self._tail_catchup_page,
                                    stream.stream_id,
                                    stream.cursor,
                                    stream.generation,
                                    stream.projected_offset,
                                    stream.sequence,
                                )
                            )
                        stream.generation = generation
                        stream.projected_offset = projected_offset
                        for ev in lifecycle:
                            self._index_source(ev)
                        stream.sequence = sequence
                        stream.cursor = next_cursor
                        had_frames = count > 0
                        if had_frames:
                            self._wake_frame_waiters(stream.stream_id)
                    else:
                        frames, cursors, page = await asyncio.to_thread(self.page, stream.stream_id, stream.cursor, limit=2048)
                        for idx, (frame, cursor) in enumerate(zip(frames, cursors, strict=True), 1):
                            if stream.stream_id in self.source_paths:
                                generation = frame.get('stream_generation', frame['run_id'])
                                if stream.generation is not None and stream.generation != generation:
                                    raise ValueError('Source stream generation changed')
                                stream.generation = generation
                            if stream.stream_id == 'training':
                                self._index_source(frame)
                            elif stream.stream_id.startswith('projection:'):
                                if frame['source']['stream_id'] != 'training' or frame['source']['stream_generation'] != self.run_id:
                                    raise ValueError('Metric projection is not from the training stream')
                                offset = _fast_cursor_offset(frame['source_cursor'])
                                if offset <= (stream.projected_offset or 0):
                                    raise ValueError('Projection source cursor did not advance')
                                stream.projected_offset = offset
                            stream.cursor = cursor
                            stream.sequence = frame.get('projection_sequence', stream.sequence + 1)
                            envelope = {'stream_id': stream.stream_id, 'cursor': cursor, 'frame': frame}
                            for subscriber in list(self.subscribers):
                                if getattr(subscriber, '_deliver_frames', True) and subscriber.accepts(stream.stream_id):
                                    subscriber.offer('frame', envelope)
                            if idx % 32 == 0:
                                self._wake_frame_waiters(stream.stream_id)
                                await asyncio.sleep(0)
                        stream.cursor = page['cursor']
                        has_more = page['has_more']
                        had_frames = bool(frames)
                        if had_frames:
                            self._wake_frame_waiters(stream.stream_id)
                    was_caught_up = stream.caught_up
                    stream.caught_up = not has_more
                    if stream.caught_up and not was_caught_up:
                        self.notify('bootstrap_ready', {'stream_id': stream.stream_id, 'status': 'index_ready'})
                    stream.error = None
                    if (not self._closed and stream.caught_up and stream.cursor is not None
                            and stream.sequence >= TAIL_CACHE_MIN_SEQUENCE
                            and stream.sequence > saved_seq
                            and (stream.stream_id == 'training' or stream.stream_id.startswith('projection:'))):
                        now = time.monotonic()
                        if saved_seq == 0 or (stream.sequence - saved_seq) >= 256 or (now - last_saved_at) >= 5.0:
                            cp_payload = {
                                'schema_version': 1,
                                'run_id': self.run_id,
                                'stream_id': stream.stream_id,
                                'cursor': stream.cursor,
                                'sequence': stream.sequence,
                            }
                            if stream.stream_id == 'training':
                                cp_payload['generation'] = stream.generation
                                cp_payload['attempts'] = dict(self.attempts)
                            else:
                                cp_payload['projected_offset'] = stream.projected_offset
                            saved_seq = stream.sequence
                            last_saved_at = now
                            await asyncio.to_thread(self._save_tail_checkpoint, stream.stream_id, cp_payload)
                    if had_frames and stream.stream_id == 'projection:' + MapSpec().revision:
                        self.notify('heartbeat', {'run': self.public_manifest()})
                    if not has_more:
                        if stream.stream_id.startswith('evaluation:') and stream.caught_up and stream.sequence >= 1:
                            return
                        try:
                            await asyncio.wait_for(tail_wakeup.wait(), timeout=self.poll_seconds)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(0)
                except FileNotFoundError as exc:
                    if stream.projected_offset is not None:
                        changed = stream.error != str(exc)
                        stream.error = str(exc)
                        if changed and stream.stream_id == 'projection:' + MapSpec().revision:
                            self.notify('heartbeat', {'run': self.public_manifest()})
                    try:
                        await asyncio.wait_for(tail_wakeup.wait(), timeout=self.poll_seconds)
                    except asyncio.TimeoutError:
                        pass
                except (OSError, ValueError, KeyError) as exc:
                    stream.error = str(exc)
                    # Corrupt/replaced complete history must not be silently skipped:
                    # this tail ends, and discovery starts a new one only when the
                    # file itself is replaced.
                    self._failed[stream.stream_id] = self._file_identity(stream.stream_id) or (None, None, 0)
                    self._remove_tail_checkpoint(stream.stream_id)
                    if stream.stream_id == 'projection:' + MapSpec().revision:
                        self.notify('heartbeat', {'run': self.public_manifest()})
                    self.notify('reset_required', {'stream_id': stream.stream_id, 'reason': str(exc)})
                    self._wake_frame_waiters(stream.stream_id)
                    return
        finally:
            self._tail_wakeups.pop(stream.stream_id, None)

    @staticmethod
    def validate_stream_options(stream_id, *, framing='raw', frames=True, series=None, target_fps=None):
        """Validate optional framing/control/series query parameters before starting SSE."""
        if framing not in VALID_STREAM_FRAMING:
            raise ValueError(f'framing must be one of {", ".join(VALID_STREAM_FRAMING)}')
        if type(frames) is not bool:
            raise ValueError('frames must be a boolean')
        resolved_fps = DEFAULT_STREAM_TARGET_FPS
        if target_fps is not None:
            resolved_fps = validate_target_fps(target_fps, 'target_fps', low=MIN_STREAM_FPS, high=MAX_STREAM_FPS)
        series_set = None
        if series is not None:
            if not isinstance(series, (list, tuple, set, frozenset)) or not 1 <= len(series) <= 32:
                raise ValueError('series must list 1..32 metric IDs')
            if any(not isinstance(item, str) or not 1 <= len(item) <= 256 for item in series):
                raise ValueError('Invalid metric ID in series filter')
            series_set = frozenset(series)
        if framing == 'adaptive' and frames and not stream_id.startswith('projection:'):
            raise ValueError('Adaptive framing requires a projection stream selector')
        return framing, frames, series_set, resolved_fps

    def check_subscription(self, stream_id, *, framing='raw', frames=True, series=None, target_fps=None):
        """Raise ValueError unless `subscribe(stream_id)` would succeed now."""
        if len(self.subscribers) >= MAX_SUBSCRIBERS:
            raise ValueError(f'Viewer has reached its {MAX_SUBSCRIBERS}-consumer limit')
        if stream_id != '*' and stream_id != 'training' and not (
                (stream_id.startswith('projection:') and _HEX.fullmatch(stream_id[11:])) or
                (stream_id.startswith('evaluation:') and _EVAL_DIR_RE.fullmatch(stream_id[11:]))):
            raise ValueError('Invalid stream selector')
        self.validate_stream_options(stream_id, framing=framing, frames=frames, series=series, target_fps=target_fps)

    def subscribe(self, stream_id, *, frames=True):
        self.check_subscription(stream_id)
        subscriber = Subscriber(stream_id, max_bytes=MAX_QUEUE_BYTES)
        subscriber._deliver_frames = bool(frames)
        self.subscribers.add(subscriber)
        # No await between registration and snapshot: queued live suffix starts
        # after these watermarks. Historical replay through them cannot lose events.
        watermarks = {key: value.cursor for key, value in self.streams.items() if subscriber.accepts(key)}
        return subscriber, watermarks

    def _subscribe_control(self, stream_id, *, framing='raw', frames=True, series=None, target_fps=None):
        self.check_subscription(stream_id, framing=framing, frames=frames, series=series, target_fps=target_fps)
        subscriber = _ControlSubscriber(stream_id, max_bytes=MAX_QUEUE_BYTES)
        self.subscribers.add(subscriber)
        watermarks = {
            key: value.cursor
            for key, value in self.streams.items()
            if stream_id == '*' or key == stream_id
        }
        return subscriber, watermarks

    async def _control_events(self, stream_id, *, heartbeat_seconds=15.0):
        subscriber, watermarks = self._subscribe_control(stream_id, frames=False)
        try:
            yield sse('ready', {'streams': watermarks, 'run': self.public_manifest()})
            while True:
                if subscriber.closed and not subscriber.has_pending():
                    return
                try:
                    encoded = await subscriber._poll(heartbeat_seconds)
                except asyncio.TimeoutError:
                    if subscriber.closed and not subscriber.has_pending():
                        return
                    yield sse('heartbeat', {'run': self.public_manifest()})
                    continue
                if encoded is None:
                    return
                yield encoded
                if subscriber.closed and not subscriber.has_pending():
                    return
        finally:
            self.subscribers.discard(subscriber)

    async def _framed_events(
        self,
        stream_id,
        cursor=None,
        *,
        series=None,
        target_fps=DEFAULT_STREAM_TARGET_FPS,
        heartbeat_seconds=15.0,
        max_batch_bytes=MAX_BATCH_BYTES,
        max_catchup_lag_frames=MAX_CATCHUP_LAG_FRAMES,
        pacer=None,
    ):
        """Cursor-driven adaptive frame-rate SSE generator for projection streams.

        Reads from the durable projection log at the subscriber's own cursor and
        adaptive frame rate rather than buffering raw frames in an in-memory
        queue, so very fast bursts cannot trigger queue overflow or server-side
        reduction. Control events retain strict priority on a dedicated channel.
        """
        _, _, series_set, resolved_fps = self.validate_stream_options(
            stream_id, framing='adaptive', frames=True, series=series, target_fps=target_fps
        )
        subscriber, watermarks = self._subscribe_control(
            stream_id, framing='adaptive', frames=True, series=series, target_fps=target_fps
        )
        frame_wakeup = asyncio.Event()
        waiters = self._frame_waiters.setdefault(stream_id, set())
        waiters.add(frame_wakeup)
        pacer = pacer or AdaptiveStreamPacer(target_fps=resolved_fps, max_batch_bytes=max_batch_bytes)
        try:
            if cursor is not None:
                if stream_id not in watermarks:
                    raise ValueError('Cannot replay a missing stream')
                await asyncio.to_thread(self.page, stream_id, cursor, limit=1)
                client_cursor = cursor
                client_offset = cursor_offset(cursor)
                client_sequence = _cursor_sequence(cursor)
            else:
                stream_obj = self.streams.get(stream_id)
                client_cursor = watermarks.get(stream_id)
                client_offset = cursor_offset(client_cursor)
                client_sequence = stream_obj.sequence if stream_obj is not None else 0

            if subscriber.closed:
                while (pending := subscriber.pop_nowait()) is not None:
                    yield pending
                return

            yield sse('ready', {'streams': watermarks, 'run': self.public_manifest()})
            last_activity = time.monotonic()

            while True:
                # 1. Always deliver queued critical/control events first.
                drained_control = False
                while (ctrl := subscriber.pop_nowait()) is not None:
                    yield ctrl
                    last_activity = time.monotonic()
                    drained_control = True
                    if subscriber.closed:
                        return
                if subscriber.closed:
                    return

                stream_obj = self.streams.get(stream_id)
                head_cursor = stream_obj.cursor if stream_obj is not None else None
                head_offset = cursor_offset(head_cursor)
                head_sequence = stream_obj.sequence if stream_obj is not None else 0
                has_new = stream_obj is not None and stream_obj.error is None and head_offset > client_offset
                lag_frames = max(0, head_sequence - client_sequence) if has_new else 0

                if has_new and lag_frames > max_catchup_lag_frames:
                    yield sse('gap', {
                        'reason': 'catchup_bootstrap_recommended',
                        'recover': 'request_fresh_bootstrap',
                        'lag_frames': lag_frames,
                    })
                    return

                if has_new:
                    wait = pacer.wait_seconds()
                    if wait <= 0.0:
                        limit = pacer.max_frames_for_tick(lag_frames)
                        raw_frames, raw_cursors, _ = await asyncio.to_thread(
                            self.page, stream_id, client_cursor, limit=limit
                        )
                        if raw_frames:
                            cadence_info = pacer.metadata(frames_covered=len(raw_frames), emitted_frames=0)
                            batch, consumed, last_cursor, end_seq = build_frame_batch(
                                stream_id,
                                raw_frames,
                                raw_cursors,
                                selected_series=series_set,
                                max_bytes=max_batch_bytes,
                                cadence=cadence_info,
                            )
                            batch['cadence'] = pacer.metadata(
                                frames_covered=consumed,
                                emitted_frames=len(batch['frames']),
                            )
                            encoded = sse('frame_batch', batch)
                            send_started = time.monotonic()
                            yield encoded
                            send_seconds = time.monotonic() - send_started
                            now_after = time.monotonic()
                            last_activity = now_after
                            client_cursor = last_cursor
                            client_offset = cursor_offset(last_cursor)
                            client_sequence = end_seq
                            remaining_lag = max(0, (stream_obj.sequence if stream_obj is not None else end_seq) - end_seq)
                            pacer.record_tick(
                                frames_covered=consumed,
                                payload_bytes=len(encoded),
                                send_seconds=send_seconds,
                                lag_frames=remaining_lag,
                                now=now_after,
                            )
                            continue
                    else:
                        # Coalesce incoming frames for `wait` seconds while staying
                        # immediately interruptible by control events.
                        hb_remaining = max(0.0, heartbeat_seconds - (time.monotonic() - last_activity))
                        sleep_for = min(wait, hb_remaining) if hb_remaining > 0.0 else wait
                        if subscriber.has_pending() or subscriber.closed:
                            continue
                        subscriber._wakeup.clear()
                        if subscriber.has_pending() or subscriber.closed:
                            continue
                        try:
                            await asyncio.wait_for(subscriber._wakeup.wait(), timeout=sleep_for)
                        except asyncio.TimeoutError:
                            pass
                        continue

                if drained_control:
                    continue

                # 2. Idle: wait for either a control event or new frames (or heartbeat).
                hb_remaining = max(0.0, heartbeat_seconds - (time.monotonic() - last_activity))
                if hb_remaining <= 0.0:
                    yield sse('heartbeat', {'run': self.public_manifest()})
                    last_activity = time.monotonic()
                    continue

                frame_wakeup.clear()
                subscriber._wakeup.clear()
                # Double-check after clearing to prevent any missed wakeup race.
                stream_now = self.streams.get(stream_id)
                if (
                    subscriber.has_pending()
                    or subscriber.closed
                    or (stream_now is not None and stream_now.error is None and cursor_offset(stream_now.cursor) > client_offset)
                ):
                    continue

                ctrl_task = asyncio.ensure_future(subscriber._wakeup.wait())
                frame_task = asyncio.ensure_future(frame_wakeup.wait())
                try:
                    done, pending_tasks = await asyncio.wait(
                        (ctrl_task, frame_task),
                        timeout=hb_remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending_tasks:
                        task.cancel()
                    await asyncio.gather(*pending_tasks, return_exceptions=True)
                    if not done:
                        yield sse('heartbeat', {'run': self.public_manifest()})
                        last_activity = time.monotonic()
                except BaseException:
                    for task in (ctrl_task, frame_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(ctrl_task, frame_task, return_exceptions=True)
                    raise
        except (ValueError, OSError, KeyError) as exc:
            yield sse('reset_required', {'reason': str(exc)})
        finally:
            self.subscribers.discard(subscriber)
            waiters.discard(frame_wakeup)
            if not waiters:
                self._frame_waiters.pop(stream_id, None)

    async def events(self, stream_id, cursor=None, *, framing='raw', frames=True, series=None, target_fps=None):
        framing, frames, series_set, resolved_fps = self.validate_stream_options(
            stream_id, framing=framing, frames=frames, series=series, target_fps=target_fps
        )
        if not frames:
            if cursor is not None:
                cursor_offset(cursor)
            async for encoded in self._control_events(stream_id):
                yield encoded
            return
        if framing == 'adaptive':
            async for encoded in self._framed_events(
                stream_id,
                cursor=cursor,
                series=series_set,
                target_fps=resolved_fps,
            ):
                yield encoded
            return
        subscriber, watermarks = self.subscribe(stream_id)
        try:
            async for encoded in stream_events(self.page, subscriber, watermarks,
                    stream_id=stream_id, cursor=cursor if frames else None,
                    metadata=self.public_manifest, metadata_key="run"):
                yield encoded
        finally:
            self.subscribers.discard(subscriber)

    def lineage(self):
        source = self.streams.get('training')
        if source is None:
            raise LookupError('Run is waiting for its first events')
        if not source.caught_up:
            raise LookupError('Source lineage index is catching up')
        if source.error:
            raise ValueError(source.error)
        current = self.manifest.get('attempt_id')
        result, seen, through = [], set(), None
        while current is not None:
            if current in seen or len(seen) >= MAX_ATTEMPTS:
                raise ValueError('Invalid recovery lineage cycle/length')
            seen.add(current)
            attempt = self.attempts.get(current)
            if attempt is None:
                raise LookupError('Selected attempt is not yet indexed')
            result.append({'attempt_id': current, 'through_step': through})
            restored = attempt['restored_step']
            if type(restored) is not int or restored < 0:
                raise ValueError('Invalid restored step in source lineage')
            through = restored if through is None else min(through, restored)
            current = attempt['parent']
        return list(reversed(result))

    def bootstrap(self, map_revision, *, series, bucket_steps, step_from=0, step_to=None):
        if not _HEX.fullmatch(map_revision):
            raise ValueError('Invalid map revision')
        if type(bucket_steps) is not int or not 1 <= bucket_steps <= 2 ** 53 - 1:
            raise ValueError('bucket_steps must be a positive safe integer')
        if type(step_from) is not int or not 0 <= step_from <= 2 ** 53 - 1:
            raise ValueError('step_from must be a nonnegative safe integer')
        if step_to is not None and (type(step_to) is not int or not step_from <= step_to <= 2 ** 53 - 1):
            raise ValueError('step_to must be a safe integer at least step_from')
        if not isinstance(series, list) or not 1 <= len(series) <= 32 or len(set(series)) != len(series):
            raise ValueError('Select 1..32 distinct metric IDs')
        if any(not isinstance(x, str) or not 1 <= len(x) <= 256 for x in series):
            raise ValueError('Invalid metric IDs')
        query = dict(map_revision=map_revision, series=sorted(series), bucket_steps=bucket_steps,
                     step_from=step_from, step_to=step_to)
        lineage = self.lineage()
        query['lineage_revision'] = _digest(lineage)
        key = _digest(query)
        stream = self.streams.get('projection:' + map_revision)
        if stream is None:
            if map_revision == MapSpec().revision and (self.root / self.source_paths['training']).is_file():
                from .web_autostart import projection_failure
                failure = projection_failure(self.root)
                if failure is not None:
                    raise FileNotFoundError(f'Projection could not be built: {failure}')
                # The viewer's projector builds it; discovery then announces it.
                raise LookupError('Projection is being built')
            raise FileNotFoundError('Projection missing; run the explicit projection service')
        if stream.error:
            raise ValueError(stream.error)
        if key in self.jobs:
            cached = self.jobs[key]
            age = time.monotonic() - cached.completed if cached.completed is not None else 0
            lag = stream.sequence - cached.result['projection_sequence'] if cached.result is not None else 0
            # One fixed-H job while pending, then a completion lease for its
            # notification/refetch. Only a later explicit query may refresh it.
            if (cached.completed is None or not cached.delivered or age < 5
                    or (cached.result is not None and (lag == 0 or (lag <= 4096 and age <= 30)))):
                if cached.completed is not None:
                    cached.delivered = True
                self.jobs.move_to_end(key)
                return cached
            self.jobs.pop(key)
        if not stream.caught_up:
            raise LookupError('Projection index is catching up')
        if len(self.jobs) >= MAX_BOOTSTRAPS:
            completed = next((k for k, job in self.jobs.items() if job.task.done()), None)
            if completed is None:
                raise ValueError('Historical bootstrap queue is full')
            self.jobs.pop(completed)
        job = BootstrapJob(key, query)
        self.jobs[key] = job
        job.task = asyncio.create_task(self._reduce_history(job, stream.cursor, stream.sequence, lineage))
        return job

    async def _reduce_history(self, job, cursor, sequence, lineage):
        try:
            async with self._history_slots:
                result = await self._history(job.query, cursor, sequence, lineage)
            job.result = result
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            job.error = str(exc)
        job.completed = time.monotonic()
        self.notify('bootstrap_ready', {'query': job.query, 'job_id': job.key,
                                       'status': 'error' if job.error else 'ready'})

    async def _history(self, query, cursor, sequence, lineage):
        from foldlitedb.database import View, RustReducer
        from foldlitedb.projection import materialize_jsonl_view
        from .metrics_reducer import Reducer
        reducer = await asyncio.to_thread(Reducer)
        allowed = {x['attempt_id']: x['through_step'] for x in lineage}
        selected = set(query['series'])
        bucket_steps = query['bucket_steps']
        step_from = query['step_from']
        step_to = query['step_to']

        def metric_points(document):
            emissions = document.payload['document']['emissions']
            if not emissions:
                return
            for emission in emissions:
                metric, attempt, step = emission['key']
                if metric not in selected:
                    continue
                upper = allowed.get(attempt, _MISSING)
                if upper is _MISSING:
                    continue
                if ((upper is not None and step > upper) or step < step_from
                        or (step_to is not None and step > step_to)):
                    continue
                yield ([metric, emission['definition_hash'], attempt,
                        (step // bucket_steps) * bucket_steps],
                       {'value': emission['value'], 'position': [step, emission['id']]})

        # This directory is disposable derived state. Keep all source-format and
        # lineage semantics in HyperGAN; Foldlite owns document replay and state.
        directory = self.view_cache_dir(query['map_revision'])
        for _ in range(2):  # before creating anything through a link, and after
            if directory.is_symlink() or directory.parent.is_symlink():
                raise ValueError('View cache directory must not be a symlink')
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Foldlite 0.6 requires a dedicated projection log. Rebuild beside
        # unmarked logs from older viewers and let normal cache pruning age them out.
        path = directory / f'v2-{_digest(query)}.fold'
        if any(Path(str(path) + suffix).is_symlink() for suffix in ('', '.cache', '.lock')):
            raise ValueError('View cache file must not be a symlink')
        from .event_views import _load
        import base64
        marker = _load(base64.urlsafe_b64decode(cursor))
        view = View('metrics', version='1', map=metric_points,
                    reducer=RustReducer('envelope/v1', runtime=reducer, positioned=True),
                    references={'query': query, 'lineage': lineage,
                                'map_generation': marker['generation']})
        def read_page(saved, *, limit=8192):
            return self.page('projection:' + query['map_revision'], saved, limit=limit)
        try:
            rows = await materialize_jsonl_view(path, generation=marker['generation'], view=view,
                read_page=read_page, target_cursor=cursor, target_position=sequence,
                document_position=lambda document: document['projection_sequence'],
                cursor_position=_fast_cursor_offset, max_groups=MAX_GROUPS, timeout=self.history_timeout)
        except Exception as exc:
            from foldlitedb.types import DatabaseError
            if isinstance(exc, (DatabaseError, RuntimeError)) or 'Native log' in str(exc):
                raise RuntimeError(f"Cannot read or update derived view cache; verify cache access or remove {path} while observers are stopped, then retry") from exc
            raise
        await asyncio.to_thread(_prune_view_caches, directory, path)
        view = ViewSpec(query['map_revision'], bucket_steps=query['bucket_steps'])
        result = dict(schema_version=1, run_id=self.run_id, map_revision=query['map_revision'],
                      view_revision=view.revision, module_sha256=reducer.module_sha256,
                      bucket_steps=query['bucket_steps'], lineage_revision=query['lineage_revision'],
                      lineage=lineage, groups=sorted([{'key': row.key, 'state': row.state} for row in rows],
                                                    key=lambda group: group['key']),
                      cursor=cursor, projection_sequence=sequence, coverage={'complete': True},
                      step_from=query['step_from'], step_to=query['step_to'])
        if len(_json(result).encode()) > MAX_BOOTSTRAP_BYTES:
            raise ValueError('Bootstrap response exceeds 1 MiB; narrow the view')
        return result


def _newest_first(paths):
    stamped = []
    for path in paths:
        try:
            stamped.append((path.stat().st_mtime_ns, path))
        except OSError:
            pass
    return [path for _, path in sorted(stamped, reverse=True)]


def _prune_view_cache_runs_locked(owner):
    """Bound the number of cached run directories in the viewer cache root."""
    import shutil
    try:
        os.utime(owner)
    except OSError:
        return
    try:
        # Dot directories hold other viewer state (projection failure records).
        runs = [path for path in owner.parent.iterdir()
                if path.is_dir() and not path.is_symlink() and not path.name.startswith('.')]
    except OSError:
        return
    for stale in _newest_first(runs)[MAX_VIEW_CACHE_RUNS:]:
        if stale != owner:
            shutil.rmtree(stale, ignore_errors=True)


def _prune_view_caches(directory, keep):
    """Bound the derived cache: `keep` (in `directory`) was just used.

    Within the run, the most recently used MAX_VIEW_CACHES caches remain; in the
    cache root, the MAX_VIEW_CACHE_RUNS most recently used runs remain.
    """
    owner = directory.parent
    with _VIEW_CACHE_PRUNE_LOCK:
        try:
            os.utime(keep)
        except OSError:
            return
        for stale in _newest_first(directory.glob('*.fold'))[MAX_VIEW_CACHES:]:
            if stale == keep:
                continue
            for suffix in ('', '.cache', '.lock'):
                try:
                    Path(str(stale) + suffix).unlink(missing_ok=True)
                except OSError:
                    pass
        _prune_view_cache_runs_locked(owner)


RunObservationService = ObservationService
