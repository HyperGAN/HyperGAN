"""Atomic summary.json persistence, checkpoint/evaluation collection, and run indexing."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

from .run_state import sync_directory


def _replace_file(source, destination):
    # Windows can deny replacement while another handle briefly inspects the
    # destination. Keep the staged bytes and atomic replacement; retry only
    # access/sharing/lock violations, with at most .75 seconds of backoff.
    for attempt in range(11):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if (os.name != 'nt' or getattr(error, 'winerror', None) not in (5, 32, 33)
                    or attempt == 10):
                raise
            time.sleep(min(.01 * 2 ** attempt, .1))


def atomic_write_json(path: Path | str, data: dict) -> None:
    """Atomically write data as JSON to path with fsync and directory sync."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_file = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _replace_file(temp_file, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(temp_file):
            try:
                os.unlink(temp_file)
            except OSError:
                pass


def read_summary_json(run_dir: Path | str) -> dict | None:
    """Read summary.json from a run directory if present and valid."""
    path = Path(run_dir) / "summary.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError, UnicodeError):
        pass
    return None


def _catalog_definitions(run_dir, revision, cache):
    """Metric definitions of one catalog revision; empty when unreadable."""
    if revision not in cache:
        try:
            from .metrics import read_catalog
            cache[revision] = read_catalog(run_dir, revision)['metrics']
        except Exception:
            cache[revision] = {}
    return cache[revision]


def collect_evaluations(run_dir: Path) -> list[dict]:
    """Scan metrics/evaluations/*/receipt.json and collect completed evaluation records.

    Each record carries the declared ``direction`` and ``unit`` from the
    catalog revision its receipt names, or None when that catalog is missing.
    """
    eval_root = Path(run_dir) / "metrics" / "evaluations"
    results = []
    if not eval_root.is_dir():
        return results
    from .evaluation_results import receipt_values
    catalogs = {}

    for receipt_path in eval_root.glob("*/receipt.json"):
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("status") != "complete" or "result" not in receipt:
                continue
            step = receipt.get("source_step")
            if step is None:
                step = receipt.get("result", {}).get("step")
            if step is None:
                step = receipt.get("step")
            if step is None:
                continue

            ts = receipt.get("timestamp")
            if ts is None:
                try:
                    ts = datetime.fromtimestamp(receipt_path.stat().st_mtime, timezone.utc).isoformat()
                except OSError:
                    ts = None
            definitions = {}
            if isinstance(receipt.get("catalog"), str):
                definitions = _catalog_definitions(run_dir, receipt["catalog"], catalogs)
            for metric_id, val in receipt_values(receipt).items():
                if type(val) not in (int, float) or not math.isfinite(val):
                    continue
                definition = definitions.get(metric_id) or {}
                results.append({
                    "step": int(step),
                    "metric": str(metric_id),
                    "value": float(val),
                    "dir": receipt_path.parent.name,
                    "timestamp": ts,
                    "attempt_id": receipt.get("attempt_id"),
                    "direction": definition.get("direction"),
                    "unit": definition.get("unit"),
                })
        except Exception:
            continue

    results.sort(key=lambda r: (r["step"], r["metric"], r["dir"]))
    return results


_FID_ID = re.compile(r'(?:^|[^a-z0-9])fid(?:$|[^a-z]|50k)', re.IGNORECASE)


def is_fid_metric(record: dict) -> bool:
    """Whether an evaluation record measures FID.

    The catalog's declared unit decides. Only legacy receipts without a
    readable catalog fall back to an ``fid`` token in the metric ID.
    """
    if record.get("unit") is not None:
        return str(record["unit"]).strip().upper() == "FID"
    return bool(_FID_ID.search(str(record.get("metric", ""))))


def primary_metric(evaluations: list[dict], policy: dict | None = None) -> tuple[str, str] | tuple[None, None]:
    """The single metric that defines "best" for a run, and its direction.

    ``keep_best.metric`` when it has results, otherwise the only evaluated
    metric whose catalog declares a direction. Unrelated metrics are never
    pooled. The catalog's ``direction`` wins; ``keep_best.mode`` applies only
    when the configured metric declares none.
    """
    from .model_file import normalize_checkpoint_policy
    try:
        keep_best = normalize_checkpoint_policy(policy if isinstance(policy, dict) else None)['keep_best']
    except ValueError:
        keep_best = None
    present = {r["metric"] for r in evaluations}
    if keep_best and keep_best["metric"] in present:
        metric = keep_best["metric"]
    else:
        directional = {r["metric"] for r in evaluations if r.get("direction") in ("minimize", "maximize")}
        if len(directional) != 1:
            return None, None
        metric = directional.pop()
    declared = [r.get("direction") for r in evaluations if r["metric"] == metric and r.get("direction")]
    direction = declared[-1] if declared else None
    if direction not in ("minimize", "maximize"):
        if not keep_best or metric != keep_best["metric"]:
            return None, None
        direction = "minimize" if keep_best["mode"] == "min" else "maximize"
    return metric, direction


def rank_evaluations(evaluations: list[dict], policy: dict | None = None) -> tuple[str | None, str | None, list[dict]]:
    """Records of the primary metric ordered best first; ties prefer the later step.

    This one ranking backs summary ``best``, ``resolve_checkpoint('best')``
    and ``keep_best`` retention.
    """
    metric, direction = primary_metric(evaluations, policy)
    if metric is None:
        return None, None, []
    sign = 1 if direction == "minimize" else -1
    records = [r for r in evaluations if r["metric"] == metric]
    return metric, direction, sorted(records, key=lambda r: (sign * r["value"], -r["step"]))


_STEP_DIR_RE = re.compile(r"(?:^|[_-])step[_-](\d+)(?:$|[_-])", re.IGNORECASE)


def collect_checkpoints(run_dir: Path, evaluations_by_step: dict | None = None) -> list[dict]:
    """Scan checkpoints/ and distributed-checkpoints/ and collect active checkpoint records."""
    root_dir = Path(run_dir)
    eval_by_step = evaluations_by_step or {}
    deduped: dict[tuple[int, str], dict] = {}

    for subdir in ("checkpoints", "distributed-checkpoints"):
        ckpt_root = root_dir / subdir
        if not ckpt_root.is_dir():
            continue
        try:
            entries = list(ckpt_root.iterdir())
        except OSError:
            continue
        for entry in entries:
            dir_name = entry.name
            if dir_name.startswith(".") or not entry.is_dir():
                continue
            manifest_path = entry / "manifest.json"
            step = None
            ts = None
            if manifest_path.is_file():
                try:
                    data = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                raw_step = data.get("step")
                if isinstance(raw_step, int) and not isinstance(raw_step, bool):
                    step = raw_step
                raw_ts = data.get("created_at") or data.get("timestamp")
                if isinstance(raw_ts, str) and raw_ts:
                    ts = raw_ts
            if step is None:
                match = _STEP_DIR_RE.search(dir_name)
                if match is not None:
                    step = int(match.group(1))
            if step is None:
                continue

            if ts is None:
                stat_target = manifest_path if manifest_path.is_file() else entry
                try:
                    ts = datetime.fromtimestamp(stat_target.stat().st_mtime, timezone.utc).isoformat()
                except OSError:
                    ts = None

            metrics_at_step = dict(eval_by_step.get(step, {}))
            deduped[(step, dir_name)] = {
                "step": step,
                "name": dir_name,
                "path": f"{subdir}/{dir_name}",
                "timestamp": ts,
                "metrics": metrics_at_step,
            }

    results = list(deduped.values())
    results.sort(key=lambda c: (c["step"], c.get("timestamp") or "", c["name"]))
    return results


def compute_best_evaluation(evaluations: list[dict], checkpoints_by_step: dict | None = None, policy: dict | None = None) -> dict | None:
    """The best record of the run's primary metric (see ``primary_metric``)."""
    metric, direction, ranked = rank_evaluations(evaluations, policy)
    if not ranked:
        return None
    best_record = ranked[0]
    step = best_record["step"]
    ckpt_name = None
    if checkpoints_by_step and step in checkpoints_by_step:
        ckpt_name = checkpoints_by_step[step]["name"]

    return {
        "metric": metric,
        "value": best_record["value"],
        "step": step,
        "checkpoint": ckpt_name,
        "direction": direction,
        "unit": best_record.get("unit"),
    }


HEALTH_WINDOW_SIZE = 5
HEALTH_TRACKED_KEYS = (
    "critic/accuracy",
    "critic/margin",
    "loss/d_adversarial",
    "grad_norm/critic",
    "grad_norm/generator",
    "diversity/ratio",
)
_HEALTH_ALIASES = {
    "critic/accuracy": ("critic/accuracy", "critic_accuracy"),
    "critic/margin": ("critic/margin", "critic_margin"),
    "loss/d_adversarial": ("loss/d_adversarial", "d_adversarial"),
    "grad_norm/critic": ("grad_norm/critic", "grad_norm_critic"),
    "grad_norm/generator": ("grad_norm/generator", "grad_norm_generator"),
    "diversity/ratio": ("diversity/ratio", "diversity_ratio"),
}
_LEGACY_OVERPOWERING_ALERT = "Discriminator overpowering generator (critic/accuracy > 0.98)"
_LEGACY_INTERVAL_DEVICE_RE = re.compile(
    r"^Interval evaluation of .+ uses evaluation device .+(?:may be the training device|shares that GPU)",
    re.IGNORECASE,
)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _metric_value(mapping: dict | None, canonical: str) -> float | None:
    if not isinstance(mapping, dict):
        return None
    for key in _HEALTH_ALIASES.get(canonical, (canonical,)):
        val = mapping.get(key)
        if _is_finite_number(val):
            return float(val)
    return None


def _update_health_window(
    existing_window: dict | None,
    fresh_metrics: dict | None,
    *,
    step: int | None = None,
) -> dict[str, list[float]]:
    window: dict[str, list[float]] = {}
    if isinstance(existing_window, dict):
        for canonical in HEALTH_TRACKED_KEYS:
            raw = existing_window.get(canonical)
            if isinstance(raw, list):
                cleaned = [round(float(x), 6) for x in raw if _is_finite_number(x)][-HEALTH_WINDOW_SIZE:]
                if cleaned:
                    window[canonical] = cleaned
    if isinstance(fresh_metrics, dict) and fresh_metrics:
        for canonical in HEALTH_TRACKED_KEYS:
            if canonical == "critic/accuracy" and step is not None and step < 20:
                continue
            val = _metric_value(fresh_metrics, canonical)
            if val is not None:
                series = window.get(canonical, [])
                series.append(round(val, 6))
                window[canonical] = series[-HEALTH_WINDOW_SIZE:]
    return window


def _smoothed_health_metrics(
    health_window: dict | None,
    telemetry_trends: dict | None,
    latest_metrics: dict | None,
) -> dict[str, float]:
    smoothed: dict[str, float] = {}
    for canonical in HEALTH_TRACKED_KEYS:
        vals = health_window.get(canonical) if isinstance(health_window, dict) else None
        if isinstance(vals, list) and vals:
            finite_vals = [float(x) for x in vals if _is_finite_number(x)]
            if finite_vals:
                smoothed[canonical] = sum(finite_vals) / len(finite_vals)
                continue
        trend_val = _metric_value(telemetry_trends, canonical)
        if trend_val is not None:
            smoothed[canonical] = trend_val
            continue
        latest_val = _metric_value(latest_metrics, canonical)
        if latest_val is not None:
            smoothed[canonical] = latest_val
    return smoothed


def is_discriminator_overpowering(metrics_view: dict | None) -> tuple[bool, str | None]:
    """Return (overpowering, diagnostic_detail) only when high ranking accuracy is corroborated.

    ``critic/accuracy`` is pairwise ranking accuracy ``mean(real_score > fake_score)``.
    On smooth/regularized ParticleGAN and HNDL critics, low intra-batch variance causes
    ``critic/accuracy`` to sit near 0.98–1.0 even while margins are small (0.1–0.6),
    adversarial loss is unsaturated, generator gradients are healthy, and FID improves.
    True discriminator overpowering requires corroboration from logit/loss saturation
    or generator signal/diversity collapse.
    """
    c_acc = _metric_value(metrics_view, "critic/accuracy")
    if c_acc is None or c_acc <= 0.98:
        return False, None

    margin = _metric_value(metrics_view, "critic/margin")
    d_adv = _metric_value(metrics_view, "loss/d_adversarial")
    gn_gen = _metric_value(metrics_view, "grad_norm/generator")
    div_ratio = _metric_value(metrics_view, "diversity/ratio")

    reasons: list[str] = []
    if margin is not None and margin > 4.0:
        reasons.append(f"margin={margin:.2f}")
    if d_adv is not None and d_adv < 0.15 and (margin is None or margin > 2.0):
        reasons.append(f"loss/d_adversarial={d_adv:.3f}")
    if gn_gen is not None and gn_gen < 1e-4:
        reasons.append(f"grad_norm/generator={gn_gen:.2e}")
    if div_ratio is not None and div_ratio < 0.25:
        reasons.append(f"diversity/ratio={div_ratio:.2f}")

    if not reasons:
        return False, None
    return True, f"critic/accuracy={c_acc:.2f}, " + ", ".join(reasons)


def compute_health_alerts(metrics_view: dict | None, *, step: int | None = None) -> list[str]:
    """Compute advisory training health alerts from smoothed metrics."""
    alerts: list[str] = []
    gn_critic = _metric_value(metrics_view, "grad_norm/critic")
    if gn_critic is not None and gn_critic < 1e-5:
        alerts.append("Discriminator vanishing gradient (grad_norm/critic < 1e-5)")

    gn_gen = _metric_value(metrics_view, "grad_norm/generator")
    if gn_gen is not None and gn_gen < 1e-5:
        alerts.append("Generator vanishing gradient (grad_norm/generator < 1e-5)")

    div_ratio = _metric_value(metrics_view, "diversity/ratio")
    if div_ratio is not None and div_ratio < 0.2:
        alerts.append("Mode collapse risk (diversity/ratio < 0.2)")

    if step is not None and step >= 20:
        overpowering, detail = is_discriminator_overpowering(metrics_view)
        if overpowering and detail:
            alerts.append(f"Discriminator overpowering generator ({detail})")
        else:
            c_acc = _metric_value(metrics_view, "critic/accuracy")
            if c_acc is not None and c_acc < 0.05:
                margin = _metric_value(metrics_view, "critic/margin")
                if margin is None or margin <= 0.01 or (gn_critic is not None and gn_critic < 1e-4):
                    alerts.append("Critic collapsed (critic/accuracy < 0.05)")
    return alerts


def filter_health_alerts(raw_alerts: list | None, *, summary: dict | None = None) -> list[str]:
    """Clean persisted health alerts for legacy runs on disk.

    Filters out:
    - Legacy uncorroborated ``Discriminator overpowering generator (critic/accuracy > 0.98)``
      alerts when the run's own summary metrics show healthy margins/gradients/diversity.
    - Legacy static interval-evaluation GPU-sharing advisory messages.
    """
    if not isinstance(raw_alerts, list):
        return []
    metrics_view = None
    has_corroborators = False
    if isinstance(summary, dict):
        metrics_view = _smoothed_health_metrics(
            summary.get("health_window"),
            summary.get("telemetry_trends"),
            summary.get("latest"),
        )
        has_corroborators = any(
            key in metrics_view
            for key in ("critic/margin", "loss/d_adversarial", "grad_norm/generator", "diversity/ratio")
        )
    filtered: list[str] = []
    seen: set[str] = set()
    for item in raw_alerts:
        if not isinstance(item, str):
            continue
        clean = item.strip()
        if not clean or clean in seen:
            continue
        if _LEGACY_INTERVAL_DEVICE_RE.match(clean):
            continue
        if clean == _LEGACY_OVERPOWERING_ALERT and has_corroborators:
            overpowering, detail = is_discriminator_overpowering(metrics_view)
            if not overpowering:
                continue
            if detail:
                clean = f"Discriminator overpowering generator ({detail})"
        seen.add(clean)
        filtered.append(clean)
    return filtered


def write_summary_json(run_dir: Path | str, manifest: dict | None = None, metrics: dict | None = None, status: str | None = None) -> Path:
    """Atomically write canonical summary.json for run_dir."""
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    existing_summary = read_summary_json(run_dir) or {}

    disk_manifest = {}
    if manifest_path.is_file() and (
        manifest is None
        or not isinstance(manifest, dict)
        or any(k not in manifest for k in ("config", "status", "steps"))
    ):
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                disk_manifest = loaded
        except Exception:
            disk_manifest = {}

    if manifest is None or not isinstance(manifest, dict):
        manifest = disk_manifest
    elif disk_manifest:
        manifest = {**disk_manifest, **manifest}

    config = manifest.get("config", {}) if isinstance(manifest.get("config"), dict) else {}
    run_id = manifest.get("run_id") or existing_summary.get("run_id") or run_dir.name
    from .registry import read_run_tag

    # `hypergan tag` writes tag.json because the trainer republishes its own manifest.
    name = read_run_tag(run_dir) or manifest.get("name") or config.get("name") or existing_summary.get("name") or run_id

    resolved_status = status or manifest.get("status") or existing_summary.get("status") or "unknown"
    canonical_status = resolved_status

    step = manifest.get("steps")
    if step is None:
        step = existing_summary.get("step", 0)
    total_steps = config.get("training", {}).get("steps") or manifest.get("total_steps") or existing_summary.get("total_steps")

    sps = manifest.get("steps_per_second")
    if sps is not None:
        try:
            sps = float(sps)
        except (ValueError, TypeError):
            sps = None

    federated = manifest.get("federated") if isinstance(manifest.get("federated"), dict) else None
    if federated is None and isinstance(existing_summary.get("federated"), dict):
        federated = existing_summary["federated"]

    eta = None
    if isinstance(federated, dict) and federated.get("stop_on") == "effective_steps":
        if total_steps is not None:
            raw_eff_steps = federated.get("effective_steps")
            eff_step = (
                raw_eff_steps
                if isinstance(raw_eff_steps, int) and not isinstance(raw_eff_steps, bool) and raw_eff_steps >= 0
                else step
            )
            raw_eff_sps = federated.get("effective_steps_per_second")
            eff_sps = float(raw_eff_sps) if _is_finite_number(raw_eff_sps) and float(raw_eff_sps) > 0 else sps
            if eff_sps and eff_sps > 0 and total_steps > eff_step:
                eta = round((total_steps - eff_step) / eff_sps, 2)
    elif sps and sps > 0 and total_steps is not None and total_steps > step:
        eta = round((total_steps - step) / sps, 2)

    # Collect evaluations
    eval_list = collect_evaluations(run_dir)
    eval_by_step = {}
    for ev in eval_list:
        eval_by_step.setdefault(ev["step"], {})[ev["metric"]] = ev["value"]

    # Collect checkpoints
    ckpt_list = collect_checkpoints(run_dir, eval_by_step)
    ckpt_by_step = {c["step"]: c for c in ckpt_list}

    # Best evaluation
    ckpt_policy = config.get("checkpoints", {})
    best = compute_best_evaluation(eval_list, ckpt_by_step, policy=ckpt_policy)
    if best is None and isinstance(manifest.get("best_checkpoint"), dict):
        bc = manifest["best_checkpoint"]
        if "metric" in bc and "value" in bc:
            best = {
                "metric": bc["metric"],
                "value": bc["value"],
                "step": bc.get("step"),
                "checkpoint": bc.get("checkpoint"),
            }

    # Latest metrics
    latest_metrics = dict(existing_summary.get("latest", {}))
    if metrics:
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                latest_metrics[k] = float(v)

    # Evaluations finish after their source step, so the newest source step of
    # each metric is its latest value regardless of the current training step.
    latest_eval = {}
    for ev in eval_list:
        latest_eval[ev["metric"]] = ev
        latest_metrics[ev["metric"]] = ev["value"]

    # FID fields describe the same primary metric as "best", never a pool.
    best_is_fid = best is not None and best["metric"] in latest_eval and is_fid_metric(latest_eval[best["metric"]])
    latest_fid = latest_eval[best["metric"]]["value"] if best_is_fid else None
    best_fid = best["value"] if best_is_fid else None
    best_step = best["step"] if best else None

    from .registry import extract_or_derive_slug

    slug = (
        manifest.get("slug")
        or existing_summary.get("slug")
        or extract_or_derive_slug(run_id, name=str(name), run_dir_name=run_dir.name)
    )
    pid = manifest.get("pid") or (os.getpid() if canonical_status in ("running", "initializing") else existing_summary.get("pid"))

    # Update telemetry trends (rolling EMA alpha=0.2) only on fresh metric updates
    # so checkpoint/eval summary writes do not double-count stale step metrics.
    telemetry_trends = dict(existing_summary.get("telemetry_trends", {}))
    if metrics:
        for k, v in metrics.items():
            if _is_finite_number(v):
                old_trend = telemetry_trends.get(k)
                if _is_finite_number(old_trend):
                    telemetry_trends[k] = round(0.2 * float(v) + 0.8 * float(old_trend), 6)
                else:
                    telemetry_trends[k] = round(float(v), 6)
    for k, v in latest_metrics.items():
        if k not in telemetry_trends and _is_finite_number(v):
            telemetry_trends[k] = round(float(v), 6)

    # Update bounded rolling health window on fresh metric updates and compute
    # corroborated advisory health alerts from smoothed signals.
    health_window = _update_health_window(existing_summary.get("health_window"), metrics, step=step)
    smoothed = _smoothed_health_metrics(health_window, telemetry_trends, latest_metrics)
    health_alerts = compute_health_alerts(smoothed, step=step)

    summary_doc = {
        "run_id": run_id,
        "short_id": str(run_id)[:8],
        "slug": slug,
        "name": name,
        "status": canonical_status,
        "pid": pid,
        "step": step,
        "total_steps": total_steps,
        "steps_per_sec": sps,
        "steps_per_second": sps,
        "speed_its": sps,
        "eta_seconds": eta,
        "latest": latest_metrics,
        "best": best,
        "best_fid": best_fid,
        "best_step": best_step,
        "latest_fid": latest_fid,
        "checkpoints": ckpt_list,
        "evaluations": eval_list,
        "health_alerts": health_alerts,
        "health_window": health_window,
        "telemetry_trends": telemetry_trends,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "error": manifest.get("error"),
    }
    if isinstance(federated, dict):
        summary_doc["federated"] = federated

    target = run_dir / "summary.json"
    atomic_write_json(target, summary_doc)
    if metrics is None:
        try:
            from .registry import register_run
            register_run(
                run_dir,
                run_id=str(run_id),
                name=str(name),
                slug=str(slug),
                status=str(canonical_status),
                pid=pid if isinstance(pid, int) else None,
            )
        except Exception:
            pass
    return target
