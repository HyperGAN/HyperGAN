"""4-stage Byzantine & flaky-GPU submission guard for heterogeneous federated swarms.

Defends the federated Master against consumer / spot GPUs sending finite garbage,
gradient-penalty spikes, step-normalized delta-norm outliers, or repeated corrupted
payloads:

1. **Pre-unpack ``round_metrics`` gate** (``check_round_metrics``): rejects rounds
   reporting ``nan_steps > 0``, non-finite loss/GP scalars, or GP spikes. When a
   round-mean GP key (``gp_mean``, ``gradient_penalty_mean``, ``grad_penalty_mean``)
   is present and finite, gates that round mean against
   ``threshold = max_gp_spike_ratio * max(master_ema_gp, min_gp_baseline)``
   (default ``min_gp_baseline = 1.0``, ``max_gp_spike_ratio = 20.0`` =>
   ``threshold >= 20.0``) and checks any single-step max GP key (``gp_max``,
   ``gradient_penalty_max``, ``grad_penalty_max``) against a catastrophic ceiling
   ``10.0 * threshold`` (default ``>= 200.0``), tolerating heavy-tailed single-batch
   R1 noise while catching genuine explosions. Legacy callers sending only
   ``gp_max`` / ``gradient_penalty`` / ``gp`` keep the direct ``gp_val > threshold``
   gate.
2. **Per-component step-normalized rolling MAD outlier guard** (``check_delta_norms``):
   tracks rolling windows (``maxlen=32``) of ``log(r + 1e-12)`` for step-normalized
   norms ``r_c = ||Delta_c||_2 / sqrt(max(1, L))`` across ``generator``, ``critic``,
   ``prior``, ``other``, and global ``all``. Supports bootstrapping during warmup via
   ``observe_master_baseline`` before ``min_samples=8`` worker syncs are observed.
   Exceeding ``outlier_mad_sigma`` triggers hard rejection; exceeding
   ``outlier_soft_sigma`` triggers soft-clipping to the soft threshold.
3. **Per-worker strike counter, probation & auto-quarantine** (``record_rejection``,
   ``record_acceptance``, ``trust_weight``, ``is_quarantined``): halves a worker's
   ``trust_weight`` to ``0.5`` for 2 rounds after a rejection and auto-quarantines
   workers hitting ``worker_strike_limit`` consecutive rejections or >50% rejection
   rate over ``max(6, 2 * worker_strike_limit)`` submissions.
4. **Observability & checkpoint portability**: ``snapshot()`` plus pure-primitive
   ``state_dict()`` / ``load_state_dict()`` (JSON- and ``weights_only=True``-safe).

This module is strictly torch-free.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import functools
import math
import threading
from typing import Any

COMPONENT_GROUPS: tuple[str, ...] = ("generator", "critic", "prior", "other")
_GP_SPIKE_MIN_BASELINE: float = 1.0
_GP_CATASTROPHIC_MAX_MULTIPLIER: float = 10.0
_GP_MEAN_METRIC_KEYS: tuple[str, ...] = (
    "gp_mean",
    "gradient_penalty_mean",
    "grad_penalty_mean",
)
_GP_MAX_METRIC_KEYS: tuple[str, ...] = (
    "gp_max",
    "gradient_penalty_max",
    "grad_penalty_max",
)
_GP_METRIC_KEYS: tuple[str, ...] = (
    *_GP_MAX_METRIC_KEYS,
    "gradient_penalty",
    "gp",
)


def step_normalized_delta_norm(
    delta_norm: float | int | None,
    local_steps: int | float | None,
) -> float | None:
    """Return ``delta_norm / sqrt(max(1, local_steps))`` in guard MAD units."""
    if delta_norm is None or isinstance(delta_norm, bool) or not isinstance(delta_norm, (int, float)):
        return None
    norm = float(delta_norm)
    if not math.isfinite(norm) or norm < 0.0:
        return None
    steps = 1
    if (
        local_steps is not None
        and not isinstance(local_steps, bool)
        and isinstance(local_steps, (int, float))
        and math.isfinite(float(local_steps))
        and float(local_steps) >= 1.0
    ):
        steps = max(1, int(local_steps))
    return norm / math.sqrt(float(steps))


def _extract_finite_metric(
    round_metrics: Mapping[str, Any],
    keys: Sequence[str],
) -> tuple[str, float] | None:
    for key in keys:
        if key in round_metrics and round_metrics[key] is not None:
            raw = round_metrics[key]
            if not isinstance(raw, bool) and isinstance(raw, (int, float)):
                val = float(raw)
                if math.isfinite(val):
                    return key, val
    return None


def _extract_opt(config: Any, kwargs: Mapping[str, Any], name: str, default: Any) -> Any:
    if name in kwargs:
        return kwargs[name]
    if config is not None:
        if isinstance(config, Mapping) and name in config:
            return config[name]
        if hasattr(config, name):
            return getattr(config, name)
    return default


def _median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot compute median of empty sequence")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _find_non_finite_scalar(obj: Any, path: str = "") -> tuple[str, Any] | None:
    if obj is None or isinstance(obj, (bool, str, bytes)):
        return None
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            return path or "metric", obj
        return None
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            child = f"{path}.{k}" if path else str(k)
            found = _find_non_finite_scalar(v, child)
            if found is not None:
                return found
        return None
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            child = f"{path}[{idx}]"
            found = _find_non_finite_scalar(v, child)
            if found is not None:
                return found
        return None
    return None


@dataclass
class GuardDecision:
    """Decision returned by ``SwarmSubmissionGuard`` gates."""

    action: str  # "accept", "clip", "reject"
    reason: str = "ok"
    clip_scale: float = 1.0
    z_score: float = 0.0
    component: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.action in ("accept", "clip")

    @property
    def rejected(self) -> bool:
        return self.action == "reject"


@dataclass
class StrikeResult:
    """Outcome of recording a rejection strike against a worker."""

    worker_id: int
    consecutive_rejections: int
    total_rejections: int
    total_accepted: int
    probation_remaining: int
    quarantined: bool
    newly_quarantined: bool = False
    quarantine_reason: str | None = None
    trust_weight: float = 1.0


@dataclass
class _WorkerGuardState:
    consecutive_rejections: int = 0
    total_rejections: int = 0
    total_accepted: int = 0
    probation_remaining: int = 0
    quarantined: bool = False
    quarantine_reason: str | None = None
    last_rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "consecutive_rejections": int(self.consecutive_rejections),
            "total_rejections": int(self.total_rejections),
            "total_accepted": int(self.total_accepted),
            "probation_remaining": int(self.probation_remaining),
            "quarantined": bool(self.quarantined),
            "quarantine_reason": self.quarantine_reason,
            "last_rejection_reason": self.last_rejection_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "_WorkerGuardState":
        return cls(
            consecutive_rejections=int(data.get("consecutive_rejections", 0)),
            total_rejections=int(data.get("total_rejections", 0)),
            total_accepted=int(data.get("total_accepted", 0)),
            probation_remaining=int(data.get("probation_remaining", 0)),
            quarantined=bool(data.get("quarantined", False)),
            quarantine_reason=(
                None if data.get("quarantine_reason") is None else str(data["quarantine_reason"])
            ),
            last_rejection_reason=(
                None if data.get("last_rejection_reason") is None else str(data["last_rejection_reason"])
            ),
        )


def _locked(fn: Any) -> Any:
    """Acquire ``self._lock`` (RLock) around ``SwarmSubmissionGuard`` public methods."""

    @functools.wraps(fn)
    def _wrapper(self: "SwarmSubmissionGuard", *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return fn(self, *args, **kwargs)

    return _wrapper


class SwarmSubmissionGuard:
    """Byzantine / flaky-GPU outlier guard, GP spike gate, and worker strike tracker."""

    def __init__(self, *, config: Any = None, **kwargs: Any) -> None:
        self.outlier_mad_sigma: float = float(_extract_opt(config, kwargs, "outlier_mad_sigma", 5.0))
        self.outlier_soft_sigma: float = float(_extract_opt(config, kwargs, "outlier_soft_sigma", 3.5))
        self.max_gp_spike_ratio: float = float(_extract_opt(config, kwargs, "max_gp_spike_ratio", 20.0))
        self.min_gp_baseline: float = float(
            _extract_opt(config, kwargs, "min_gp_baseline", _GP_SPIKE_MIN_BASELINE)
        )
        self.worker_strike_limit: int = int(_extract_opt(config, kwargs, "worker_strike_limit", 3))
        self.window_size: int = int(_extract_opt(config, kwargs, "window_size", 32))
        self.min_samples: int = int(_extract_opt(config, kwargs, "min_samples", 8))
        self.min_sigma: float = float(_extract_opt(config, kwargs, "min_sigma", 0.25))
        self.probation_rounds: int = int(_extract_opt(config, kwargs, "probation_rounds", 2))
        self.probation_trust_weight: float = float(_extract_opt(config, kwargs, "probation_trust_weight", 0.5))
        self.eps: float = float(_extract_opt(config, kwargs, "eps", 1e-12))

        if not math.isfinite(self.outlier_mad_sigma) or self.outlier_mad_sigma < 0.0:
            raise ValueError("outlier_mad_sigma must be a finite float >= 0.0")
        if not math.isfinite(self.outlier_soft_sigma) or self.outlier_soft_sigma < 0.0:
            raise ValueError("outlier_soft_sigma must be a finite float >= 0.0")
        if not math.isfinite(self.max_gp_spike_ratio) or self.max_gp_spike_ratio < 0.0:
            raise ValueError("max_gp_spike_ratio must be a finite float >= 0.0")
        if not math.isfinite(self.min_gp_baseline) or self.min_gp_baseline <= 0.0:
            raise ValueError("min_gp_baseline must be a finite float > 0.0")
        if self.worker_strike_limit < 0:
            raise ValueError("worker_strike_limit must be >= 0")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        if not math.isfinite(self.min_sigma) or self.min_sigma <= 0.0:
            raise ValueError("min_sigma must be a finite float > 0.0")
        if self.probation_rounds < 0:
            raise ValueError("probation_rounds must be >= 0")
        if not math.isfinite(self.probation_trust_weight) or not (0.0 < self.probation_trust_weight <= 1.0):
            raise ValueError("probation_trust_weight must be a finite float in (0.0, 1.0]")
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError("eps must be a finite float > 0.0")

        self._lock = threading.RLock()
        self._windows: dict[str, deque[float]] = {}
        self._master_windows: dict[str, deque[float]] = {}
        self._workers: dict[int, _WorkerGuardState] = {}
        self._accepted_samples: int = 0
        self._master_ema_gp: float | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_worker(self, worker_id: int) -> _WorkerGuardState:
        wid = int(worker_id)
        st = self._workers.get(wid)
        if st is None:
            st = _WorkerGuardState()
            self._workers[wid] = st
        return st

    def _normalize_component_norms(
        self,
        component_norms: Mapping[str, float],
        local_steps: int,
    ) -> tuple[dict[str, float] | None, str | None]:
        denom = math.sqrt(float(max(1, int(local_steps))))
        comps: dict[str, float] = {}
        explicit_all: float | None = None
        for raw_key, raw_val in component_norms.items():
            comp = str(raw_key)
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                return None, f"invalid_delta_norm:{comp}"
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                return None, f"invalid_delta_norm:{comp}"
            if comp == "all":
                explicit_all = val
            else:
                comps[comp] = val

        normed: dict[str, float] = {c: v / denom for c, v in comps.items()}
        if explicit_all is not None:
            normed["all"] = explicit_all / denom
        elif comps:
            all_raw = math.sqrt(sum(v * v for v in comps.values()))
            normed["all"] = all_raw / denom
        return normed, None

    def _baseline_samples_for(self, comp: str) -> list[float] | None:
        worker_win = self._windows.get(comp)
        if worker_win is not None and len(worker_win) >= self.min_samples:
            return list(worker_win)
        master_win = self._master_windows.get(comp)
        if master_win and len(master_win) > 0:
            combined = list(master_win)
            if worker_win:
                combined.extend(worker_win)
            if len(combined) > self.window_size:
                combined = combined[-self.window_size :]
            return combined
        return None

    def _component_stats(self, comp: str) -> tuple[float, float, int] | None:
        samples = self._baseline_samples_for(comp)
        if not samples:
            return None
        med = _median(samples)
        mad = _median([abs(x - med) for x in samples])
        sigma = max(1.4826 * mad, self.min_sigma)
        return med, sigma, len(samples)

    def _ordered_components(self, keys: Sequence[str]) -> list[str]:
        present = set(keys)
        ordered: list[str] = [c for c in COMPONENT_GROUPS if c in present]
        extras = sorted(c for c in present if c not in COMPONENT_GROUPS and c != "all")
        ordered.extend(extras)
        if "all" in present:
            ordered.append("all")
        return ordered

    # ------------------------------------------------------------------
    # Stage 1: Pre-unpack round_metrics gate
    # ------------------------------------------------------------------

    @_locked
    def observe_master_gp(self, gp_value: float, *, decay: float = 0.9) -> None:
        """Optionally track Master's own exponential moving average gradient penalty."""
        if isinstance(gp_value, bool) or not isinstance(gp_value, (int, float)):
            return
        val = float(gp_value)
        if not math.isfinite(val) or val < 0.0:
            return
        if self._master_ema_gp is None:
            self._master_ema_gp = val
        else:
            d = max(0.0, min(0.9999, float(decay)))
            self._master_ema_gp = d * self._master_ema_gp + (1.0 - d) * val

    @_locked
    def check_round_metrics(
        self,
        worker_id: int,
        round_metrics: Mapping[str, Any] | None,
        *,
        master_ema_gp: float | None = None,
    ) -> GuardDecision:
        """Stage-1 pre-unpack check over worker-reported ``round_metrics``."""
        wid = int(worker_id)
        if self.is_quarantined(wid):
            st = self._workers[wid]
            return GuardDecision(
                action="reject",
                reason="worker_quarantined",
                clip_scale=0.0,
                details={"worker_id": wid, "quarantine_reason": st.quarantine_reason},
            )

        if round_metrics is None:
            return GuardDecision(action="accept", reason="ok", clip_scale=1.0)
        if not isinstance(round_metrics, Mapping):
            return GuardDecision(
                action="reject",
                reason="invalid_round_metrics",
                clip_scale=0.0,
                details={"type": type(round_metrics).__name__},
            )
        if not round_metrics:
            return GuardDecision(action="accept", reason="ok", clip_scale=1.0)

        # 1. Check nan_steps > 0 (or malformed nan_steps).
        if "nan_steps" in round_metrics and round_metrics["nan_steps"] is not None:
            raw_nan = round_metrics["nan_steps"]
            if (
                isinstance(raw_nan, bool)
                or not isinstance(raw_nan, (int, float))
                or not math.isfinite(float(raw_nan))
                or float(raw_nan) > 0.0
            ):
                return GuardDecision(
                    action="reject",
                    reason="nan_steps",
                    clip_scale=0.0,
                    details={"nan_steps": raw_nan},
                )

        # 2. Check all scalar metrics (losses, GP, grad norms, etc.) for finiteness.
        bad = _find_non_finite_scalar(round_metrics)
        if bad is not None:
            bad_key, bad_val = bad
            return GuardDecision(
                action="reject",
                reason=f"non_finite_metric:{bad_key}",
                clip_scale=0.0,
                details={"metric": bad_key, "value": str(bad_val)},
            )

        # 3. Check GP spike ratio against Master's EMA GP.
        eff_master_gp = self._master_ema_gp if master_ema_gp is None else master_ema_gp
        if (
            self.max_gp_spike_ratio > 0.0
            and eff_master_gp is not None
            and not isinstance(eff_master_gp, bool)
            and math.isfinite(float(eff_master_gp))
            and float(eff_master_gp) > 0.0
        ):
            eff_master_gp_f = float(eff_master_gp)
            threshold = self.max_gp_spike_ratio * max(eff_master_gp_f, self.min_gp_baseline)
            gp_mean_entry = _extract_finite_metric(round_metrics, _GP_MEAN_METRIC_KEYS)
            if gp_mean_entry is not None:
                mean_key, mean_val = gp_mean_entry
                if mean_val > threshold:
                    return GuardDecision(
                        action="reject",
                        reason="gp_spike",
                        clip_scale=0.0,
                        details={
                            "metric": mean_key,
                            "value": mean_val,
                            "gp_mean": mean_val,
                            "master_ema_gp": eff_master_gp_f,
                            "min_gp_baseline": float(self.min_gp_baseline),
                            "threshold": threshold,
                        },
                    )
                gp_max_entry = _extract_finite_metric(round_metrics, _GP_MAX_METRIC_KEYS)
                if gp_max_entry is not None:
                    max_key, max_val = gp_max_entry
                    catastrophic_threshold = _GP_CATASTROPHIC_MAX_MULTIPLIER * threshold
                    if max_val > catastrophic_threshold:
                        return GuardDecision(
                            action="reject",
                            reason="gp_spike",
                            clip_scale=0.0,
                            details={
                                "metric": max_key,
                                "value": max_val,
                                "gp_max": max_val,
                                "gp_mean": mean_val,
                                "master_ema_gp": eff_master_gp_f,
                                "min_gp_baseline": float(self.min_gp_baseline),
                                "threshold": catastrophic_threshold,
                                "base_threshold": threshold,
                            },
                        )
            else:
                legacy_gp_entry = _extract_finite_metric(round_metrics, _GP_METRIC_KEYS)
                if legacy_gp_entry is not None:
                    gp_key_used, gp_val = legacy_gp_entry
                    if gp_val > threshold:
                        return GuardDecision(
                            action="reject",
                            reason="gp_spike",
                            clip_scale=0.0,
                            details={
                                "metric": gp_key_used,
                                "value": gp_val,
                                "gp_max": gp_val,
                                "master_ema_gp": eff_master_gp_f,
                                "min_gp_baseline": float(self.min_gp_baseline),
                                "threshold": threshold,
                            },
                        )

        return GuardDecision(action="accept", reason="ok", clip_scale=1.0)

    # ------------------------------------------------------------------
    # Stage 2: Per-component step-normalized rolling MAD outlier guard
    # ------------------------------------------------------------------

    @_locked
    def observe_master_baseline(
        self,
        component_norms: Mapping[str, float],
        steps: int,
    ) -> None:
        """Record Master's own local step movement to bootstrap MAD baselines during warmup."""
        normed, err = self._normalize_component_norms(component_norms, steps)
        if err is not None or normed is None:
            return
        for comp, val in normed.items():
            if val <= 0.0:
                continue
            win = self._master_windows.get(comp)
            if win is None:
                win = deque(maxlen=self.window_size)
                self._master_windows[comp] = win
            win.append(math.log(val + self.eps))

    @_locked
    def check_delta_norms(
        self,
        worker_id: int,
        component_norms: Mapping[str, float],
        local_steps: int,
        *,
        soft_sigma_override: float | None = None,
    ) -> GuardDecision:
        """Stage-2 per-component step-normalized rolling MAD outlier check (pure / read-only)."""
        wid = int(worker_id)
        if self.is_quarantined(wid):
            st = self._workers[wid]
            return GuardDecision(
                action="reject",
                reason="worker_quarantined",
                clip_scale=0.0,
                details={"worker_id": wid, "quarantine_reason": st.quarantine_reason},
            )

        normed, err = self._normalize_component_norms(component_norms, local_steps)
        if err is not None or normed is None:
            return GuardDecision(
                action="reject",
                reason=err or "invalid_delta_norm",
                clip_scale=0.0,
            )

        eff_soft_sigma = (
            self.outlier_soft_sigma
            if soft_sigma_override is None
            else max(0.0, float(soft_sigma_override))
        )

        ordered = self._ordered_components(list(normed.keys()))
        evaluated_any = False

        worst_reject: tuple[float, str, float, float, float] | None = None  # (z, comp, r, med, sigma)
        strictest_clip: tuple[float, float, str, float, float, float] | None = None  # (scale, z, comp, r, med, sigma)
        max_z = float("-inf")
        max_z_comp: str | None = None
        comp_z_scores: dict[str, float] = {}

        for comp in ordered:
            r = normed[comp]
            stats = self._component_stats(comp)
            if stats is None:
                continue
            evaluated_any = True
            if r <= 0.0:
                continue
            med, sigma, _n = stats
            log_r = math.log(r + self.eps)
            z = (log_r - med) / sigma
            comp_z_scores[comp] = z
            if z > max_z:
                max_z = z
                max_z_comp = comp

            if self.outlier_mad_sigma > 0.0 and z > self.outlier_mad_sigma:
                if worst_reject is None or z > worst_reject[0]:
                    worst_reject = (z, comp, r, med, sigma)
            elif eff_soft_sigma > 0.0 and z > eff_soft_sigma:
                target_r = math.exp(med + eff_soft_sigma * sigma)
                scale = min(1.0, target_r / r)
                if strictest_clip is None or scale < strictest_clip[0]:
                    strictest_clip = (scale, z, comp, r, med, sigma)

        if worst_reject is not None:
            z, comp, r, med, sigma = worst_reject
            return GuardDecision(
                action="reject",
                reason=f"delta_norm_outlier:{comp}",
                clip_scale=0.0,
                z_score=float(z),
                component=comp,
                details={
                    "step_norm": r,
                    "median_norm": math.exp(med),
                    "mad_sigma": sigma,
                    "reject_threshold": math.exp(med + self.outlier_mad_sigma * sigma),
                    "z_scores": comp_z_scores,
                },
            )

        if strictest_clip is not None:
            scale, z, comp, r, med, sigma = strictest_clip
            return GuardDecision(
                action="clip",
                reason=f"delta_norm_soft_clip:{comp}",
                clip_scale=float(scale),
                z_score=float(z),
                component=comp,
                details={
                    "step_norm": r,
                    "median_norm": math.exp(med),
                    "mad_sigma": sigma,
                    "soft_threshold": math.exp(med + eff_soft_sigma * sigma),
                    "z_scores": comp_z_scores,
                },
            )

        return GuardDecision(
            action="accept",
            reason="ok" if evaluated_any else "warmup",
            clip_scale=1.0,
            z_score=0.0 if max_z == float("-inf") else float(max_z),
            component=max_z_comp,
            details={"z_scores": comp_z_scores},
        )

    @_locked
    def record_accepted(
        self,
        component_norms: Mapping[str, float],
        local_steps: int,
        *,
        worker_id: int | None = None,
    ) -> None:
        """Commit an accepted sync's step-normalized delta norms into the rolling MAD window."""
        normed, err = self._normalize_component_norms(component_norms, local_steps)
        if err is not None or normed is None:
            return
        for comp, val in normed.items():
            if val <= 0.0:
                continue
            win = self._windows.get(comp)
            if win is None:
                win = deque(maxlen=self.window_size)
                self._windows[comp] = win
            win.append(math.log(val + self.eps))
        self._accepted_samples += 1
        if worker_id is not None:
            self.record_acceptance(worker_id)

    # ------------------------------------------------------------------
    # Stage 3: Per-worker strike counter, probation & auto-quarantine
    # ------------------------------------------------------------------

    @_locked
    def record_rejection(self, worker_id: int, reason: str) -> StrikeResult:
        """Record a rejected submission for ``worker_id``, updating probation & quarantine."""
        wid = int(worker_id)
        st = self._get_worker(wid)
        was_quarantined = st.quarantined

        st.consecutive_rejections += 1
        st.total_rejections += 1
        st.probation_remaining = self.probation_rounds
        st.last_rejection_reason = str(reason)

        if self.worker_strike_limit > 0 and not st.quarantined:
            total = st.total_accepted + st.total_rejections
            min_rate_samples = max(6, self.worker_strike_limit * 2)
            if st.consecutive_rejections >= self.worker_strike_limit:
                st.quarantined = True
                st.quarantine_reason = f"consecutive_rejections({st.consecutive_rejections}):{reason}"
            elif total >= min_rate_samples and (float(st.total_rejections) / float(total)) > 0.5:
                st.quarantined = True
                st.quarantine_reason = f"rejection_rate({st.total_rejections}/{total}):{reason}"

        return StrikeResult(
            worker_id=wid,
            consecutive_rejections=st.consecutive_rejections,
            total_rejections=st.total_rejections,
            total_accepted=st.total_accepted,
            probation_remaining=st.probation_remaining,
            quarantined=st.quarantined,
            newly_quarantined=(st.quarantined and not was_quarantined),
            quarantine_reason=st.quarantine_reason,
            trust_weight=self.trust_weight(wid),
        )

    @_locked
    def record_acceptance(self, worker_id: int) -> None:
        """Record an accepted submission for ``worker_id``, decaying probation."""
        wid = int(worker_id)
        st = self._get_worker(wid)
        st.consecutive_rejections = 0
        st.total_accepted += 1
        if st.probation_remaining > 0:
            st.probation_remaining -= 1

    @_locked
    def trust_weight(self, worker_id: int) -> float:
        """Return effective trust weight in ``[0.0, 1.0]`` for ``worker_id``."""
        st = self._workers.get(int(worker_id))
        if st is None:
            return 1.0
        if st.quarantined:
            return 0.0
        if st.probation_remaining > 0:
            return float(self.probation_trust_weight)
        return 1.0

    @_locked
    def is_quarantined(self, worker_id: int) -> bool:
        """Return whether ``worker_id`` has been auto-quarantined."""
        st = self._workers.get(int(worker_id))
        return bool(st.quarantined) if st is not None else False

    @_locked
    def worker_state(self, worker_id: int) -> dict[str, Any]:
        """Return a JSON-serializable summary of strike/probation state for ``worker_id``."""
        wid = int(worker_id)
        st = self._workers.get(wid)
        if st is None:
            return {
                "worker_id": wid,
                "consecutive_rejections": 0,
                "total_rejections": 0,
                "total_accepted": 0,
                "probation_remaining": 0,
                "quarantined": False,
                "quarantine_reason": None,
                "last_rejection_reason": None,
                "trust_weight": 1.0,
            }
        out = st.to_dict()
        out["worker_id"] = wid
        out["trust_weight"] = self.trust_weight(wid)
        return out

    # ------------------------------------------------------------------
    # Stage 4: Observability snapshot & portable checkpoint state_dict
    # ------------------------------------------------------------------

    @_locked
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of MAD thresholds and quarantined workers."""
        all_stats = self._component_stats("all")
        if all_stats is not None:
            med_all, sigma_all, _ = all_stats
            median_norm: float | None = float(math.exp(med_all))
            mad_sigma: float | None = float(sigma_all)
            soft_threshold: float | None = (
                float(math.exp(med_all + self.outlier_soft_sigma * sigma_all))
                if self.outlier_soft_sigma > 0.0
                else None
            )
            reject_threshold: float | None = (
                float(math.exp(med_all + self.outlier_mad_sigma * sigma_all))
                if self.outlier_mad_sigma > 0.0
                else None
            )
        else:
            median_norm = None
            mad_sigma = None
            soft_threshold = None
            reject_threshold = None

        all_comps = set(self._windows.keys()) | set(self._master_windows.keys())
        components: dict[str, dict[str, Any]] = {}
        for comp in self._ordered_components(list(all_comps)):
            c_stats = self._component_stats(comp)
            w_len = len(self._windows.get(comp, ()))
            m_len = len(self._master_windows.get(comp, ()))
            if c_stats is not None:
                c_med, c_sig, c_n = c_stats
                components[comp] = {
                    "median_norm": float(math.exp(c_med)),
                    "mad_sigma": float(c_sig),
                    "soft_threshold": (
                        float(math.exp(c_med + self.outlier_soft_sigma * c_sig))
                        if self.outlier_soft_sigma > 0.0
                        else None
                    ),
                    "reject_threshold": (
                        float(math.exp(c_med + self.outlier_mad_sigma * c_sig))
                        if self.outlier_mad_sigma > 0.0
                        else None
                    ),
                    "samples": int(c_n),
                    "accepted_samples": int(w_len),
                    "master_samples": int(m_len),
                }
            else:
                components[comp] = {
                    "median_norm": None,
                    "mad_sigma": None,
                    "soft_threshold": None,
                    "reject_threshold": None,
                    "samples": int(w_len + m_len),
                    "accepted_samples": int(w_len),
                    "master_samples": int(m_len),
                }

        quarantined_workers = sorted(wid for wid, st in self._workers.items() if st.quarantined)
        return {
            "median_norm": median_norm,
            "mad_sigma": mad_sigma,
            "soft_threshold": soft_threshold,
            "reject_threshold": reject_threshold,
            "accepted_samples": int(self._accepted_samples),
            "quarantined_workers": quarantined_workers,
            "master_ema_gp": self._master_ema_gp,
            "components": components,
            "workers": {wid: self.worker_state(wid) for wid in sorted(self._workers.keys())},
        }

    @_locked
    def state_dict(self) -> dict[str, Any]:
        """Serialize guard state into pure Python primitives (JSON / weights_only=True safe)."""
        return {
            "schema": 1,
            "outlier_mad_sigma": float(self.outlier_mad_sigma),
            "outlier_soft_sigma": float(self.outlier_soft_sigma),
            "max_gp_spike_ratio": float(self.max_gp_spike_ratio),
            "min_gp_baseline": float(self.min_gp_baseline),
            "worker_strike_limit": int(self.worker_strike_limit),
            "window_size": int(self.window_size),
            "min_samples": int(self.min_samples),
            "min_sigma": float(self.min_sigma),
            "probation_rounds": int(self.probation_rounds),
            "probation_trust_weight": float(self.probation_trust_weight),
            "eps": float(self.eps),
            "accepted_samples": int(self._accepted_samples),
            "master_ema_gp": self._master_ema_gp,
            "windows": {comp: [float(x) for x in dq] for comp, dq in self._windows.items()},
            "master_windows": {comp: [float(x) for x in dq] for comp, dq in self._master_windows.items()},
            "workers": {str(wid): st.to_dict() for wid, st in self._workers.items()},
        }

    @_locked
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore guard state from a dict produced by ``state_dict()``."""
        if "outlier_mad_sigma" in state:
            self.outlier_mad_sigma = float(state["outlier_mad_sigma"])
        if "outlier_soft_sigma" in state:
            self.outlier_soft_sigma = float(state["outlier_soft_sigma"])
        if "max_gp_spike_ratio" in state:
            self.max_gp_spike_ratio = float(state["max_gp_spike_ratio"])
        if "min_gp_baseline" in state:
            self.min_gp_baseline = float(state["min_gp_baseline"])
        if "worker_strike_limit" in state:
            self.worker_strike_limit = int(state["worker_strike_limit"])
        if "window_size" in state:
            self.window_size = max(1, int(state["window_size"]))
        if "min_samples" in state:
            self.min_samples = max(1, int(state["min_samples"]))
        if "min_sigma" in state:
            self.min_sigma = float(state["min_sigma"])
        if "probation_rounds" in state:
            self.probation_rounds = max(0, int(state["probation_rounds"]))
        if "probation_trust_weight" in state:
            self.probation_trust_weight = float(state["probation_trust_weight"])
        if "eps" in state:
            self.eps = float(state["eps"])

        self._accepted_samples = int(state.get("accepted_samples", 0))
        raw_gp = state.get("master_ema_gp")
        self._master_ema_gp = None if raw_gp is None else float(raw_gp)

        self._windows = {}
        for comp, vals in (state.get("windows") or {}).items():
            if isinstance(vals, (list, tuple)):
                dq: deque[float] = deque(maxlen=self.window_size)
                for x in vals:
                    xf = float(x)
                    if math.isfinite(xf):
                        dq.append(xf)
                self._windows[str(comp)] = dq

        self._master_windows = {}
        for comp, vals in (state.get("master_windows") or {}).items():
            if isinstance(vals, (list, tuple)):
                dq_m: deque[float] = deque(maxlen=self.window_size)
                for x in vals:
                    xf = float(x)
                    if math.isfinite(xf):
                        dq_m.append(xf)
                self._master_windows[str(comp)] = dq_m

        self._workers = {}
        for wid_key, raw_st in (state.get("workers") or {}).items():
            if isinstance(raw_st, Mapping):
                self._workers[int(wid_key)] = _WorkerGuardState.from_dict(raw_st)


__all__ = [
    "COMPONENT_GROUPS",
    "GuardDecision",
    "StrikeResult",
    "SwarmSubmissionGuard",
]
