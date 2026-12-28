"""Small command interface shared by installed console and module entrypoints."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

from . import __version__


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _port_number(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be an integer port number, got {value!r}")
    if not (0 <= number <= 65535):
        raise argparse.ArgumentTypeError(f"port number out of range (0..65535): {number}")
    return number


def _non_negative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def _preview_every(value):
    return 'auto' if value == 'auto' else _positive_int(value)


def _preview_keep(value):
    """Bound the retained preview history; 'all' keeps every published sample."""
    from .previews import KEEP_ALL
    if isinstance(value, str) and value.strip().lower() == "all":
        return KEEP_ALL
    return _positive_int(value)


def _public_origin(value):
    """An absolute http(s) origin for a TLS proxy in front of the viewer."""
    from .web_session import normalize_public_origin
    try:
        return normalize_public_origin(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _sample_name(value):
    # Validated without importing training dependencies.
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,15}", value) is None:
        raise argparse.ArgumentTypeError(
            "must be 1-16 letters, digits, dots, colons, underscores or hyphens")
    return value


def _positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number of seconds")
    return number


def _non_negative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    return number


def _positive_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite positive number")
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def _non_negative_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    if not math.isfinite(number) or number < 0.0:
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    return number


def _half_open_unit_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite number in [0.0, 1.0)")
    if not math.isfinite(number) or not (0.0 <= number < 1.0):
        raise argparse.ArgumentTypeError("must be a finite number in [0.0, 1.0)")
    return number


def _positive_unit_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite number in (0.0, 1.0]")
    if not math.isfinite(number) or not (0.0 < number <= 1.0):
        raise argparse.ArgumentTypeError("must be a finite number in (0.0, 1.0]")
    return number


def _unit_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite number in [0.0, 1.0]")
    if not math.isfinite(number) or not (0.0 <= number <= 1.0):
        raise argparse.ArgumentTypeError("must be a finite number in [0.0, 1.0]")
    return number


def _signed_unit_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite number in [-1.0, 1.0]")
    if not math.isfinite(number) or not (-1.0 <= number <= 1.0):
        raise argparse.ArgumentTypeError("must be a finite number in [-1.0, 1.0]")
    return number


def _quic_streams_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be an integer in [1, 16]")
    if not (1 <= number <= 16):
        raise argparse.ArgumentTypeError("must be an integer in [1, 16]")
    return number


_FEDERATED_GROUP_DESCRIPTION = (
    "Hierarchical asynchronous federated training over TCP (frozen backbones are never sent; "
    "run `hypergan schema --section federated --json` for full [federated] TOML schema). "
    "Modes (--federated): "
    "master = active trainer + TCP coordinator owning run_dir, checkpoints, previews, and evals; "
    "worker = headless remote trainer syncing trainable deltas/weights over TCP; "
    "local = spawns real separate OS processes per GPU/island over loopback TCP to mirror multi-machine training. "
    "Islands: each participant can be 1 GPU or a multi-GPU/multi-node replicated island via --devices, --nodes, or --profile "
    "(use --fed-islands '0,1;2,3' for local multi-GPU islands or 'cpu;cpu' for CPU). "
    "Examples: "
    "local 2-GPU: `hypergan train model.toml --devices 0,1 --federated local`; "
    "master: `hypergan train model.toml --federated master --fed-bind 0.0.0.0:29600`; "
    "worker: `hypergan train model.toml --federated worker --fed-master tcp://HOST:29600`; "
    "zero-config TLS join: `hypergan join tls://HOST:29600?pin=sha256:... --devices 0`."
)

_FEDERATED_CLI_MAP = (
    ("federated", "role"),
    ("fed_bind", "bind"),
    ("fed_master", "master"),
    ("fed_token", "token"),
    ("fed_islands", "islands"),
    ("fed_node_id", "node_id"),
    ("fed_label", "label"),
    ("fed_warmup", "warmup_steps"),
    ("fed_sync_every", "sync_every_steps"),
    ("fed_stagger", "stagger_offset"),
    ("fed_cooldown", "cooldown_steps"),
    ("fed_stop_on", "stop_on"),
    ("fed_merge", "merge_rule"),
    ("fed_outer_lr", "outer_lr"),
    ("fed_outer_momentum", "outer_momentum"),
    ("fed_mix_alpha", "mix_alpha"),
    ("fed_staleness", "staleness_decay"),
    ("fed_quorum", "quorum"),
    ("fed_quorum_grace", "quorum_grace_seconds"),
    ("fed_quorum_agg", "quorum_aggregator"),
    ("fed_opt_sync", "sync_optimizer_state"),
    ("fed_ema_mode", "ema_mode"),
    ("fed_wire_dtype", "wire_dtype"),
    ("fed_max_delta_norm", "max_delta_norm"),
    ("fed_fail_on_worker_error", "fail_on_worker_error"),
    ("fed_heartbeat", "heartbeat_interval"),
    ("fed_lease", "worker_lease_seconds"),
    ("fed_reconnect_max", "reconnect_max_seconds"),
    ("fed_max_round_seconds", "max_round_seconds"),
    ("fed_min_round_steps", "min_round_steps"),
    ("fed_step_scale_mode", "step_scale_mode"),
    ("fed_outlier_mad", "outlier_mad_sigma"),
    ("fed_strike_limit", "worker_strike_limit"),
    ("fed_strict_config", "strict_config_parity"),
    ("fed_tls", "tls"),
    ("fed_tls_cert", "tls_cert"),
    ("fed_tls_key", "tls_key"),
    ("fed_tls_pin", "tls_pin"),
    ("fed_async_sync", "async_sync"),
    ("fed_reverse_merge_alpha", "reverse_merge_alpha"),
    ("fed_max_overlap_steps", "max_overlap_steps"),
    ("fed_quorum_cosine_min", "quorum_cosine_min"),
    ("fed_quorum_min_trimmed", "quorum_min_trimmed"),
    ("fed_quorum_grace_adaptive", "quorum_grace_adaptive"),
    ("fed_delta_reply_ring_size", "delta_reply_ring_size"),
    ("fed_wire_compression", "wire_compression"),
    ("fed_transport", "transport"),
    ("fed_quic_streams", "quic_streams"),
    ("fed_quic_fallback", "quic_fallback"),
)


def _add_federated_options(parser):
    """Attach the torch-free 'federated training' argument group to train/resume parsers."""
    from .federated.config import (
        EMA_MODES,
        MERGE_RULES,
        OPT_SYNC_MODES,
        QUORUM_AGGREGATORS,
        ROLES,
        STALENESS_MODES,
        STEP_SCALE_MODES,
        STOP_ON_MODES,
        TLS_MODES,
        TRANSPORTS,
        WIRE_COMPRESSIONS,
        WIRE_DTYPES,
    )

    group = parser.add_argument_group("federated training", description=_FEDERATED_GROUP_DESCRIPTION)
    group.add_argument(
        "--federated", choices=ROLES, default=None,
        help="enable federated training role: master, worker, or local (default: disabled)",
    )
    group.add_argument(
        "--fed-bind", default=None, metavar="HOST:PORT",
        help="TCP/TLS bind address for master/local coordinator (default: 0.0.0.0:29600 for master, 127.0.0.1:0 for local)",
    )
    group.add_argument(
        "--fed-master", default=None, metavar="tcp://HOST:PORT | tls://HOST:PORT | quic://HOST:PORT",
        help="master URI required for --federated worker (tcp://HOST:PORT, tls://HOST:PORT[?pin=...], or quic://HOST:PORT[?pin=...])",
    )
    group.add_argument(
        "--fed-token", default=None, metavar="TOKEN",
        help="optional shared bearer token for TCP/TLS auth (or set HYPERGAN_FED_TOKEN env var to keep secrets out of argv)",
    )
    group.add_argument(
        "--fed-islands", default=None, metavar="SPEC",
        help="semicolon-separated island device specs for --federated local (e.g. '0;1', '0,1;2,3', or 'cpu;cpu')",
    )
    group.add_argument(
        "--fed-node-id", type=_positive_int, default=None, metavar="N",
        help="explicit positive integer worker_id (>= 1) for --federated worker (default: auto-assigned by master)",
    )
    group.add_argument(
        "--fed-label", default=None, metavar="LABEL",
        help="optional human-readable worker label displayed in Swarm Observatory telemetry",
    )
    group.add_argument(
        "--fed-warmup", type=_non_negative_int, default=None, metavar="STEPS",
        help="master-only solo warmup steps before publishing v0 to workers (default: 0)",
    )
    group.add_argument(
        "--fed-sync-every", type=_positive_int, default=None, metavar="STEPS",
        help="local steps each worker trains between TCP/TLS syncs with master (default: 100)",
    )
    group.add_argument(
        "--fed-stagger", type=_non_negative_int, default=None, metavar="STEPS",
        help="per-worker first-round step offset to stagger initial sync arrivals (default: 0)",
    )
    group.add_argument(
        "--fed-cooldown", type=_non_negative_int, default=None, metavar="STEPS",
        help="master-only solo cooldown refinement steps at the end of training after workers exit (default: 0)",
    )
    group.add_argument(
        "--fed-stop-on", choices=STOP_ON_MODES, default=None,
        help="stopping counter: effective_steps (master + merged worker steps, default) or master_steps",
    )
    group.add_argument(
        "--fed-merge", choices=MERGE_RULES, default=None,
        help="master merge rule: delta_sgd (default), delayed_nesterov, weight_average, or quorum_diloco",
    )
    group.add_argument(
        "--fed-outer-lr", type=_positive_float, default=None, metavar="LR",
        help="outer learning rate (> 0) scaling federated deltas on master (default: 0.5)",
    )
    group.add_argument(
        "--fed-outer-momentum", type=_half_open_unit_float, default=None, metavar="M",
        help="outer Nesterov momentum in [0.0, 1.0) (default: 0.0 for quorum_diloco, 0.9 for delayed_nesterov)",
    )
    group.add_argument(
        "--fed-mix-alpha", type=_positive_unit_float, default=None, metavar="ALPHA",
        help="worker weight blend factor in (0.0, 1.0] for weight_average (default: 0.25)",
    )
    group.add_argument(
        "--fed-staleness", choices=STALENESS_MODES, default=None,
        help="staleness damping schedule for delayed updates: polynomial (default), constant, or hinge",
    )
    group.add_argument(
        "--fed-quorum", type=_positive_int, default=None, metavar="K",
        help="minimum worker submissions per merged batch for quorum_diloco (default: 1)",
    )
    group.add_argument(
        "--fed-quorum-grace", type=_positive_seconds, default=None, metavar="SECONDS",
        help="max seconds (> 0) to wait for a full quorum_diloco batch before merging partial arrivals (default: 5.0)",
    )
    group.add_argument(
        "--fed-quorum-agg", choices=QUORUM_AGGREGATORS, default=None,
        help="quorum batch aggregator for quorum_diloco: mean (default) or trimmed_mean (drops top norm outlier when K>=3)",
    )
    group.add_argument(
        "--fed-opt-sync", choices=OPT_SYNC_MODES, default=None,
        help="optimizer and regularizer state sync policy: merge (default), moments_only, master, or local",
    )
    group.add_argument(
        "--fed-ema-mode", choices=EMA_MODES, default=None,
        help="EMA tracking policy on master: master (tracks merged live weights, default) or merge (blends worker EMA)",
    )
    group.add_argument(
        "--fed-wire-dtype", choices=WIRE_DTYPES, default=None,
        help="wire tensor dtype for federated deltas, optimizer moments, and outbound snapshots: float32 (default), bfloat16, or float16",
    )
    group.add_argument(
        "--fed-max-delta-norm", type=_non_negative_float, default=None, metavar="NORM",
        help="global L2 clip norm for incoming worker deltas; 0 disables clipping (default: 0.0)",
    )
    group.add_argument(
        "--fed-heartbeat", type=_positive_seconds, default=None, metavar="SECONDS",
        help="worker heartbeat interval in seconds (> 0, must be < --fed-lease; default: 10.0)",
    )
    group.add_argument(
        "--fed-lease", type=_positive_seconds, default=None, metavar="SECONDS",
        help="master lease timeout in seconds before silent workers are marked dropped (default: 45.0)",
    )
    group.add_argument(
        "--fed-reconnect-max", type=_non_negative_float, default=None, metavar="SECONDS",
        help="maximum total seconds a worker retries transient disconnects before exiting; 0 disables (default: 600.0)",
    )
    group.add_argument(
        "--fed-max-round-seconds", type=_non_negative_float, default=None, metavar="SECONDS",
        help="wall-clock round cap in seconds for heterogeneous workers; 0 disables time capping (default: 0.0)",
    )
    group.add_argument(
        "--fed-min-round-steps", type=_positive_int, default=None, metavar="STEPS",
        help="minimum local steps a worker completes before --fed-max-round-seconds can end a round (default: 5)",
    )
    group.add_argument(
        "--fed-step-scale-mode", choices=STEP_SCALE_MODES, default=None,
        help="work-conserving delta step scaling for partial rounds: auto (default), linear, sqrt, or none",
    )
    group.add_argument(
        "--fed-outlier-mad", type=_non_negative_float, default=None, metavar="SIGMA",
        help="rolling MAD z-score threshold to hard-reject flaky-GPU delta norm outliers; 0 disables (default: 5.0)",
    )
    group.add_argument(
        "--fed-strike-limit", type=_non_negative_int, default=None, metavar="N",
        help="consecutive rejection strikes before master auto-quarantines a worker; 0 disables (default: 3)",
    )
    group.add_argument(
        "--fed-strict-config", action="store_true", default=None,
        help="require exact legacy config_sha256 parity on REGISTER instead of 3-tier heterogeneous contracts",
    )
    group.add_argument(
        "--fed-tls", choices=TLS_MODES, default=None,
        help="coordinator transport TLS mode: off (default), auto (ephemeral self-signed cert + pin), or cert",
    )
    group.add_argument(
        "--fed-tls-cert", default=None, metavar="PATH",
        help="PEM certificate file path required when --fed-tls cert is enabled",
    )
    group.add_argument(
        "--fed-tls-key", default=None, metavar="PATH",
        help="PEM private key file path required when --fed-tls cert is enabled",
    )
    group.add_argument(
        "--fed-tls-pin", default=None, metavar="sha256:HEX",
        help="expected master TLS certificate DER SHA-256 pin ('sha256:<64hex>') for worker verification",
    )
    group.add_argument(
        "--fed-async-sync", action=argparse.BooleanOptionalAction, default=None,
        help="enable zero-stall async sync overlap with reverse-merge on workers (propagated in master swarm policy; default: off)",
    )
    group.add_argument(
        "--fed-reverse-merge-alpha", type=_unit_float, default=None, metavar="ALPHA",
        help="reverse-merge carry-over weight in [0.0, 1.0] for async overlap (default: 1.0)",
    )
    group.add_argument(
        "--fed-max-overlap-steps", type=_non_negative_int, default=None, metavar="STEPS",
        help="max local GPU steps allowed while an async sync is in flight; 0 = round target (default: 0)",
    )
    group.add_argument(
        "--fed-quorum-cosine-min", type=_signed_unit_float, default=None, metavar="COS",
        help="minimum leave-one-out cosine similarity in [-1.0, 1.0] for quorum_diloco trimmed_mean; <= -1.0 disables (default: -0.25)",
    )
    group.add_argument(
        "--fed-quorum-min-trimmed", type=_positive_int, default=None, metavar="K",
        help="minimum batch size for full trimmed_mean protection before grace-bypass capping activates (default: 3)",
    )
    group.add_argument(
        "--fed-quorum-grace-adaptive", action=argparse.BooleanOptionalAction, default=None,
        help="adapt quorum_grace_seconds from rolling median inter-arrival sync times (default: off)",
    )
    group.add_argument(
        "--fed-delta-reply-ring-size", type=_non_negative_int, default=None, metavar="N",
        help="number of recent weights-only master snapshots retained for compact delta replies; 0 disables (default: 16)",
    )
    group.add_argument(
        "--fed-wire-compression", choices=WIRE_COMPRESSIONS, default=None,
        help="lossless wire payload compression codec: none (default), auto, zstd, or zlib",
    )
    group.add_argument(
        "--fed-transport", choices=TRANSPORTS, default=None,
        help="coordinator wire transport: tcp (default), quic (UDP/QUIC + TLS 1.3), or dual",
    )
    group.add_argument(
        "--fed-quic-streams", type=_quic_streams_int, default=None, metavar="N",
        help="number of parallel QUIC data streams per transfer in [1, 16] (default: 4)",
    )
    group.add_argument(
        "--fed-quic-fallback", action=argparse.BooleanOptionalAction, default=None,
        help="allow quic:// workers to fall back cleanly to tls:// TCP if UDP is blocked (default: on)",
    )
    group.add_argument(
        "--fed-fail-on-worker-error", action="store_true", default=None,
        help="abort master/local training if any worker fails instead of tolerating worker dropout",
    )


def _collect_federated_cli_overrides(args) -> dict | None:
    """Build a FederatedConfig override dict from parsed CLI args, or None if no federated flags were set."""
    overrides = {}
    for attr, field_name in _FEDERATED_CLI_MAP:
        value = getattr(args, attr, None)
        if value is not None:
            overrides[field_name] = value
    return overrides or None


class _RejectRawMirrorTokenAction(argparse.Action):
    """Explicitly refuse raw secret CLI flags (and block argparse prefix abbreviation to --*-token-file)."""

    def __init__(self, option_strings, dest, flag_name="--token", file_flag="--token-file", **kwargs):
        self._flag_name = flag_name
        self._file_flag = file_flag
        kwargs.setdefault("nargs", "?")
        kwargs.setdefault("default", argparse.SUPPRESS)
        kwargs.setdefault("help", argparse.SUPPRESS)
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(
            f"{self._flag_name} is not supported (passing secrets in CLI arguments exposes them "
            f"in process lists); set HYPERGAN_MIRROR_TOKEN or pass {self._file_flag} PATH"
        )


def _add_mirror_options(parser):
    """Attach the torch-free 'remote mirror' argument group to train/resume parsers."""
    from .mirror.protocol import CHECKPOINT_POLICIES, DEFAULT_DRAIN_TIMEOUT

    group = parser.add_argument_group(
        "remote mirror",
        description=(
            "Stream live metrics, previews, evaluations, checkpoints, and bidirectional controls "
            "outbound over HTTP(S) to a detached `hypergan mirror` server (zero inbound ports on "
            "the training host; auth via HYPERGAN_MIRROR_TOKEN or --mirror-token-file)."
        ),
    )
    group.add_argument(
        "--mirror",
        default=None,
        metavar="URL",
        help="remote HyperGAN Mirror base URL (e.g. https://mirror.example.com; fallback: HYPERGAN_MIRROR_URL)",
    )
    group.add_argument(
        "--mirror-checkpoints",
        dest="mirror_checkpoints",
        choices=CHECKPOINT_POLICIES,
        default="latest",
        help="checkpoint mirroring policy: latest (default), all, bundle (EMA model.pt only), or none",
    )
    group.add_argument(
        "--mirror-token",
        dest="_rejected_mirror_token",
        action=_RejectRawMirrorTokenAction,
        flag_name="--mirror-token",
        file_flag="--mirror-token-file",
    )
    group.add_argument(
        "--mirror-token-file",
        dest="mirror_token_file",
        default=None,
        metavar="PATH",
        help="read mirror bearer token from file instead of HYPERGAN_MIRROR_TOKEN env var",
    )
    group.add_argument(
        "--mirror-ca-cert",
        dest="mirror_ca_cert",
        default=None,
        metavar="PATH",
        help="custom PEM CA certificate bundle for HTTPS mirror verification",
    )
    group.add_argument(
        "--mirror-drain-timeout",
        dest="mirror_drain_timeout",
        type=_non_negative_float,
        default=DEFAULT_DRAIN_TIMEOUT,
        metavar="SECONDS",
        help=f"maximum seconds to flush pending mirror telemetry/artifacts on shutdown (default: {DEFAULT_DRAIN_TIMEOUT:g})",
    )


def _parse_mirror_runs(raw_runs) -> tuple[str, ...]:
    """Parse repeatable or comma-separated --runs values into a deduplicated tuple."""
    parsed: list[str] = []
    for item in raw_runs or ():
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return tuple(parsed)


def _resolve_cli_mirror_config(args):
    """Build and validate a MirrorConfig from train/resume CLI flags and env vars, or None."""
    from .mirror.protocol import DEFAULT_DRAIN_TIMEOUT, MIRROR_URL_ENV, MirrorConfig

    raw_url = getattr(args, "mirror", None)
    if raw_url is None:
        env_url = os.environ.get(MIRROR_URL_ENV)
        if env_url and env_url.strip():
            raw_url = env_url.strip()

    token_file = getattr(args, "mirror_token_file", None)
    ca_cert = getattr(args, "mirror_ca_cert", None)
    if raw_url is None:
        if token_file is not None or ca_cert is not None:
            raise ValueError(
                "--mirror-token-file and --mirror-ca-cert require --mirror URL or HYPERGAN_MIRROR_URL"
            )
        return None

    return MirrorConfig(
        url=raw_url,
        checkpoints=getattr(args, "mirror_checkpoints", "latest"),
        token_file=str(token_file) if token_file is not None else None,
        ca_cert=str(ca_cert) if ca_cert is not None else None,
        drain_timeout=getattr(args, "mirror_drain_timeout", DEFAULT_DRAIN_TIMEOUT),
    ).validate(require_url=True, resolve_env=True)


def _run_options(parser):
    from .ports import DEFAULT_VIEWER_PORT
    parser.add_argument("--profile", help="execution profile name or TOML path; new runs default to native device, existing runs inherit "
                                          "(multi-node profiles and the parameter_average/pseudo_gradient aggregation strategies are experimental)")
    from .execution import SERVICE_TIMEOUTS
    for name in SERVICE_TIMEOUTS:
        parser.add_argument("--" + name.replace("_", "-"), type=_positive_seconds,
                            help=argparse.SUPPRESS)
    server = parser.add_mutually_exclusive_group()
    server.add_argument("--server", action="store_true", help="require the local viewer before training starts")
    server.add_argument("--no-server", "--no-web", dest="no_server", action="store_true",
                        help="train without web imports or listening sockets")
    parser.add_argument("--port", "--server-port", dest="server_port", type=_port_number,
                        help=f"require a specific viewer port (default: {DEFAULT_VIEWER_PORT}; an occupied "
                             "port is an error, never a search; 0 selects any free port)")
    parser.add_argument("-b", "--bind", "--host", "--server-host", dest="server_host", default=None,
                        help="listen address (default: 127.0.0.1; e.g. -b 0.0.0.0)")
    parser.add_argument("--auth", choices=("none", "token"), help="viewer authentication (default: none)")
    parser.add_argument("--public-origin", type=_public_origin, metavar="URL",
                        help="absolute origin of a TLS proxy in front of the viewer, "
                             "e.g. https://machine.tailnet.ts.net (scheme, host and optional port only)")
    parser.add_argument("--open", action="store_true", help="require the viewer and open its sign-in page")
    parser.add_argument("--dev", "--viewer-dev", dest="viewer_dev", action="store_true",
                        help="serve browser assets fresh from this checkout (same as HYPERGAN_VIEWER_DEV=1)")
    parser.add_argument("--checkpoint-every", type=_positive_int,
                        help="save a complete checkpoint every N updates (default: 1000; existing runs inherit)")
    parser.add_argument("--max-seconds", type=_positive_seconds,
                        help="stop at an update boundary after this attempt's wall-time budget")
    parser.add_argument("--stop-after-steps", type=_positive_int,
                        help="stop this attempt after N updates, preserving the total learning-rate schedule")
    parser.add_argument("--progress-every", type=_positive_int,
                        help="print routine progress every N updates (default: 100; saved UI setting inherits)")
    parser.add_argument("--progress-json", action="store_true",
                        help="stream cadence-filtered JSONL progress, lifecycle events and a final result to stdout")
    previews = parser.add_mutually_exclusive_group()
    previews.add_argument("--preview-every", type=_preview_every, metavar="auto|N",
                          help="sample at step 0, then about every 5 seconds of training (auto) or every N updates")
    previews.add_argument("--no-previews", dest="preview_every", action="store_const", const=0,
                          help="disable periodic previews after the step-0 sample")
    parser.set_defaults(preview_every=None)
    parser.add_argument("--preview-keep", type=_preview_keep, metavar="N",
                        help="retain at most N periodic previews; when the run outgrows N "
                             "the older samples are thinned by doubling their spacing, so "
                             "the slider still spans the whole run (default: 64; pass "
                             "'all' to keep every sample; a resume inherits only a bound "
                             "that was asked for explicitly)")
    parser.add_argument("--preview-name", type=_sample_name,
                        help="short stable name indexing this run's generated samples "
                             "(default: g; the real batch is published as x)")


# How the run-management commands name a run (registry.resolve_destructive_target).
_RUN_TARGET = "run ID, short ID, slug, tag, run directory name, or path"

# Deprecated top-level command spellings: old -> (current command, warning).
# They still run for one release, warn on stderr and are not listed in --help.
_DEPRECATED_COMMANDS = {
    "prune": ("gc", "warning: `hypergan prune` is deprecated and will be removed; use `hypergan gc` "
                    "(views and events), or `hypergan checkpoints prune` for checkpoint retention"),
}


class _CustomParser(argparse.ArgumentParser):
    _active_argv: list[str] = []

    def parse_known_args(self, args=None, namespace=None):
        args = list(sys.argv[1:] if args is None else args)
        _CustomParser._active_argv = list(args)
        # Global options are flags without values, so the first positional is the command.
        index = next((i for i, arg in enumerate(args) if not arg.startswith("-")), None)
        if index is not None:
            command = args[index]
            if command in _DEPRECATED_COMMANDS:
                current, warning = _DEPRECATED_COMMANDS[command]
                print(warning, file=sys.stderr)
                args[index] = current
            elif command == "checkpoint" and args[index + 1:index + 2] == ["prune"]:
                self.error("`hypergan checkpoint prune` is not a command; use `hypergan checkpoints prune`")
        return super().parse_known_args(args, namespace)

    def error(self, message):
        is_json = "--json" in (_CustomParser._active_argv or sys.argv[1:])
        if is_json:
            envelope = {
                "ok": False,
                "error": {
                    "type": "ArgumentError",
                    "message": message,
                    "details": {},
                },
            }
            print(json.dumps(envelope, indent=2), file=sys.stdout)
            sys.exit(2)
        super().error(message)


class _CustomSubcommandParser(argparse.ArgumentParser):
    def error(self, message):
        is_json = "--json" in (_CustomParser._active_argv or sys.argv[1:])
        if is_json:
            envelope = {
                "ok": False,
                "error": {
                    "type": "ArgumentError",
                    "message": message,
                    "details": {},
                },
            }
            print(json.dumps(envelope, indent=2), file=sys.stdout)
            sys.exit(2)
        super().error(message)


def _format_error_envelope(exc: BaseException) -> dict:
    err_type = type(exc).__name__
    message = str(exc)
    details = {}
    if hasattr(exc, "details") and isinstance(exc.details, dict):
        details.update(exc.details)
    if isinstance(exc, ModuleNotFoundError) and exc.name:
        details["module"] = exc.name
        if exc.name.split(".")[0] in {"torch", "particlegan", "numpy"}:
            message = "training dependencies are missing; install 'hypergan[train]' in this environment"
        elif exc.name.split(".")[0] in {"starlette", "uvicorn"}:
            message = f"web/mirror serving dependencies are missing ({exc.name}); install 'hypergan[web]' in this environment"
    elif isinstance(exc, OSError):
        if getattr(exc, "filename", None):
            details["filename"] = str(exc.filename)
        if getattr(exc, "errno", None):
            details["errno"] = exc.errno
    return {
        "ok": False,
        "error": {
            "type": err_type,
            "message": message,
            "details": details,
        },
    }


def _attach_global_flags(top_parser: argparse.ArgumentParser) -> None:
    """Recursively ensure every subparser and nested subparser accepts --json and -q/--quiet."""
    def _walk(p: argparse.ArgumentParser) -> None:
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for choice_parser in action.choices.values():
                    existing = set()
                    for act in choice_parser._actions:
                        existing.update(act.option_strings)
                    if "--json" not in existing:
                        choice_parser.add_argument(
                            "--json", action="store_true", help="output results as JSON"
                        )
                    if not ({"-q", "--quiet"} & existing):
                        choice_parser.add_argument(
                            "-q", "--quiet", action="store_true",
                            help="suppress non-essential output, banners, and progress",
                        )
                    _walk(choice_parser)

    _walk(top_parser)


def _parser():
    parser = _CustomParser(
        prog="hypergan", description="Create, validate, and run reproducible GAN projects."
    )
    parser.add_argument("--version", action="version", version=f"hypergan {__version__}")
    parser.add_argument("--json", action="store_true", dest="global_json", help="output results as JSON")
    parser.add_argument("-q", "--quiet", action="store_true", dest="global_quiet",
                        help="suppress non-essential output, banners, and progress")
    parser.add_argument("--debug", action="store_true",
                        help="print the full traceback when a command fails (same as HYPERGAN_DEBUG=1)")
    # Subcommand parsers are plain: only the top level maps deprecated spellings.
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_CustomSubcommandParser)
    commands.add_parser("version", help="Print the HyperGAN version")
    recipes_cmd = commands.add_parser("recipes", help="List the packaged model recipes (JSON)")
    recipes_cmd.add_argument("--json", action="store_true", help="accepted for consistency; the list is always JSON")
    schema_cmd = commands.add_parser("schema", help="Introspect hypergan-model/1 specification and section schemas")
    schema_cmd.add_argument("--section", default=None, help="specific schema section to inspect (e.g. train, data, networks)")
    schema_cmd.add_argument("--json", action="store_true", help="output full schema JSON")
    ops_cmd = commands.add_parser("ops", help="Introspect HNDL neural network operators and signatures")
    ops_cmd.add_argument("query", nargs="?", default=None, help="search query filtering operator name, category, or summary")
    ops_cmd.add_argument("--json", action="store_true", help="output operators catalog as JSON")
    new = commands.add_parser("new", help="Create a starter project or model .toml configuration (does not start training)")
    new.add_argument("path", nargs="?", type=Path, default=None, help="destination .toml file, project directory, or dataset directory (when -o is given)")
    new.add_argument("-l", "--list", dest="list_templates", action="store_true", help="list available starter templates and examples")
    new.add_argument("-t", "--template", default=None,
                     choices=("dcgan", "tiny-transformer", "resnet", "transgan", "colorization", "paired-image", "conditional", "gaussian-grid"),
                     help="starter architecture template (default: dcgan with --dataset/--resolution, else gaussian-grid)")
    new.add_argument("-r", "--resolution", type=int, default=None,
                     choices=(32, 64, 128, 256, 512, 1024),
                     help="target image resolution (32, 64, 128, 256, 512, 1024)")
    new.add_argument("--conditional", action="store_true",
                     help="generate conditional architecture template with condition input")
    new.add_argument("-o", "--output", type=Path, default=None, help="output .toml file path")
    new.add_argument("-p", "--project", type=Path, default=None, help="initialize a full HyperGAN project directory with hypergan.toml, runs/, and configs/")
    new.add_argument("--device", default="cuda", help="training device: cuda (default), cuda:N, or explicit cpu")
    new.add_argument("--dataset", type=Path, default=None, help="directory of images to size and generate recipe for")
    new.add_argument("--json", action="store_true", help="output created project info as JSON")
    validate = commands.add_parser("validate", help="Validate a project without loading training dependencies")
    validate.add_argument("path", type=Path)
    validate.add_argument("--runtime", action="store_true",
                          help="construct the trainer in CPU/CUDA workers without drawing a batch or training (requires train extra)")
    validate.add_argument("--profile", type=Path, default=None,
                          help="execution-profile TOML file for --runtime preflight")
    validate.add_argument("--data", action="store_true",
                          help="verify dataset directory and emit data inventory manifest")
    validate.add_argument("--output", type=Path, default=None,
                          help="write the data manifest to a new file (when --data is passed)")
    validate.add_argument("-s", "--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                          help="override configuration value before validation (e.g. --set train.steps=500; VALUE null removes the key)")
    validate.add_argument("--json", action="store_true", help="output validation result as JSON")
    preflight = commands.add_parser("preflight", help="Check a configuration against an execution profile before training")
    preflight.add_argument("config", type=Path)
    preflight.add_argument("--profile", type=Path,
                           help="execution-profile TOML file; omitted uses the configured native device")
    preflight.add_argument("--runtime", action="store_true",
                           help="also construct the recipe in bounded CPU/CUDA workers (requires train extra)")
    preflight.add_argument("--json", action="store_true", help="output preflight check as JSON")
    data_check = commands.add_parser("data-check", help="Verify a configuration's image dataset and write its inventory manifest")
    data_check.add_argument("config", type=Path)
    data_check.add_argument("--output", type=Path, help="write the data manifest to a new file")
    download_data = commands.add_parser(
        "download-data",
        help="Opt-in acquisition, checksum verification, and manifest preparation for qualified datasets",
    )
    download_data.add_argument("dataset", nargs="?", default="cifar10", help="qualified dataset identifier (default: cifar10)")
    download_data.add_argument("-o", "--output", type=Path, default=None, help="destination directory for extracted dataset and dataset-manifest.json")
    download_data.add_argument("--cache-dir", type=Path, default=None, help="archive download cache directory (default: <output>/.cache)")
    download_data.add_argument("--info", action="store_true", help="show source URL, version, expected bytes, checksums, and usage notice without downloading")
    download_data.add_argument("--list", dest="list_datasets", action="store_true", help="list qualified datasets available for download")
    download_data.add_argument("--verify-only", action="store_true", help="verify existing archive/extracted files without downloading")
    download_data.add_argument("--source-archive", type=Path, default=None, help="verify and extract an already-downloaded local archive file")
    download_data.add_argument("--url", default=None, help="override download URL (archive must still pass pinned size and SHA256 verification)")
    download_data.add_argument("--timeout", type=_positive_seconds, default=60.0, help="network timeout in seconds (default: 60)")
    download_data.add_argument("--json", action="store_true", help="output result as JSON")
    inspect = commands.add_parser("inspect", help="Inspect raw run manifest JSON")
    inspect.add_argument("path", nargs="?", type=Path, default=None, help="run directory, slug, short ID, or manifest path")
    inspect.add_argument("--json", action="store_true", help="output manifest JSON")
    ps_cmd = commands.add_parser("ps", help="List active training runs, GPU VRAM, and queued jobs (or -a for all runs)")
    ps_cmd.add_argument("-a", "--all", dest="all_runs", action="store_true", help="show all runs (default shows only active runs)")
    ps_cmd.add_argument("-q", "--quiet", action="store_true", help="only display short run IDs")
    ps_cmd.add_argument("--json", action="store_true", help="output structured JSON")
    status_cmd = commands.add_parser("status", help="Show a concise, human-friendly status summary of a run")
    status_cmd.add_argument("run_dir", nargs="?", type=Path, default=None, help=f"{_RUN_TARGET} (default: active or latest run)")
    status_cmd.add_argument("--json", action="store_true", help="output structured status as JSON")
    logs_cmd = commands.add_parser("logs", help="View or follow (-f) live formatted training logs for a run")
    logs_cmd.add_argument("run_dir", nargs="?", type=str, default=None, help=f"{_RUN_TARGET} (default: active or latest run)")
    logs_cmd.add_argument("-f", "--follow", action="store_true", help="follow live log output (Ctrl+C detaches without stopping training)")
    logs_cmd.add_argument("-n", "--tail", type=_positive_int, default=50, help="number of recent log lines to show (default: 50)")
    logs_cmd.add_argument("--json", action="store_true", help="output raw JSON lines")
    stop_cmd = commands.add_parser("stop", help="Gracefully stop an active training run (saves checkpoint and halts)")
    stop_cmd.add_argument("run_dir", nargs="?", type=Path, default=None, help=f"active run: {_RUN_TARGET} (default: active run)")
    stop_cmd.add_argument("--all", action="store_true", help="gracefully stop all active training runs")
    stop_cmd.add_argument("--timeout", type=_positive_seconds, default=15.0, help="seconds to wait for graceful checkpoint shutdown (default: 15)")
    stop_cmd.add_argument("--json", action="store_true", help="output structured JSON")
    tag_cmd = commands.add_parser("tag", help="Rename or tag a training run in its manifest and global registry")
    tag_cmd.add_argument("run_dir", type=Path, help=_RUN_TARGET)
    tag_cmd.add_argument("name", help="new name or tag for the run")
    tag_cmd.add_argument("--json", action="store_true", help="output structured JSON")
    rm_cmd = commands.add_parser("rm", help="Remove a training run directory and its registry entry")
    rm_cmd.add_argument("run_dir", type=Path, help=f"run to remove: {_RUN_TARGET}")
    rm_cmd.add_argument("-f", "--force", action="store_true", help="force removal (stops run first if active)")
    rm_cmd.add_argument("--json", action="store_true", help="output structured JSON")
    runs = commands.add_parser("runs", help="Inspect, compare and maintain experiment runs")
    runs.add_argument("--sort", choices=("fid", "best", "step", "updated", "name"), default="updated", help="sort order")
    runs.add_argument("--status", choices=("running", "stopped", "completed", "failed"), default=None, help="filter by status")
    runs.add_argument("--json", action="store_true", default=False, help="output runs table as JSON array")
    runs_subs = runs.add_subparsers(dest="runs_command", required=False, parser_class=_CustomSubcommandParser)
    runs_ls = runs_subs.add_parser("ls", help="List runs under root directory")
    runs_ls.add_argument("root", nargs="?", type=Path, default=None, help="runs root directory")
    runs_ls.add_argument("--sort", choices=("fid", "best", "step", "updated", "name"), default="updated", help="sort order")
    runs_ls.add_argument("--status", choices=("running", "stopped", "completed", "failed"), default=None, help="filter by status")
    runs_ls.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output runs table as JSON array")
    runs_prune = runs_subs.add_parser(
        "prune", help="Preview cleanup of older runs while keeping event history and the latest checkpoint",
        description="Keep the newest qualifying and most advanced runs in each root. "
                    "Other idle runs keep their latest verified recovery point, models and logs.",
        allow_abbrev=False,
    )
    runs_prune.add_argument("roots", type=Path, nargs="+", help="one or more directories of runs, one per project")
    runs_prune.add_argument("--min-steps", type=_positive_int, default=1,
                            help="minimum actual progress for the newest protected run per root (default 1)")
    runs_prune.add_argument("--keep", action="append", default=[], type=Path, metavar="RUN_DIR",
                            help="also leave this exact run directory untouched (repeatable)")
    runs_prune.add_argument("--views", action="store_true",
                            help="also prune built-in metric caches after replaying the original events")
    prune_mode = runs_prune.add_mutually_exclusive_group()
    prune_mode.add_argument("--dry-run", action="store_true", help="preview without deleting files (default)")
    prune_mode.add_argument("--apply", action="store_true", help="execute the cleanup after verification")
    runs_prune.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output per-run decisions as JSON")
    runs_compare = runs_subs.add_parser("compare", help="Compare multiple runs side-by-side")
    runs_compare.add_argument("runs", nargs="+", type=Path, help="two or more run directories, slugs, or IDs")
    runs_compare.add_argument("--metric", default="loss/g_total", help="metric name to compare (default: loss/g_total, or e.g. fid50k_train, loss_g)")
    runs_compare.add_argument("--at", default="latest", help="steps to compare at (default: latest, or e.g. 50k,100k,best,latest)")
    runs_compare.add_argument("--csv", action="store_true", help="export comparison as CSV")
    runs_compare.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output comparison as JSON")

    compare_cmd = commands.add_parser("compare", help="Compare multiple runs side-by-side (alias for runs compare)")
    compare_cmd.add_argument("runs", nargs="+", type=Path, help="two or more run directories, slugs, or IDs")
    compare_cmd.add_argument("--metric", default="loss/g_total", help="metric name to compare (default: loss/g_total, or e.g. fid50k_train, loss_g)")
    compare_cmd.add_argument("--at", default="latest", help="steps to compare at (default: latest, or e.g. 50k,100k,best,latest)")
    compare_cmd.add_argument("--csv", action="store_true", help="export comparison as CSV")
    compare_cmd.add_argument("--json", action="store_true", default=False, help="output comparison as JSON")

    diff_cmd = commands.add_parser("diff", help="Compare two recipes, runs, or checkpoints")
    diff_cmd.add_argument("target_a", type=str, help="first recipe TOML, run directory/slug/tag, or checkpoint")
    diff_cmd.add_argument("target_b", nargs="?", default=None, type=str, help="second recipe TOML, run directory/slug/tag, or checkpoint (optional when -s/--set is passed)")
    diff_cmd.add_argument("-s", "--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                          help="override configuration value on the target before comparing (VALUE null removes the key)")
    diff_cmd.add_argument("--json", action="store_true", help="output diff as JSON")

    explain_cmd = commands.add_parser("explain", help="Explain each network's role, inputs, optimizer group, and gradient sources")
    explain_cmd.add_argument("path", nargs="?", type=Path, default=None, help="model .toml, project directory, or run directory/slug/tag")
    explain_cmd.add_argument("-s", "--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                             help="override configuration value before explaining (e.g. --set train.lr=0.0005; VALUE null removes the key)")
    explain_cmd.add_argument("--json", action="store_true", help="output explanation as JSON")

    doctor_cmd = commands.add_parser("doctor", help="Inspect Python, PyTorch, CUDA devices, workspace, and runner health")
    doctor_cmd.add_argument("--json", action="store_true", help="output diagnostic report as JSON")

    report_cmd = commands.add_parser("report", help="Generate Markdown or JSON summary table of run metrics and artifacts")
    report_cmd.add_argument("runs", nargs="*", default=[], help="run directories, slugs, or tags (default: all registered runs)")
    report_cmd.add_argument("--json", action="store_true", help="output report as JSON")

    gc_cmd = commands.add_parser("gc", help="Clean rebuildable views and compact events in finished runs")
    gc_cmd.add_argument("run_dir", nargs="?", type=Path, default=None, help=f"run to clean: {_RUN_TARGET}")
    gc_cmd.add_argument("--all", action="store_true", help="clean all runs in workspace runs root")
    gc_cmd.add_argument("--dry-run", action="store_true", help="calculate reclaimable space without modifying files")
    gc_mode = gc_cmd.add_mutually_exclusive_group()
    gc_mode.add_argument("--stride", type=_positive_int, default=None,
                         help="fixed compaction stride for routine train events (overrides smart thinning)")
    gc_mode.add_argument("--max-events", type=_positive_int, default=None,
                         help="target train event budget for smart power-of-2 thinning (default: 2000)")
    gc_cmd.add_argument("--json", action="store_true", help="output cleanup statistics as JSON")
    model = commands.add_parser("model", help="Describe a run's formulation, losses, optimizers and networks")
    model.add_argument("path", nargs="?", type=Path, default=None, help="run directory, slug, short ID, manifest.json or project .toml")
    model.add_argument("--networks", action="store_true",
                       help="also build each component on the meta device for per-layer detail (loads torch)")
    model.add_argument("--write", action="store_true",
                       help="record the per-layer detail as RUN/model.json for the viewer (implies --networks)")
    model.add_argument("--json", action="store_true", help="output model description JSON")
    events = commands.add_parser("events", help="Page through a run's recorded events as JSON")
    events.add_argument("run_dir", nargs="?", type=Path, default=None)
    events.add_argument("--cursor", help="opaque cursor returned by the previous page")
    events.add_argument("--limit", type=_positive_int, default=100)
    events.add_argument("--max-bytes", type=_positive_int, default=1048576)
    events.add_argument("--json", action="store_true", help="output events as JSON")
    metrics = commands.add_parser("metrics", help="Show a run's published metrics catalog")
    metrics.add_argument("run_dir", nargs="?", type=Path, default=None)
    metrics.add_argument("--revision", help="historical catalog SHA256 (default: active catalog)")
    metrics.add_argument("--json", action="store_true", help="output metrics catalog as JSON")
    project = commands.add_parser("project", help="Project a run's completed events into metric views")
    project.add_argument("run_dir", nargs="?", type=Path, default=None)
    project.add_argument("--map-spec", type=Path, help="JSON MapSpec; default selects published scalar metrics")
    project.add_argument("--follow", action="store_true", help="continue projecting newly completed events")
    project.add_argument("--limit", type=_positive_int, default=100, help="documents per bounded work page")
    project.add_argument("--json", action="store_true", help="output projection as JSON")
    contributions = commands.add_parser("contributions", help="Page through a run's projected metric contributions")
    contributions.add_argument("run_dir", nargs="?", type=Path, default=None)
    contributions.add_argument("--map-revision", help="map SHA256 (default: built-in scalar map)")
    contributions.add_argument("--cursor", help="last applied projection cursor")
    contributions.add_argument("--limit", type=_positive_int, default=100)
    contributions.add_argument("--max-bytes", type=_positive_int, default=1048576)
    serve = commands.add_parser("serve")
    serve.add_argument("run_dir", nargs="?", type=Path, default=None)
    from .ports import DEFAULT_VIEWER_PORT
    serve.add_argument("--port", "--server-port", dest="port", type=_port_number,
                       help=f"listen port (default: {DEFAULT_VIEWER_PORT}; an occupied port is an "
                            "error, never a search; 0 selects any free port)")
    serve.add_argument("-b", "--bind", "--host", "--server-host", dest="host", default="127.0.0.1",
                       help="listen address (default: 127.0.0.1; e.g. -b 0.0.0.0)")
    serve.add_argument("--auth", choices=("none", "token"), default="none", help="authentication mode (default: none)")
    serve.add_argument("--public-origin", type=_public_origin, metavar="URL",
                       help="absolute origin of a TLS proxy in front of the viewer, "
                            "e.g. https://machine.tailnet.ts.net (scheme, host and optional port only)")
    serve.add_argument("--session-file", type=Path, help="new private credential file outside the run")
    serve_browser = serve.add_mutually_exclusive_group()
    serve_browser.add_argument("--open", action="store_true", help="open the local viewer in a browser")
    serve_browser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    serve.add_argument("--dev", "--viewer-dev", dest="dev", action="store_true",
                       help="serve browser assets fresh from this checkout (same as HYPERGAN_VIEWER_DEV=1)")
    from .ports import DEFAULT_VIEWER_PORT
    view = commands.add_parser("view", help="Start, inspect, or stop the root dashboard for a runs directory")
    view.add_argument("root", nargs="?", type=Path, default=None,
                      help="runs root directory (default: workspace runs_root or current directory)")
    view_mode = view.add_mutually_exclusive_group()
    view_mode.add_argument("--status", action="store_true", help="report dashboard status, URL, version, and PID")
    view_mode.add_argument("--stop", action="store_true", help="cleanly stop the running dashboard")
    view.add_argument("--port", "--server-port", dest="port", type=_port_number, default=DEFAULT_VIEWER_PORT, help="port to bind (default: 8765)")
    view.add_argument("-b", "--bind", "--host", "--server-host", dest="host", default="127.0.0.1",
                      help="listen address (default: 127.0.0.1; e.g. -b 0.0.0.0)")
    view.add_argument("--auth", choices=("none", "token"), default="none", help="authentication mode (default: none)")
    view_browser = view.add_mutually_exclusive_group()
    view_browser.add_argument("--open", action="store_true", help="open the local viewer in a browser")
    view_browser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    view.add_argument("--dev", "--viewer-dev", dest="dev", action="store_true",
                      help="serve browser assets fresh from this checkout (same as HYPERGAN_VIEWER_DEV=1)")
    view.add_argument("--public-origin", type=_public_origin, metavar="URL",
                      help="absolute origin of a TLS proxy in front of the viewer")
    from .mirror.protocol import (
        CHECKPOINT_POLICIES as _MIRROR_CHECKPOINT_POLICIES,
        DEFAULT_LEASE_SECONDS as _MIRROR_DEFAULT_LEASE_SECONDS,
        DEFAULT_MIRROR_PORT,
        VALID_AUTH_MODES as _MIRROR_AUTH_MODES,
    )
    mirror_cmd = commands.add_parser(
        "mirror",
        help="Start a live remote run mirror server (or follow an upstream mirror via --from)",
    )
    mirror_cmd.add_argument(
        "root",
        nargs="?",
        default="runs",
        metavar="ROOT",
        help="local runs root directory for mirrored runs (default: runs)",
    )
    mirror_cmd.add_argument(
        "-b", "--host",
        dest="host",
        default="127.0.0.1",
        help="listen address for the mirror server (default: 127.0.0.1; e.g. -b 0.0.0.0)",
    )
    mirror_cmd.add_argument(
        "-p", "--port",
        dest="port",
        type=_port_number,
        default=DEFAULT_MIRROR_PORT,
        help=f"mirror server port (default: {DEFAULT_MIRROR_PORT})",
    )
    mirror_cmd.add_argument(
        "--auth",
        choices=_MIRROR_AUTH_MODES,
        default="token",
        help="mirror API authentication mode (default: token; --auth none is refused on non-loopback binds)",
    )
    mirror_cmd.add_argument(
        "--token",
        dest="_rejected_mirror_token",
        action=_RejectRawMirrorTokenAction,
        flag_name="--token",
        file_flag="--token-file",
    )
    mirror_cmd.add_argument(
        "--token-file",
        dest="token_file",
        default=None,
        metavar="PATH",
        help="read bearer token from file instead of HYPERGAN_MIRROR_TOKEN env var (auto-generated if omitted under --auth token)",
    )
    mirror_cmd.add_argument(
        "--view",
        action="store_true",
        default=False,
        help="co-launch the local Web Observatory alongside the mirror server",
    )
    mirror_cmd.add_argument(
        "--view-host",
        dest="view_host",
        default="127.0.0.1",
        help="listen address for the co-launched Web Observatory (default: 127.0.0.1)",
    )
    mirror_cmd.add_argument(
        "--view-port",
        dest="view_port",
        type=_port_number,
        default=DEFAULT_VIEWER_PORT,
        help=f"listen port for the co-launched Web Observatory (default: {DEFAULT_VIEWER_PORT})",
    )
    mirror_cmd.add_argument(
        "--view-auth",
        dest="view_auth",
        choices=_MIRROR_AUTH_MODES,
        default=None,
        help="authentication mode for the co-launched Web Observatory (none or token)",
    )
    mirror_cmd.add_argument(
        "--public-origin",
        dest="public_origin",
        type=_public_origin,
        default=None,
        metavar="URL",
        help="absolute origin of a TLS proxy in front of the co-launched Web Observatory",
    )
    mirror_cmd.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        default=False,
        help="open the co-launched Web Observatory in a browser (used with --view)",
    )
    mirror_cmd.add_argument(
        "--from",
        dest="source_url",
        default=None,
        metavar="URL",
        help="upstream mirror base URL to pull/follow in 3-tier mode (e.g. https://mirror.example.com)",
    )
    mirror_cmd.add_argument(
        "--runs",
        dest="runs",
        action="append",
        default=[],
        metavar="RUN_ID[,...]",
        help="comma-separated or repeatable run ID filter when following an upstream mirror via --from",
    )
    mirror_cmd.add_argument(
        "--checkpoints",
        dest="checkpoints",
        choices=_MIRROR_CHECKPOINT_POLICIES,
        default="latest",
        help="checkpoint pull policy when following an upstream mirror via --from (default: latest)",
    )
    mirror_cmd.add_argument(
        "--lease-seconds",
        dest="lease_seconds",
        type=_positive_seconds,
        default=_MIRROR_DEFAULT_LEASE_SECONDS,
        metavar="SECONDS",
        help=f"liveness lease duration before a silent remote Master is marked disconnected (default: {_MIRROR_DEFAULT_LEASE_SECONDS:g})",
    )
    mirror_cmd.add_argument(
        "--max-upload-gb",
        dest="max_upload_gb",
        type=_positive_float,
        default=None,
        metavar="GB",
        help="maximum per-artifact upload size in GiB (optional)",
    )
    mirror_cmd.add_argument(
        "--ca-cert",
        dest="ca_cert",
        default=None,
        metavar="PATH",
        help="custom PEM CA certificate bundle for HTTPS verification when using --from",
    )
    mirror_cmd.add_argument(
        "--no-project",
        dest="no_project",
        action="store_true",
        default=False,
        help="disable automatic FoldLiteDB metric projection for mirrored runs",
    )
    mirror_cmd.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit machine-readable JSON startup output",
    )
    server_status = commands.add_parser("server-status")
    server_status.add_argument("run_dir", nargs="?", type=Path, default=None)
    stop_server = commands.add_parser("stop-server")
    stop_server.add_argument("run_dir", type=Path, nargs="?", default=None, help="run or root directory to stop")
    stop_server.add_argument("--all", action="store_true", help="safely kill all legacy leaked viewers and projectors across the host")
    from .evaluation_cli import add_evaluate_parser
    add_evaluate_parser(commands)
    checkpoint = commands.add_parser("checkpoint", help="Request or inspect an on-demand checkpoint for an active run")
    checkpoint.add_argument("run_dir", nargs="?", type=Path, default=None, help=f"{_RUN_TARGET} (default: active run)")
    operation = checkpoint.add_mutually_exclusive_group()
    operation.add_argument("--request-id", help="reuse this ID to retry the same request safely")
    operation.add_argument("--status", metavar="REQUEST_ID", help="read a request receipt without submitting")
    checkpoint.add_argument("--attempt-id", help="target this attempt (default: current manifest attempt)")
    checkpoints = commands.add_parser("checkpoints", help="Manage a run's saved checkpoints (prune)")
    checkpoints_subs = checkpoints.add_subparsers(dest="checkpoints_command", required=True, parser_class=_CustomSubcommandParser)
    prune = checkpoints_subs.add_parser("prune", help="Prune obsolete checkpoints under the retention policy")
    prune.add_argument("run_dir", nargs="?", type=Path, default=None, help=_RUN_TARGET)
    prune.add_argument("--all", action="store_true", help="prune all idle runs in workspace runs root or given directory")
    prune.add_argument("--max-gb", type=_non_negative_float, default=None,
                       help="override per-run checkpoint disk budget in GiB (0 disables)")
    prune.add_argument("--dry-run", action="store_true", help="evaluate retention without deleting any files")
    prune.add_argument("--json", action="store_true", help="output prune results as JSON")
    build_cmd = commands.add_parser("build", help="Compile and verify portable edge-compute artifacts from a trained run or bundle")
    build_cmd.add_argument("run_dir", nargs="?", type=Path, default=None, help="run directory, slug, short ID, tag, or standalone .pt bundle path")
    build_cmd.add_argument("--checkpoint", default="latest", help="target checkpoint: best, latest, step number, or path")
    build_cmd.add_argument("-t", "--target", dest="targets", action="append", default=None,
                           help="build target(s), repeatable or comma-separated: bundle, onnx, safetensors, pt, pt2, web, unity, unreal, godot (default: bundle)")
    build_cmd.add_argument("-o", "--output", type=Path, default=None,
                           help="output directory (default: dist/<slug>/) or file path for single-file targets")
    build_cmd.add_argument("--precision", choices=["auto", "fp16", "fp32"], default=None,
                           help="weight and compute precision (auto: fp16 for edge targets bundle/onnx/web/unity/unreal/godot, fp32 for pt/safetensors/pt2)")
    build_cmd.add_argument("--keep-sensitive-fp32", action=argparse.BooleanOptionalAction, default=None,
                           help="keep RGB/palette heads, luminance lock, norms, softmax, and overflow-flagged nodes in FP32 (default: true)")
    build_cmd.add_argument("--opset", type=int, default=None, help="ONNX opset version (18-25; default: 20)")
    build_cmd.add_argument("--batch", choices=["auto", "dynamic", "static:1"], default=None,
                           help="batch dimension contract: auto (static:1 for web/unity/unreal/godot, dynamic otherwise), dynamic, or static:1")
    build_cmd.add_argument("--bake-prior", choices=["sidecar", "inline", "both", "none"], default=None,
                           help="particle prior packaging mode (default: sidecar; auto-skipped for fresh_gaussian/gaussian)")
    build_cmd.add_argument("--output-adapter", choices=["none", "rgb01", "rgba01", "rgba_u8"], default=None,
                           help="optional in-graph output pixel conversion epilogue (default: none)")
    build_cmd.add_argument("--layout", choices=["nchw", "nhwc"], default=None,
                           help="output tensor memory layout for 4D image generators (default: nchw)")
    build_cmd.add_argument("--conditioner", choices=["manifest", "prompt-bank", "remote-endpoint"], default=None,
                           help="conditioner artifact mode (default: manifest)")
    build_cmd.add_argument("--prompt-bank", type=Path, default=None,
                           help="pre-encoded prompt bank (.json or .safetensors) for text-conditioned builds")
    build_cmd.add_argument("--remote-endpoint", default=None,
                           help="HTTPS endpoint URL recorded in conditioner/spec.json for remote conditioning")
    build_cmd.add_argument("--include-preprocessor", action="store_true", default=None,
                           help="keep parameter-free auxiliary preprocessors (such as colorization luma) inside the compiled graph")
    build_cmd.add_argument("--verify", choices=["full", "smoke", "none"], default=None,
                           help="build-time ONNX Runtime verification mode (default: full)")
    build_cmd.add_argument("--max-size-mb", type=float, default=None, help="fail build if artifact exceeds this size in MiB")
    build_cmd.add_argument("--max-latency-ms", type=float, default=None, help="fail build if ORT p50 latency exceeds this budget in ms")
    build_cmd.add_argument("--min-psnr", type=float, default=None, help="minimum PSNR (dB) gate against FP32 eager reference")
    build_cmd.add_argument("--min-ssim", type=float, default=None, help="minimum SSIM gate against FP32 eager reference")
    build_cmd.add_argument("--max-abs-err", type=float, default=None, help="maximum absolute error gate against FP32 eager reference")
    build_cmd.add_argument("--max-luma-err", type=float, default=None, help="maximum BT.601 luminance-lock error gate for colorization models")
    build_cmd.add_argument("--unroll-loops", action=argparse.BooleanOptionalAction, default=None,
                           help="statically unroll fixed-step HNDL loops during export preparation (default: true)")
    build_cmd.add_argument("--moe-lowering", choices=["auto", "dense", "padded"], default=None,
                           help="HNDL Mixture-of-Experts static dispatch mode (default: auto -> dense)")
    build_cmd.add_argument("--window-2d-mode", choices=["local", "unfold", "dense"], default=None,
                           help="HNDL 2D windowed attention lowering mode (default: local; accepts unfold alias)")
    build_cmd.add_argument("--external-data-threshold-mb", type=int, default=None,
                           help="size threshold in MiB above which ONNX weights split into sibling .onnx_data (default: 512)")
    build_cmd.add_argument("--ort-web-dir", type=Path, default=None,
                           help="optional local directory containing vendored onnxruntime-web assets for offline web builds")
    build_cmd.add_argument("--include-example-inputs", action="store_true", default=False,
                           help="retain raw training tensors in example_inputs instead of privacy-stripped shape specs")
    build_cmd.add_argument("-d", "--device", default="cpu", help="device for baking/tracing build (default: cpu)")
    build_cmd.add_argument("--force", action="store_true", default=False, help="overwrite an existing non-empty build output directory")
    build_cmd.add_argument("--json", action="store_true", help="output structured build result as JSON")
    convert = commands.add_parser("convert", help="Convert a legacy recipe TOML into a model file")
    convert.add_argument("recipe", type=Path, help="path to legacy recipe TOML")
    convert.add_argument("--output", type=Path, required=True, help="output model.toml destination")
    def _add_train_and_resume_arguments(p, *, is_resume=False):
        if is_resume:
            p.add_argument("run_dir", nargs="?", type=Path, default=None, help="existing run directory, slug, short ID, or name to resume")
            p.add_argument("--run-dir", type=Path, required=False, default=None, help="explicit run directory override")
            p.add_argument("--config", type=Path, default=None, help="verify exact compatibility with this configuration")
        else:
            p.add_argument("config", nargs="?", type=Path, default=None, help="configuration file or existing run directory/slug/ID to resume")
            p.add_argument("-n", "--name", default=None, help="custom experiment name / slug for the run")
            p.add_argument("--run-dir", type=Path, required=False, default=None, help="new run directory, or an existing run to resume")
            p.add_argument("--config", dest="config_opt", type=Path, default=None, help="explicit configuration file override")
            p.add_argument("--init-from", dest="init_from", default=None,
                           help="warm-start weights from a prior run (path/slug/name, optional :STEP/:best/:latest), checkpoint dir, or exported model.pt")
            p.add_argument("--init-checkpoint", dest="init_checkpoint", default=None,
                           help="checkpoint selector for --init-from (latest, best, step number, or path)")
            p.add_argument("--init-optimizers", dest="init_optimizers",
                           choices=("auto", "matched", "unchanged", "none"), default="auto",
                           help="optimizer state transfer policy for --init-from (default: auto)")
            p.add_argument("--init-ema", dest="init_ema",
                           choices=("checkpoint", "live"), default="checkpoint",
                           help="EMA weight initialization policy for --init-from (default: checkpoint)")
            p.add_argument("--init-strict-ambiguous", dest="init_strict_ambiguous",
                           action="store_true", default=False,
                           help="fail if HNDL structural weight matching encounters ambiguous layer matches")
        p.add_argument("-d", "--devices", default=None,
                       help="device(s) to train on: 0, 0,1, gpu0,gpu1, auto, cpu")
        p.add_argument("--checkpoint", default=None, help="target checkpoint: best, latest, step number, or path")
        p.add_argument("--steps", type=_positive_int, help="total target steps; may increase on resume when lr_floor=1 (constant learning rate)")
        p.add_argument("-s", "--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                       help="override configuration value (e.g. --set train.device=cuda:1 or --set losses.reconstruction.weight=0.5; "
                            "VALUE null removes the key)")
        p.add_argument("--nodes", type=_positive_int, default=None,
                       help="number of distributed cluster nodes (default: 1, or auto-detected from cluster env)")
        p.add_argument("--node-rank", type=_non_negative_int, default=None,
                       help="rank index of this node from 0 to nodes-1 (default: 0, or auto-detected from cluster env)")
        p.add_argument("--rendezvous", default=None,
                       help="distributed rendezvous URI (e.g. tcp://<master_host>:<port>, or auto-detected)")
        p.add_argument("--strategy", choices=("gradient_allreduce", "pseudo_gradient", "parameter_average"), default=None,
                       help="distributed aggregation strategy (default: gradient_allreduce)")
        p.add_argument("--sync-every", type=_positive_int, default=None,
                       help="cadence in steps for replica synchronization in local-SGD strategies (default: 1)")
        p.add_argument("--allow-dependency-change", action="store_true", default=False,
                       help="allow resuming a checkpoint after an external dependency (e.g. particlegan) changed; records a warning in the run manifest")
        p.add_argument("--experimental", action="store_true", default=False,
                       help=argparse.SUPPRESS)
        _run_options(p)
        _add_mirror_options(p)
        _add_federated_options(p)

    train = commands.add_parser("train", help="Create a run or resume its latest checkpoint with the same configuration")
    _add_train_and_resume_arguments(train, is_resume=False)

    resume = commands.add_parser("resume", help="Continue a complete training checkpoint on its recorded device")
    _add_train_and_resume_arguments(resume, is_resume=True)

    from .config import VALID_TRAINING_PRECISIONS
    from .federated.config import WIRE_COMPRESSIONS as _JOIN_WIRE_COMPRESSIONS

    join_cmd = commands.add_parser(
        "join",
        help="Join a federated swarm as a worker by fetching the Master contract over TCP/TLS/QUIC",
    )
    join_cmd.add_argument(
        "master_uri",
        metavar="MASTER_URI",
        help="master coordinator URI: tcp://HOST:PORT, tls://HOST:PORT[?pin=sha256:<64hex>], or quic://HOST:PORT[?pin=sha256:<64hex>]",
    )
    join_cmd.add_argument(
        "--run-dir", type=Path, default=None,
        help="local worker run directory for receipts (default: auto-generated runs/worker-<short>)",
    )
    join_cmd.add_argument(
        "-d", "--devices", default=None,
        help="GPU device(s) for single-device or replicated worker island (e.g. '0', '0,1', 'cpu')",
    )
    join_cmd.add_argument(
        "--strategy",
        choices=("gradient_allreduce", "parameter_average", "pseudo_gradient"),
        default=None,
        help="intra-island aggregation strategy for multi-GPU replicated worker islands (default: gradient_allreduce)",
    )
    join_cmd.add_argument(
        "--island-sync-every",
        type=_positive_int,
        default=None,
        metavar="K",
        help="intra-island sync cadence in steps for local-SGD strategies (parameter_average/pseudo_gradient; default: 8)",
    )
    join_cmd.add_argument(
        "--device", default=None,
        help="explicit execution device override (e.g. cpu, cuda, cuda:0)",
    )
    join_cmd.add_argument(
        "--batch-size", type=_positive_int, default=None, metavar="N",
        help="worker-local batch size override for heterogeneous GPU VRAM",
    )
    join_cmd.add_argument(
        "--precision", choices=VALID_TRAINING_PRECISIONS, default=None,
        help="worker-local training precision override (float32 or bf16_channels_last)",
    )
    join_cmd.add_argument(
        "--data-root", type=Path, default=None, metavar="PATH",
        help="local dataset directory path overriding Master's data.args.root",
    )
    join_cmd.add_argument(
        "--label", default=None, metavar="LABEL",
        help="human-readable worker label shown in Master logs and Swarm Observatory",
    )
    join_cmd.add_argument(
        "--pin", "--fed-tls-pin", dest="tls_pin", default=None, metavar="sha256:HEX",
        help="expected master TLS certificate DER SHA-256 pin ('sha256:<64hex>')",
    )
    join_cmd.add_argument(
        "--token", "--fed-token", dest="token", default=None, metavar="TOKEN",
        help="bearer token for master auth (prefer HYPERGAN_FED_TOKEN env var to keep secrets out of argv)",
    )
    join_cmd.add_argument(
        "--max-round-seconds", type=_non_negative_float, default=None, metavar="SECONDS",
        help="wall-clock cap per local worker round in seconds; 0 disables (default: master policy)",
    )
    join_cmd.add_argument(
        "--sync-every", type=_positive_int, default=None, metavar="STEPS",
        help="local step cap per worker sync round (default: master policy)",
    )
    join_cmd.add_argument(
        "--heartbeat", type=_positive_seconds, default=None, metavar="SECONDS",
        help="heartbeat interval in seconds (> 0; default: master policy)",
    )
    join_cmd.add_argument(
        "--reconnect-max", type=_non_negative_float, default=None, metavar="SECONDS",
        help="maximum seconds to retry transient disconnects before exiting; 0 disables (default: 600.0)",
    )
    join_cmd.add_argument(
        "--async-sync", action=argparse.BooleanOptionalAction, default=None,
        help="enable or disable zero-stall async sync overlap with reverse-merge (default: master policy)",
    )
    join_cmd.add_argument(
        "--reverse-merge-alpha", type=_unit_float, default=None, metavar="ALPHA",
        help="reverse-merge carry-over weight in [0.0, 1.0] for async overlap (default: master policy)",
    )
    join_cmd.add_argument(
        "--max-overlap-steps", type=_non_negative_int, default=None, metavar="STEPS",
        help="max local GPU steps allowed while an async sync is in flight (default: master policy)",
    )
    join_cmd.add_argument(
        "--wire-compression", choices=_JOIN_WIRE_COMPRESSIONS, default=None,
        help="lossless wire payload compression codec (default: master policy)",
    )
    join_cmd.add_argument(
        "--quic-streams", type=_quic_streams_int, default=None, metavar="N",
        help="number of parallel QUIC data streams per transfer in [1, 16] (default: 4)",
    )
    join_cmd.add_argument(
        "--quic-fallback", action=argparse.BooleanOptionalAction, default=None,
        help="allow quic:// fallback to tls:// TCP if UDP is blocked (default: on)",
    )
    join_cmd.add_argument(
        "--max-seconds", type=_positive_seconds, default=None, metavar="SECONDS",
        help="stop worker cleanly after this wall-time budget",
    )
    join_cmd.add_argument(
        "--stop-after-steps", type=_positive_int, default=None, metavar="STEPS",
        help="stop worker cleanly after this many local training steps",
    )
    join_cmd.add_argument(
        "--trust-remote-config", action="store_true", default=False,
        help="allow arbitrary custom module:object factories in Master's fetched contract (disabled by default)",
    )
    join_cmd.add_argument(
        "--json", action="store_true", default=False,
        help="output worker receipt as JSON",
    )
    sample = commands.add_parser("sample", help="Sample a saved reference model (requires the train extra)")
    sample.add_argument("run_dir", nargs="?", type=str, default=None, help="run directory, slug, short ID, name, or standalone .pt bundle file (default: active or latest run)")
    sample.add_argument("--count", type=_positive_int, default=16, help="number of samples to generate (default: 16)")
    sample.add_argument("--seed", type=int, default=None, help="random seed for sampling (default: [sampling].seed in config, or 42)")
    sample.add_argument("--output", type=Path, default=None, help="output file path for samples (e.g. sample.png or sample.json)")
    sample.add_argument("-d", "--device", default=None, help="device for inference (e.g. cpu, cuda)")
    sample.add_argument("--output-dir", type=Path, default=None, help="directory for batch sample PNG outputs")
    sample.add_argument("-i", "--input", dest="inputs", action="append", default=[], metavar="PATH_OR_KEY=PATH", help="conditioning input image file path or KEY=PATH binding for conditional models")
    sample.add_argument("--sampler", help="sampler name declared in [samplers], or module:function import path")
    sample.add_argument("--checkpoint", default=None, help="target checkpoint: best, latest, step number, or path")
    sample.add_argument("--json", action="store_true", help="output sample info as JSON")

    queue_cmd = commands.add_parser("queue", help="Multi-GPU job queue scheduler, runner daemon, and service generator")
    queue_cmd.add_argument("--json", action="store_true", default=False, help="output JSON format")
    queue_cmd.add_argument("--queue-file", type=Path, default=None, help="override queue file destination")
    queue_subs = queue_cmd.add_subparsers(dest="queue_command", required=False, parser_class=_CustomSubcommandParser)

    q_add = queue_subs.add_parser("add", help="Enqueue a training experiment or wait directive")
    q_add.add_argument("model_file", type=Path, help="path to experiment model TOML (or run directory if --wait)")
    q_add.add_argument("-d", "--devices", default=None, help="target devices (e.g. gpu0, gpu0,gpu1, 0, 0,1)")
    q_add.add_argument("--run-dir", type=Path, default=None, help="explicit run directory")
    q_add.add_argument("-n", "--name", default=None, help="optional custom job name")
    q_add.add_argument("--steps", type=_positive_int, default=None, help="override total training steps")
    q_add.add_argument("-s", "--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                       help="override configuration value (e.g. --set train.steps=1000)")
    q_add.add_argument("--no-web", "--no-server", dest="no_web", action="store_true", default=False,
                       help="train jobs without web server / dashboard")
    q_add.add_argument("--wait", action="store_true", help="wait for target run directory to complete before proceeding")
    q_add.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output JSON format")
    q_add.add_argument("--queue-file", type=Path, default=argparse.SUPPRESS, help="override queue file destination")

    q_ls = queue_subs.add_parser("ls", help="List jobs from the queue")
    q_ls.add_argument("--status", choices=("queued", "running", "completed", "failed", "cancelled", "interrupted"), default=None, help="filter by status")
    q_ls.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output JSON format")
    q_ls.add_argument("--queue-file", type=Path, default=argparse.SUPPRESS, help="override queue file destination")

    q_status = queue_subs.add_parser("status", help="Inspect job details, progress, and live log tail")
    q_status.add_argument("job_id", nargs="?", default=None, help="job ID to inspect (default: active/latest job)")
    q_status.add_argument("--lines", type=_positive_int, default=20, help="number of log tail lines (default: 20)")
    q_status.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output JSON format")
    q_status.add_argument("--queue-file", type=Path, default=argparse.SUPPRESS, help="override queue file destination")

    q_stop = queue_subs.add_parser("stop", help="Cancel queued jobs or signal running job to halt")
    q_stop.add_argument("job_id", nargs="?", default=None, help="job ID to stop")
    q_stop.add_argument("--all", action="store_true", help="cancel all queued jobs and halt queue runner")
    q_stop.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output JSON format")
    q_stop.add_argument("--queue-file", type=Path, default=argparse.SUPPRESS, help="override queue file destination")

    q_clear = queue_subs.add_parser("clear", help="Cancel all queued jobs and halt queue runner (alias for queue stop --all)")
    q_clear.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output JSON format")
    q_clear.add_argument("--queue-file", type=Path, default=argparse.SUPPRESS, help="override queue file destination")

    q_run = queue_subs.add_parser("run", help="Start the sequential queue daemon runner")
    q_run.add_argument("-d", "--devices", default=None, help="restrict runner to specific device(s)")
    q_run.add_argument("--poll-interval", type=_positive_seconds, default=5.0, help="seconds between queue checks (default: 5.0)")
    q_run.add_argument("--once", action="store_true", help="execute available jobs and exit instead of continuous loop")
    q_run.add_argument("--no-web", "--no-server", dest="no_web", action="store_true", default=False,
                       help="execute jobs without web server / dashboard")
    q_run.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="output JSON format")
    q_run.add_argument("--queue-file", type=Path, default=argparse.SUPPRESS, help="override queue file destination")

    q_svc = queue_subs.add_parser("install-service", help="Generate a systemd user service unit in ~/.config/systemd/user")
    # Units are always user units; --user is still accepted for existing scripts.
    q_svc.add_argument("--user", action="store_true", help=argparse.SUPPRESS)
    q_svc.add_argument("-d", "--devices", default=None, help="bind service runner to specific device(s)")
    q_svc.add_argument("--name", default=None, help="custom service name")
    q_svc.add_argument("--dry-run", action="store_true", help="print generated unit file without writing to disk")

    def _validate_qualify_timeout(val: str) -> float:
        try:
            t = float(val)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid timeout value: {val}")
        if not math.isfinite(t) or t < 1.0 or t > 180.0:
            raise argparse.ArgumentTypeError(f"Qualification timeout must be between 1 and 180s, got {t}")
        return t

    qualify_cmd = commands.add_parser(
        "qualify",
        help="Run hardware and distributed qualification smoke suite and emit JSON verification receipt",
    )
    qualify_cmd.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="destination path for JSON verification receipt (default: a per-run file under the HyperGAN state directory, qualification/)",
    )
    qualify_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="emit a receipt whose suites report dry_run without running any of them",
    )
    qualify_cmd.add_argument(
        "--suite",
        default=None,
        help="filter to a specific qualification suite (e.g. single_device, cpu_replicated_gloo, cuda_replicated_nccl, aggregation, multinode, checkpoint_compatibility)",
    )
    qualify_cmd.add_argument(
        "--cuda-world-size", type=int, default=2,
        help="number of GPUs to exercise in cuda_replicated_nccl (2–64; default: 2)",
    )
    qualify_cmd.add_argument(
        "--timeout",
        type=_validate_qualify_timeout,
        default=180.0,
        help="hard wall-clock execution timeout in seconds (maximum 180s; default: 180.0)",
    )
    qualify_cmd.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="show real-time test progress and intermediate diagnostics",
    )
    qualify_cmd.add_argument(
        "--json",
        action="store_true",
        help="print receipt JSON to stdout in addition to saving to disk",
    )

    _attach_global_flags(parser)
    return parser


def _parse_set_value(raw: str) -> object:
    val = raw.strip()
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() == "null":
        return None
    try:
        parsed = json.loads(val)
    except (json.JSONDecodeError, ValueError):
        pass
    else:
        if not _all_finite(parsed):
            raise ValueError(f"--set value {raw!r} is not finite")
        return parsed
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    return val


def _all_finite(value) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    return True


def _normalize_set_key(key: str) -> str:
    key = re.sub(r'\[([^\]]+)\]', r'.\1', key)
    return key.strip().strip('.')


def _parse_set_overrides(items):
    overrides = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected KEY=VALUE")
        key, raw_val = item.split("=", 1)
        norm_key = _normalize_set_key(key)
        val = _parse_set_value(raw_val)
        overrides[norm_key] = val
    return overrides


def _load_stored_run_model(run_dir: Path):
    """Load stored Model from run_dir and synchronize its name with manifest.json if renamed via `hypergan tag`."""
    from . import api as hg

    m = hg._load_stored_run_model(run_dir)
    manifest_p = Path(run_dir) / "manifest.json"
    if manifest_p.is_file():
        try:
            manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(manifest_data, dict):
                m_cfg = manifest_data.get("config") if isinstance(manifest_data.get("config"), dict) else {}
                manifest_name = m_cfg.get("name") or manifest_data.get("name")
                if manifest_name and isinstance(getattr(m, "spec", None), dict):
                    if m.spec.get("name") != manifest_name:
                        m = hg.override(m, {"name": manifest_name})
        except Exception:
            pass
    return m


def _check_reexec(run_spec, ws_data):
    """Determine if re-exec is required based on [run].env or workspace env profiles.

    Returns:
        (needs_reexec, target_python, target_src_paths, target_env_vars)
    """
    if not isinstance(run_spec, dict):
        return False, None, [], {}

    ws_data = ws_data or {}
    envs = ws_data.get("envs", {})
    ws_root = Path(ws_data.get("workspace", {}).get("root", ".")).resolve()

    target_python = None
    target_src_paths = []
    target_env_vars = {}

    env_ref = run_spec.get("env")
    if isinstance(env_ref, str):
        if env_ref in envs:
            env_conf = envs[env_ref]
            py_val = env_conf.get("interpreter") or env_conf.get("python")
            if py_val:
                py_str = str(py_val).strip()
                cand = Path(py_str)
                if cand.is_absolute():
                    target_python = str(cand)
                elif "/" in py_str or (ws_root / cand).exists():
                    target_python = str((ws_root / cand).absolute())
                else:
                    w = shutil.which(py_str)
                    if w:
                        target_python = str(Path(w).absolute())
                    else:
                        target_python = str((ws_root / cand).absolute())

            src_val = env_conf.get("worktree") or env_conf.get("src")
            if src_val is not None:
                if isinstance(src_val, (list, tuple)):
                    raw_list = list(src_val)
                elif isinstance(src_val, (str, Path)):
                    raw_list = [src_val]
                else:
                    raw_list = []
                for s in raw_list:
                    sp = Path(s)
                    if not sp.is_absolute():
                        sp = ws_root / sp
                    sp = sp.resolve()
                    if (sp / "src").is_dir():
                        p_str = str((sp / "src").resolve())
                    else:
                        p_str = str(sp)
                    if p_str not in target_src_paths:
                        target_src_paths.append(p_str)

            if "env" in env_conf and isinstance(env_conf["env"], dict):
                target_env_vars.update({k: str(v) for k, v in env_conf["env"].items()})
        elif Path(env_ref).is_file():
            target_python = str(Path(env_ref).absolute())
        else:
            available = ", ".join(sorted(envs.keys())) or "none"
            raise ValueError(
                f"Unknown [run] env {env_ref!r}: not defined under [envs] in workspace "
                f"(available: {available}) and not an existing Python executable path"
            )
    elif isinstance(env_ref, dict):
        target_env_vars.update({k: str(v) for k, v in env_ref.items()})
    elif env_ref is not None:
        raise ValueError(
            f"[run] env must be a workspace env name, interpreter path, or env-var table; got {type(env_ref).__name__}"
        )

    needs_reexec = bool(_reexec_unsatisfied(target_python, target_src_paths, target_env_vars))
    return needs_reexec, target_python, target_src_paths, target_env_vars


def _reexec_unsatisfied(target_python, target_src_paths, target_env_vars):
    """Describe each way this process differs from the requested interpreter, sources and environment."""
    unsatisfied = []
    if target_python:
        tp = Path(target_python)
        if (tp.parent.parent / "pyvenv.cfg").is_file():
            if Path(sys.prefix).resolve() != tp.parent.parent.resolve():
                unsatisfied.append(f"python venv (current: {sys.prefix}, target: {tp.parent.parent})")
        elif Path(sys.executable).resolve() != tp.resolve():
            unsatisfied.append(f"python (current: {sys.executable}, target: {target_python})")
    for k, v in target_env_vars.items():
        if os.environ.get(k) != str(v):
            unsatisfied.append(f"env var {k} (current: {os.environ.get(k)!r}, target: {v!r})")
    resolved_head = [str(Path(x).resolve()) for x in sys.path[:len(target_src_paths) + 3] if x]
    for p in target_src_paths:
        if str(Path(p).resolve()) not in resolved_head:
            unsatisfied.append(f"src path {p} not in sys.path")
    return unsatisfied


def _cli_argv(args):
    """The arguments this command was invoked with, without the program name."""
    return list(getattr(args, "_argv", None) or sys.argv[1:])


def _maybe_reexec(run_spec, ws_path, ws_data, run_dir, argv, *, prepare=None):
    """Re-execute as ``python -m hypergan ARGV`` when the run asks for another interpreter or environment.

    ``prepare(attempt, python, src_paths, env)`` runs first and may return
    replacement arguments. Returns only when no re-exec is needed.
    """
    needs_reexec, target_py, target_srcs, target_envs = _check_reexec(run_spec, ws_data)
    if not needs_reexec:
        return
    if os.environ.get("_HYPERGAN_REEXEC") == "1":
        unsatisfied = _reexec_unsatisfied(target_py, target_srcs, target_envs)
        raise RuntimeError(
            f"Re-exec loop detected: process was already re-executed with _HYPERGAN_REEXEC=1, "
            f"but target environment conditions remain unsatisfied: {', '.join(unsatisfied)}"
        )
    attempt = _determine_attempt(run_dir)
    if prepare is not None:
        argv = prepare(attempt, target_py, target_srcs, target_envs)
    new_env = os.environ.copy()
    new_env["_HYPERGAN_REEXEC"] = "1"
    new_env["_HYPERGAN_REEXEC_ATTEMPT"] = f"{attempt:04d}"
    if ws_path:
        new_env["HYPERGAN_WORKSPACE"] = str(ws_path)
    for k, v in target_envs.items():
        new_env[k] = str(v)
    if target_srcs:
        cur_pp = new_env.get("PYTHONPATH", "")
        prefix = ":".join(target_srcs)
        new_env["PYTHONPATH"] = f"{prefix}:{cur_pp}" if cur_pp else prefix
    target_executable = target_py or sys.executable
    os.execve(target_executable, [target_executable, "-m", "hypergan", *argv], new_env)


def _determine_attempt(run_dir: Path) -> int:
    from .provenance import determine_attempt
    return determine_attempt(run_dir)


def _arg_matches_config(arg: str, old_p: Path, orig_arg_str: str | None = None) -> bool:
    """True when CLI token ``arg`` names the config resolved to ``old_p`` (path, packaged name, or project dir)."""
    if orig_arg_str is not None and arg == orig_arg_str:
        return True
    try:
        p = Path(arg)
        if p.resolve() == old_p:
            return True
        if p.is_dir():
            if (p / "model.toml").resolve() == old_p or (p / "config.toml").resolve() == old_p:
                return True
            if old_p.parent == (p / "configs").resolve():
                return True
        if p.is_file() and p.name == "hypergan.toml" and old_p.parent == (p.parent / "configs").resolve():
            return True
    except Exception:
        pass
    try:
        from .config import resolve_packaged_model_path
        pkg = resolve_packaged_model_path(arg)
        if pkg is not None and pkg.resolve() == old_p:
            return True
    except Exception:
        pass
    return False


def _reconstruct_argv_for_reexec(argv, old_config_str, new_config_str, run_dir_str, *, orig_arg_str=None):
    new_args = []
    idx = 0
    if len(argv) > 0:
        if "hypergan" not in Path(argv[0]).name:
            if len(argv) >= 3 and argv[1] == "-m" and argv[2] == "hypergan":
                idx = 3
            else:
                idx = 1
        else:
            idx = 1

    has_run_dir = False
    replaced_config = False
    set_tokens: list[str] = []
    old_p = Path(old_config_str).resolve()
    while idx < len(argv):
        arg = argv[idx]
        if arg in ("--set", "-s"):
            set_tokens.append(arg)
            if idx + 1 < len(argv):
                set_tokens.append(argv[idx + 1])
                idx += 2
            else:
                idx += 1
            continue
        elif arg.startswith("--set=") or arg.startswith("-s="):
            set_tokens.append(arg)
            idx += 1
            continue

        if arg == "--run-dir":
            has_run_dir = True
            new_args.append(arg)
            if idx + 1 < len(argv):
                new_args.append(argv[idx + 1])
                idx += 2
            else:
                idx += 1
            continue
        elif arg.startswith("--run-dir="):
            has_run_dir = True
            new_args.append(arg)
            idx += 1
            continue

        if arg == "--config" and idx + 1 < len(argv):
            val = argv[idx + 1]
            if not replaced_config and _arg_matches_config(val, old_p, orig_arg_str):
                new_args.extend([arg, new_config_str])
                replaced_config = True
            else:
                new_args.extend([arg, val])
            idx += 2
            continue
        elif arg.startswith("--config="):
            val = arg.split("=", 1)[1]
            if not replaced_config and _arg_matches_config(val, old_p, orig_arg_str):
                new_args.append(f"--config={new_config_str}")
                replaced_config = True
            else:
                new_args.append(arg)
            idx += 1
            continue

        if arg in (
            "--init-from",
            "--init-checkpoint",
            "--init-optimizers",
            "--init-ema",
            "--mirror",
            "--mirror-checkpoints",
            "--mirror-token-file",
            "--mirror-ca-cert",
            "--mirror-drain-timeout",
        ) and idx + 1 < len(argv):
            new_args.extend([arg, argv[idx + 1]])
            idx += 2
            continue

        if not replaced_config and not arg.startswith("-") and _arg_matches_config(arg, old_p, orig_arg_str):
            new_args.append(new_config_str)
            replaced_config = True
            idx += 1
            continue
        new_args.append(arg)
        idx += 1

    # Only drop --set flags when the lowered recipe replaced the original config argument;
    # otherwise preserve them so overrides are never silently lost.
    if not replaced_config and set_tokens:
        new_args.extend(set_tokens)

    if not has_run_dir:
        new_args.extend(["--run-dir", run_dir_str])

    return new_args



def _project_recipes(configs_dir):
    """The project's configs/*.toml recipe as a list of at most one.

    Several recipes are ambiguous, so a command given only the project refuses to pick one.
    """
    recipes = sorted(configs_dir.glob("*.toml")) if configs_dir.is_dir() else []
    if len(recipes) > 1:
        recipe_list = "\n".join(f"  - {p}" for p in recipes)
        raise ValueError(f"Multiple recipes found in {configs_dir}. Specify which recipe to use:\n{recipe_list}")
    return recipes


def _sampler_output_path(sample_path, sampler, view):
    """Where ``sample --sampler`` saves the sampler's result: next to the sample, never over it."""
    sample_path = Path(sample_path)
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(sampler)).strip("-.") or "view"
    suffix = {"Image": ".png", "Audio": ".wav"}.get(type(view).__name__, sample_path.suffix)
    return sample_path.with_name(f"{sample_path.stem}-{label}{suffix}")


def _print_json(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def _warnings(config):
    warnings = config.get("warnings", [])
    has_trust_notice = False
    for warning in warnings:
        w_lower = warning.lower()
        if ("unqualified until separately evaluated" in w_lower
                or "execute trusted python" in w_lower
                or "configuration is not a sandbox" in w_lower
                or "bounded workers" in w_lower):
            has_trust_notice = True
        else:
            print(f"warning: {warning}", file=sys.stderr)
    if has_trust_notice:
        print("warning: custom recipe executes trusted Python code; combinations are unqualified until evaluated", file=sys.stderr)


def _is_non_loopback_host(host: str | None) -> bool:
    if host is None:
        return False
    h = str(host).strip().lower().strip("[]")
    if h in ("", "0.0.0.0", "::", "*"):
        return True
    if h in ("localhost", "127.0.0.1", "::1"):
        return False
    import ipaddress
    try:
        return not ipaddress.ip_address(h).is_loopback
    except ValueError:
        return True


def _warn_non_loopback_no_auth(host: str | None, auth: str | None) -> None:
    eff_auth = auth or "none"
    if eff_auth == "none" and _is_non_loopback_host(host):
        print(
            f"warning: binding viewer to non-loopback address {host!r} with --auth none exposes "
            "read access without authentication; remote control mutations (stop/checkpoint/sample) "
            "are disabled — pass --auth token to enable authenticated control",
            file=sys.stderr,
        )


def _validate_no_server_conflicts(args):
    if args.no_server and (
        args.open or args.server_port is not None or args.server_host is not None
        or args.auth is not None or args.public_origin is not None or args.viewer_dev
    ):
        raise ValueError("--no-server cannot be combined with --open, --port/--server-port, "
                         "--server-host, --auth, --public-origin or --dev")


def _training_viewer(args, *, config=None):
    if getattr(args, "node_rank", None) is not None and args.node_rank > 0:
        from contextlib import nullcontext
        return nullcontext()
    for k in ("NODE_RANK", "GROUP_RANK", "SLURM_NODEID"):
        val = os.environ.get(k)
        if val is not None:
            try:
                if int(val) > 0:
                    from contextlib import nullcontext
                    return nullcontext()
            except ValueError:
                pass
    if config and isinstance(config, dict):
        cand_rank = config.get('run', {}).get('node_rank')
        if cand_rank is not None:
            try:
                if int(cand_rank) > 0:
                    from contextlib import nullcontext
                    return nullcontext()
            except ValueError:
                pass
    if args.no_server:
        _validate_no_server_conflicts(args)
        from contextlib import nullcontext
        return nullcontext()
    mirror_active = bool(getattr(args, "_mirror_config", None)) or bool(getattr(args, "mirror", None))
    if not mirror_active:
        from .mirror.protocol import MIRROR_URL_ENV

        env_mirror = os.environ.get(MIRROR_URL_ENV)
        mirror_active = bool(env_mirror and env_mirror.strip())
    if mirror_active and not getattr(args, "server", False):
        from contextlib import nullcontext
        return nullcontext()
    fed_role = getattr(args, "federated", None)
    if fed_role is None and isinstance(config, dict) and isinstance(config.get("federated"), dict):
        fed_role = config["federated"].get("role")
    if fed_role in ("worker", "local"):
        from contextlib import nullcontext
        return nullcontext()
    if config and isinstance(config, dict) and config.get('run', {}).get('viewer') is False:
        from contextlib import nullcontext
        return nullcontext()

    # TTY-gated viewer autostart: autostart viewer only on interactive TTY
    # unless explicitly forced, respecting HYPERGAN_NO_SERVER=1 and CI=1.
    forced = bool(getattr(args, "server", False) or getattr(args, "open", False))
    has_explicit_viewer_args = bool(
        forced
        or getattr(args, "server_port", None) is not None
        or getattr(args, "server_host", None) is not None
        or getattr(args, "auth", None) is not None
        or getattr(args, "public_origin", None) is not None
        or getattr(args, "viewer_dev", False)
    )

    if os.environ.get("HYPERGAN_NO_SERVER") == "1":
        if not forced:
            from contextlib import nullcontext
            return nullcontext()

    if not has_explicit_viewer_args:
        ci_val = os.environ.get("CI", "").strip().lower()
        if ci_val in ("1", "true", "yes"):
            from contextlib import nullcontext
            return nullcontext()

        is_interactive = (
            hasattr(sys.stdin, "isatty")
            and sys.stdin.isatty()
            and hasattr(sys.stdout, "isatty")
            and sys.stdout.isatty()
        )
        if not is_interactive:
            from contextlib import nullcontext
            return nullcontext()

    # The supervisor is a detached subprocess; the environment is what reaches it.
    if args.viewer_dev:
        from .web_dev import enable

        enable()
    from .ports import DEFAULT_VIEWER_PORT
    from .web_autostart import training_viewer, ensure_dashboard_running, find_runs_root

    run_dir = Path(args.run_dir).resolve()
    runs_root = find_runs_root(run_dir)
    required = bool(args.server or args.open or args.server_port is not None
                    or args.server_host is not None or args.auth is not None
                    or args.public_origin is not None)
    eff_host = args.server_host or '127.0.0.1'
    eff_auth = args.auth or 'none'
    eff_port = DEFAULT_VIEWER_PORT if args.server_port is None else args.server_port
    _warn_non_loopback_no_auth(eff_host, eff_auth)
    try:
        url = ensure_dashboard_running(runs_root, port=eff_port,
                                       host=eff_host,
                                       auth=eff_auth,
                                       public_origin=args.public_origin,
                                       check_version=True,
                                       run_id=run_dir.name if run_dir != runs_root else None)
        args._dashboard_url = url
    except Exception as exc:
        args._dashboard_url = None
        if required:
            raise
        print(f"warning: viewer unavailable: {exc}; training continues headless", file=sys.stderr)

    return training_viewer(args.run_dir,
                           required=required,
                           port=args.server_port, host=args.server_host, auth=args.auth,
                           public_origin=args.public_origin, open_browser=args.open,
                           config=config)


def _print_training_header(run_dir: Path, experiment_name: str, device: str, dashboard_url: str | None = None,
                           *, execution=None, host: str | None = None, federated=None, mirror=None):
    print("=== HyperGAN ===", file=sys.stderr)
    print(f"Run directory:  {run_dir}", file=sys.stderr)
    print(f"Experiment:     {experiment_name}", file=sys.stderr)

    device_str = str(device)
    if federated is not None and getattr(federated, "role", None) == "local" and getattr(federated, "islands", ()):
        device_str = "; ".join(federated.islands) + " (federated local islands)"
    elif execution and execution.get('name') == 'cuda-replicated-nccl':
        # The coordinator must stay Torch-free. Worker construction owns CUDA;
        # describe the resolved local rank mapping without probing a GPU here.
        count = execution.get('ranks_per_node', execution['world_size'])
        device_str = ', '.join(f'gpu{rank}' for rank in range(count)) + ' (CUDA, NCCL)'
    elif "cuda" in device_str.lower():
        # Never call torch.cuda.* here: initializing CUDA before prepared.run()
        # breaks apply_backend_policy() (e.g. CUBLAS_WORKSPACE_CONFIG).
        try:
            dev_idx = 0
            if ":" in device_str:
                dev_idx = int(device_str.split(":")[1])
            gpu_name = None
            from .gpu_inventory import inspect_gpu_hardware
            hw = inspect_gpu_hardware()
            if hw:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                if vis is not None:
                    vis_tokens = [tok.strip() for tok in vis.split(",") if tok.strip()]
                    if 0 <= dev_idx < len(vis_tokens):
                        tok = vis_tokens[dev_idx]
                        match = next((g for g in hw if str(g.get("index")) == tok or g.get("uuid") == tok), None)
                        if match:
                            gpu_name = match.get("name")
                else:
                    match = next((g for g in hw if g.get("index") == dev_idx), None)
                    if match:
                        gpu_name = match.get("name")
            if gpu_name:
                device_str = f"gpu{dev_idx} (CUDA {dev_idx}: {gpu_name})"
            else:
                device_str = f"{device_str} (CUDA)"
        except Exception:
            device_str = f"{device_str} (CUDA)"
    elif device_str.lower() == "cpu":
        device_str = "cpu (CPU)"
    print(f"Devices:        {device_str}", file=sys.stderr)

    if execution:
        nodes = execution.get("nodes", 1)
        node_rank = execution.get("node_rank", 0)
        world_size = execution.get("world_size", 1)
        ranks_per_node = execution.get("ranks_per_node", world_size)
        if nodes > 1:
            print(f"Cluster:        Node {node_rank}/{nodes} ({world_size} global ranks, {ranks_per_node} local)", file=sys.stderr)
        agg = execution.get("aggregation", {})
        if isinstance(agg, dict):
            strategy = agg.get("strategy", "gradient_allreduce")
            if strategy != "gradient_allreduce":
                sync = agg.get("sync_every_steps", 1)
                print(f"Strategy:       {strategy} (sync every {sync} steps)", file=sys.stderr)

    if federated is not None:
        fed_role = getattr(federated, "role", None)
        fed_merge = getattr(federated, "merge_rule", None)
        fed_sync = getattr(federated, "sync_every_steps", None)
        fed_tls = getattr(federated, "tls", "off")
        fed_pin = getattr(federated, "tls_pin", None)
        fed_hb = getattr(federated, "heartbeat_interval", None)
        fed_lease = getattr(federated, "worker_lease_seconds", None)
        fed_opt = getattr(federated, "sync_optimizer_state", None)
        if fed_role == "local":
            islands_str = "; ".join(getattr(federated, "islands", ()) or ())
            local_parts = [f"islands={islands_str}", f"merge={fed_merge}", f"sync_every={fed_sync}"]
            if fed_tls and fed_tls != "off":
                local_parts.append(f"tls={fed_tls}")
            print(f"Federated:      local ({', '.join(local_parts)})", file=sys.stderr)
        elif fed_role == "master":
            fed_bind = getattr(federated, "bind", None)
            master_parts = [f"bind={fed_bind}", f"merge={fed_merge}", f"sync_every={fed_sync}"]
            if fed_opt:
                master_parts.append(f"opt={fed_opt}")
            if fed_hb is not None and fed_lease is not None:
                master_parts.append(f"heartbeat={fed_hb:g}s/lease={fed_lease:g}s")
            if fed_tls and fed_tls != "off":
                master_parts.append(f"tls={fed_tls}")
            if fed_pin:
                master_parts.append(f"pin={fed_pin}")
            print(f"Federated:      master ({', '.join(master_parts)})", file=sys.stderr)
        elif fed_role == "worker":
            fed_master = getattr(federated, "master", None)
            worker_parts = [f"master={fed_master}", f"sync_every={fed_sync}"]
            if fed_pin:
                worker_parts.append(f"pin={fed_pin}")
            print(f"Federated:      worker ({', '.join(worker_parts)})", file=sys.stderr)

    if mirror is not None and getattr(mirror, "url", None):
        print(f"Mirror:         {mirror.url} (checkpoints={mirror.checkpoints})", file=sys.stderr)

    import platform
    print(f"Environment:    Python {platform.python_version()} ({sys.executable})", file=sys.stderr)

    if dashboard_url:
        lan_url = None
        # Skip external 8.8.8.8:80 UDP probe when listening on loopback (default 127.0.0.1)
        is_wildcard = host in ("0.0.0.0", "")
        if is_wildcard:
            try:
                import socket
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                lan_ip = s.getsockname()[0]
                s.close()
                if lan_ip and lan_ip != "127.0.0.1" and "localhost" in dashboard_url:
                    lan_url = dashboard_url.replace("localhost", lan_ip).replace("127.0.0.1", lan_ip)
            except Exception:
                pass
        if lan_url:
            print(f"Dashboard:      {dashboard_url} (or {lan_url})", file=sys.stderr)
        else:
            print(f"Dashboard:      {dashboard_url}", file=sys.stderr)
    else:
        print("Dashboard:      headless (viewer disabled)", file=sys.stderr)



def _run_diff(target_a, target_b=None, sets=None, is_json=False):
    from . import api as hg
    res = hg.diff(target_a, target_b, sets=sets)
    if is_json:
        _print_json(res)
    elif res["identical"]:
        print(f"No differences found between {res['target_a']} and {res['target_b']}.")
    else:
        print(f"Differences between {res['target_a']} and {res['target_b']}:")
        print(f"{'Key':<35} {'Target A':<25} {'Target B':<25}")
        print("-" * 87)
        for k, diff in res["differences"].items():
            str_a = str(diff["a"]) if diff["a"] is not None else "(none)"
            str_b = str(diff["b"]) if diff["b"] is not None else "(none)"
            print(f"{k:<35} {str_a:<25} {str_b:<25}")
    return 0


def _run_doctor(is_json=False):
    import platform
    from . import api as hg
    from .inspection import format_bytes

    torch_installed = False
    torch_version = None
    cuda_avail = False
    cuda_ver = None
    devices = []
    try:
        import torch
        torch_installed = True
        torch_version = getattr(torch, "__version__", None)
        cuda_avail = torch.cuda.is_available()
        if cuda_avail:
            cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
            for idx in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(idx)
                devices.append({
                    "index": idx,
                    "name": prop.name,
                    "total_memory_bytes": getattr(prop, "total_memory", 0),
                    "major": getattr(prop, "major", 0),
                    "minor": getattr(prop, "minor", 0),
                })
    except Exception:
        pass

    ws_path = hg.find_workspace(Path.cwd())
    runs_root = None
    try:
        runs_root = str(hg.find_runs_root(Path.cwd()))
    except Exception:
        pass

    from .registry import get_registry_dir
    state_dir = str(get_registry_dir())

    check_dir = Path(runs_root) if runs_root else Path.cwd()
    total_bytes = 0
    free_bytes = 0
    try:
        usage = shutil.disk_usage(check_dir)
        total_bytes = usage.total
        free_bytes = usage.free
    except Exception:
        pass

    active_runs = []
    try:
        active_runs = hg.ps(all_runs=False)
    except Exception:
        pass

    queued_jobs = []
    try:
        from .queue import queue_ls
        queued_jobs = queue_ls(status_filter="queued")
    except Exception:
        pass

    doc_data = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": sys.platform,
        },
        "pytorch": {
            "installed": torch_installed,
            "version": torch_version,
            "cuda_available": cuda_avail,
            "cuda_version": cuda_ver,
            "device_count": len(devices),
            "devices": devices,
        },
        "workspace": {
            "root": str(ws_path.parent) if ws_path else None,
            "runs_root": runs_root,
            "state_dir": state_dir,
        },
        "storage": {
            "total_bytes": total_bytes,
            "free_bytes": free_bytes,
            "free_human": format_bytes(free_bytes) if free_bytes else "--",
        },
        "workload": {
            "active_runs": len(active_runs),
            "queued_jobs": len(queued_jobs),
        },
        "ok": True,
    }

    if is_json:
        _print_json(doc_data)
    else:
        print("HyperGAN Doctor System Diagnostics:")
        print(f"  Python:      {doc_data['python']['version']} ({doc_data['python']['executable']})")
        cuda_info = f"CUDA {doc_data['pytorch']['cuda_version']}, {len(devices)} GPU(s)" if cuda_avail else "CPU only / CUDA unavailable"
        pt_info = f"{doc_data['pytorch']['version']} ({cuda_info})" if torch_installed else "Not installed"
        print(f"  PyTorch:     {pt_info}")
        if devices:
            for d in devices:
                print(f"    GPU {d['index']}: {d['name']} ({format_bytes(d['total_memory_bytes'])})")
        print(f"  Workspace:   {doc_data['workspace']['root'] or '(none detected)'}")
        print(f"  Runs root:   {doc_data['workspace']['runs_root'] or '(none detected)'}")
        print(f"  Storage:     {doc_data['storage']['free_human']} free")
        print(f"  Workload:    {len(active_runs)} active run(s), {len(queued_jobs)} queued job(s)")
        print("  Status:      OK")
    return 0


def _run_report(run_targets=None, is_json=False):
    from . import api as hg
    from .registry import is_run_dir
    from .inspection import format_bytes
    from .bounded_cli_output import human_duration

    resolved_dirs = []
    if run_targets:
        for t in run_targets:
            resolved = hg.resolve_run_target(t)
            if not is_run_dir(resolved):
                raise FileNotFoundError(f"Run target '{t}' cannot be resolved to a valid run directory.")
            resolved_dirs.append(resolved)
    else:
        try:
            runs_list = hg.runs_ls(None)
            for r in runs_list:
                r_dir = r.get("run_dir")
                if r_dir and is_run_dir(Path(r_dir)):
                    resolved_dirs.append(Path(r_dir))
        except Exception:
            pass

    records = []
    for r_dir in resolved_dirs:
        m_data = {}
        manifest_p = r_dir / "manifest.json"
        if manifest_p.is_file():
            try:
                raw_m = json.loads(manifest_p.read_text(encoding="utf-8"))
                if isinstance(raw_m, dict):
                    m_data = raw_m
            except Exception:
                pass

        s_data = {}
        summary_p = r_dir / "summary.json"
        if summary_p.is_file():
            try:
                raw_s = json.loads(summary_p.read_text(encoding="utf-8"))
                if isinstance(raw_s, dict):
                    s_data = raw_s
            except Exception:
                pass

        run_id = m_data.get("run_id") or s_data.get("run_id") or r_dir.name
        name = m_data.get("name") or s_data.get("name") or r_dir.name
        slug = m_data.get("slug") or s_data.get("slug")
        status = s_data.get("status") or m_data.get("status", "unknown")
        step = s_data.get("step") if s_data.get("step") is not None else m_data.get("steps", 0)
        total_steps = (
            s_data.get("total_steps")
            or m_data.get("total_steps")
            or (m_data.get("config", {}).get("training", {}).get("steps") if isinstance(m_data.get("config"), dict) else None)
        )
        elapsed_sec = s_data.get("elapsed_seconds") or m_data.get("training_seconds") or m_data.get("seconds", 0)

        # summary.best_fid is set only when the primary metric is an FID
        # (summary.is_fid_metric); summary.best may be any metric.
        best_fid = s_data["best_fid"] if "best_fid" in s_data else m_data.get("best_fid")

        latest_metrics = s_data.get("latest_metrics") or m_data.get("latest_metrics") or {}
        if not isinstance(latest_metrics, dict):
            latest_metrics = {}
        loss_g = latest_metrics.get("loss/g_total", latest_metrics.get("loss_g"))

        latest_ckpt = s_data.get("checkpoint_path") or m_data.get("checkpoint_path")

        artifacts = []
        for cand in ["model.pt", "samples.png", "samples.json", "summary.json"]:
            if (r_dir / cand).is_file():
                artifacts.append(cand)
        if (r_dir / "checkpoints").is_dir():
            artifacts.append("checkpoints/")
        if (r_dir / "distributed-checkpoints").is_dir():
            artifacts.append("distributed-checkpoints/")

        records.append({
            "run_id": run_id,
            "short_id": run_id[:8] if run_id else "",
            "name": name,
            "slug": slug,
            "run_dir": str(r_dir),
            "status": status,
            "step": step,
            "total_steps": total_steps,
            "elapsed_seconds": elapsed_sec,
            "best_fid": best_fid,
            "loss_g": loss_g,
            "latest_checkpoint": latest_ckpt,
            "artifacts": artifacts,
        })

    if is_json:
        _print_json(records)
    else:
        if not records:
            print("No runs registered in workspace.")
            return 0
        print("| Run | Status | Steps | Best FID | Loss G | Time | Latest Checkpoint | Artifacts |")
        print("|---|---|---|---|---|---|---|---|")
        for rec in records:
            run_lbl = f"{rec['name']} (`{rec['short_id']}`)" if rec['short_id'] else rec['name']
            steps_lbl = f"{rec['step']:,} / {rec['total_steps']:,}" if rec['total_steps'] else f"{rec['step']:,}"
            fid_lbl = f"{rec['best_fid']:.2f}" if rec['best_fid'] is not None else "--"
            loss_lbl = f"{rec['loss_g']:.4f}" if rec['loss_g'] is not None else "--"
            time_lbl = human_duration(rec['elapsed_seconds']) or "--"
            ckpt_lbl = f"`{rec['latest_checkpoint']}`" if rec['latest_checkpoint'] else "--"
            art_lbl = ", ".join(rec['artifacts']) if rec['artifacts'] else "--"
            print(f"| {run_lbl} | {rec['status']} | {steps_lbl} | {fid_lbl} | {loss_lbl} | {time_lbl} | {ckpt_lbl} | {art_lbl} |")
    return 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        _parser().print_help()
        return 0
    _CustomParser._active_argv = list(argv)
    args = _parser().parse_args(argv)
    args._argv = list(argv)
    if getattr(args, "global_json", False):
        setattr(args, "json", True)
    if not hasattr(args, "json"):
        setattr(args, "json", False)
    if getattr(args, "global_quiet", False):
        setattr(args, "quiet", True)
    if not hasattr(args, "quiet"):
        setattr(args, "quiet", False)

    if args.command in {"train", "resume"}:
        from .bounded_cli_output import training_output
        with training_output(progress_json=args.progress_json or args.json, quiet=args.quiet) as output:
            return _dispatch(args, output=output)
    return _dispatch(args)


def _dispatch(args, *, output=None):
    try:
        from . import api as hg

        if args.command == "version":
            if getattr(args, "json", False):
                _print_json({"version": __version__})
            elif getattr(args, "quiet", False):
                print(__version__)
            else:
                print(f"hypergan {__version__}")
        elif args.command == "schema":
            section = getattr(args, "section", None)
            from .schema_info import get_schema
            try:
                res = get_schema(section)
            except KeyError as exc:
                if getattr(args, "json", False):
                    print(json.dumps(_format_error_envelope(exc), indent=2), file=sys.stdout)
                else:
                    print(f"error: {exc}", file=sys.stderr)
                return 1
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2), file=sys.stdout)
            else:
                if section:
                    print(f"HyperGAN Schema Section: [{section}]")
                    for k, v in res.items():
                        if k not in ("format", "section"):
                            print(f"  {k}: {v}")
                else:
                    print(f"HyperGAN Model Specification ({res.get('format', 'hypergan-model/1')})")
                    print("Available sections:")
                    for s in sorted(res.get("sections", {}).keys()):
                        desc = res["sections"][s].get("description", "")
                        print(f"  [{s}] - {desc}")
        elif args.command == "ops":
            from .ops_info import get_operators
            ops_list = get_operators(getattr(args, "query", None))
            if getattr(args, "json", False):
                print(json.dumps(ops_list, indent=2), file=sys.stdout)
            else:
                q_label = f" matching '{args.query}'" if getattr(args, "query", None) else ""
                print(f"HyperGAN HNDL Operators ({len(ops_list)}{q_label}):")
                for op in ops_list:
                    print(f"  {op['name']:<20} [{op['category']:<14}] {op['summary']}")
        elif args.command == "inspect":
            target_p = hg.resolve_run_target(None) if args.path is None else args.path
            run = hg.open_run(target_p)
            _print_json(run.manifest)
        elif args.command == "ps":
            ps_data = hg.ps(all_runs=args.all_runs)
            if args.json:
                _print_json(dict(ps_data))
            else:
                from .inspection import format_ps_table
                out_str = format_ps_table(ps_data, all_runs=args.all_runs, quiet=args.quiet)
                if out_str:
                    print(out_str)
        elif args.command == "status":
            res = hg.status(args.run_dir)
            if args.json:
                _print_json(res)
            else:
                from .inspection import format_run_status
                print(format_run_status(res))
        elif args.command == "logs":
            target = hg.resolve_run_target(args.run_dir) if args.run_dir is not None else hg.resolve_run_target(None)
            if not target.exists():
                raise FileNotFoundError(f"Run directory does not exist: {target}")
            # One follow loop for both formats; it never splits a record that is still being written.
            hg.logs(target, tail=args.tail, follow=args.follow, raw=bool(getattr(args, "json", False)), stream=sys.stdout)
        elif args.command == "stop":
            res = hg.stop(args.run_dir, stop_all=args.all, timeout=args.timeout)
            if args.json:
                _print_json(res)
            else:
                print(res.get("message", f"Stopped {res.get('short_id', '')}"))
        elif args.command == "tag":
            res = hg.tag(args.run_dir, args.name)
            if getattr(args, "json", False) or not sys.stdout.isatty():
                _print_json(res)
            else:
                print(res["message"])
        elif args.command == "rm":
            res = hg.rm(args.run_dir, force=args.force)
            if getattr(args, "json", False) or not sys.stdout.isatty():
                _print_json(res)
            else:
                print(res["message"])
        elif args.command == "runs":
            if getattr(args, "runs_command", None) is None:
                args.runs_command = "ls"
                if not hasattr(args, "root"):
                    args.root = None
                if not hasattr(args, "sort") or args.sort is None:
                    args.sort = "updated"
                if not hasattr(args, "status"):
                    args.status = None
                if not hasattr(args, "json"):
                    args.json = False
            if args.runs_command == "ls":
                root_arg = getattr(args, "root", None)
                runs_list = hg.runs_ls(root_arg, sort=args.sort, status_filter=args.status)
                if args.json:
                    _print_json(runs_list)
                else:
                    from .inspection import format_runs_table
                    print(format_runs_table(runs_list))
            elif args.runs_command == "prune":
                from .run_pruning import format_prune_report, prune_runs
                if args.status:
                    raise ValueError("--status only filters listings and cannot be used with runs prune")
                report = prune_runs(args.roots, min_steps=args.min_steps, keep=args.keep,
                                    apply=args.apply, views=args.views)
                if args.json:
                    _print_json(report)
                else:
                    print(format_prune_report(report))
                return 1 if report["failed_count"] else 0
            elif args.runs_command == "compare":
                from .registry import is_run_dir
                for r in args.runs:
                    resolved = hg.resolve_run_target(r)
                    if not is_run_dir(resolved):
                        raise FileNotFoundError(f"Run target '{r}' cannot be resolved to a valid run directory (checked: {resolved}).")
                comp = hg.runs_compare(args.runs, metric=args.metric, at_steps=args.at)
                if getattr(args, "json", False):
                    _print_json(comp)
                elif args.csv:
                    from .inspection import format_comparison_csv
                    print(format_comparison_csv(comp), end="")
                else:
                    from .inspection import format_comparison_table
                    print(format_comparison_table(comp))
        elif args.command == "compare":
            from .registry import is_run_dir
            for r in args.runs:
                resolved = hg.resolve_run_target(r)
                if not is_run_dir(resolved):
                    raise FileNotFoundError(f"Run target '{r}' cannot be resolved to a valid run directory (checked: {resolved}).")
            comp = hg.runs_compare(args.runs, metric=args.metric, at_steps=args.at)
            if getattr(args, "json", False):
                _print_json(comp)
            elif args.csv:
                from .inspection import format_comparison_csv
                print(format_comparison_csv(comp), end="")
            else:
                from .inspection import format_comparison_table
                print(format_comparison_table(comp))
        elif args.command == "diff":
            d_sets = _parse_set_overrides(args.sets) if getattr(args, "sets", None) else {}
            return _run_diff(args.target_a, args.target_b, sets=d_sets, is_json=getattr(args, "json", False))
        elif args.command == "explain":
            explain_path = args.path
            if explain_path is None:
                explain_path = hg.resolve_run_target(None)
            elif explain_path.is_dir() and not (explain_path / "model.toml").is_file():
                configs_dir = explain_path / "configs"
                cand_tomls = _project_recipes(configs_dir)
                if cand_tomls:
                    explain_path = cand_tomls[0]
            m = hg.load(explain_path)
            if not Path(explain_path).exists() and getattr(m, "path", None) is not None:
                explain_path = m.path
            e_sets = _parse_set_overrides(args.sets) if getattr(args, "sets", None) else {}
            if e_sets:
                e_sets = hg._expand_override_shorthand(m, e_sets)
                m = hg.override(m, e_sets)
            text = hg.explain(m)
            if getattr(args, "json", False):
                _print_json({"path": str(explain_path), "explanation": text})
            else:
                print(text)
            return 0
        elif args.command == "doctor":
            return _run_doctor(is_json=getattr(args, "json", False))
        elif args.command == "report":
            return _run_report(run_targets=args.runs, is_json=getattr(args, "json", False))
        elif args.command == "qualify":
            from .qualify import run_qualification_cli
            return run_qualification_cli(args)
        elif args.command == "gc":
            if args.all:
                res = hg.gc_all(
                    root=args.run_dir,
                    dry_run=args.dry_run,
                    stride=args.stride,
                    max_events=args.max_events,
                )
                if getattr(args, "json", False):
                    _print_json(res)
                else:
                    from .inspection import format_bytes
                    cleaned = [r for r in res if not r.get("skipped")]
                    skipped = [r for r in res if r.get("skipped")]
                    cleaned_count = len(cleaned)
                    skipped_count = len(skipped)
                    reclaimed = sum(r.get("total_reclaimed", 0) for r in cleaned)
                    header = (
                        f"GC dry run across {cleaned_count + skipped_count} runs (would clean):"
                        if args.dry_run
                        else f"GC complete across {cleaned_count + skipped_count} runs:"
                    )
                    action_label = "Would clean:" if args.dry_run else "Cleaned: "
                    print(header)
                    print(f"  {action_label} {cleaned_count} runs (reclaimed {format_bytes(reclaimed)})")
                    if skipped_count:
                        print(f"  Skipped:  {skipped_count} active runs")
            else:
                # gc resolves strictly itself; the fuzzy read-only resolver must not pick its target.
                res = hg.gc(
                    args.run_dir,
                    dry_run=args.dry_run,
                    stride=args.stride,
                    max_events=args.max_events,
                )
                if getattr(args, "json", False):
                    _print_json(res)
                else:
                    from .inspection import format_bytes
                    views_str = format_bytes(res.get("views_reclaimed_bytes", 0))
                    events_str = format_bytes(res.get("events_reclaimed_bytes", 0))
                    total_str = format_bytes(res.get("reclaimed_bytes", 0))
                    prefix = "Would clean" if args.dry_run else "Cleaned"
                    print(f"{prefix} run: {res.get('run_dir', args.run_dir)}")
                    print(f"  Views removed:     {views_str}")
                    print(f"  Events compacted:  {events_str}")
                    print(f"  Total reclaimed:   {total_str}")
        elif args.command == "model":
            resolved_model_path = args.path
            if resolved_model_path is None:
                resolved_model_path = hg.resolve_run_target(None)
            elif args.write and not Path(resolved_model_path).exists() and not str(resolved_model_path).endswith(".toml"):
                try:
                    resolved_model_path = hg.resolve_run_target(resolved_model_path)
                except Exception:
                    pass
            desc = hg.describe(resolved_model_path, networks=args.networks, write=args.write)
            if args.write:
                from .model_description import MODEL_FILE
                print(f"wrote {Path(resolved_model_path) / MODEL_FILE}", file=sys.stderr)
            _print_json(desc)
        elif args.command == "events":
            _print_json(hg.events(args.run_dir, cursor=args.cursor, limit=args.limit, max_bytes=args.max_bytes))
        elif args.command == "metrics":
            _print_json(hg.catalog(args.run_dir, revision=args.revision))
        elif args.command in {"evaluate", "eval"}:
            from .evaluation_cli import run_evaluate
            _print_json(run_evaluate(args))
        elif args.command == "serve":
            _warn_non_loopback_no_auth(args.host, args.auth)
            hg.serve(hg.resolve_run_target(args.run_dir), port=args.port, host=args.host, auth=args.auth,
                     session_file=args.session_file, open_browser=args.open,
                     public_origin=args.public_origin, dev=args.dev)
        elif args.command == "view":
            root = args.root or hg.find_runs_root(Path.cwd())
            if args.status:
                _print_json(hg.dashboard_status(root))
            elif args.stop:
                _print_json(hg.stop_dashboard(root))
            else:
                _warn_non_loopback_no_auth(args.host, args.auth)
                hg.serve(root, port=args.port, host=args.host, auth=args.auth,
                         open_browser=args.open, public_origin=args.public_origin, dev=args.dev)
        elif args.command == "mirror":
            from . import mirror as _mirror_pkg
            from .mirror.protocol import MIRROR_CERT_PIN_ENV, MirrorServerConfig

            parsed_runs = _parse_mirror_runs(getattr(args, "runs", None))
            env_cert_pin = None
            if args.source_url is not None:
                raw_pin = os.environ.get(MIRROR_CERT_PIN_ENV)
                if raw_pin and raw_pin.strip():
                    env_cert_pin = raw_pin.strip()

            server_cfg = MirrorServerConfig(
                root=str(args.root),
                host=args.host,
                port=args.port,
                auth=args.auth,
                token_file=str(args.token_file) if args.token_file is not None else None,
                view=bool(args.view),
                view_host=args.view_host,
                view_port=args.view_port,
                view_auth=args.view_auth,
                public_origin=args.public_origin,
                open_browser=bool(args.open_browser),
                source_url=args.source_url,
                runs=parsed_runs,
                checkpoints=args.checkpoints,
                lease_seconds=args.lease_seconds,
                max_upload_gb=args.max_upload_gb,
                project=not bool(args.no_project),
                json_output=bool(getattr(args, "json", False)),
                ca_cert=str(args.ca_cert) if args.ca_cert is not None else None,
                cert_pin=env_cert_pin,
            ).validate()
            try:
                serve_fn = _mirror_pkg.serve_mirror
                rc = serve_fn(server_cfg)
            except ModuleNotFoundError as exc:
                if exc.name and exc.name.split(".")[0] in {"starlette", "uvicorn"}:
                    raise RuntimeError(
                        f"HyperGAN mirror server requires 'hypergan[web]' (missing {exc.name}); "
                        "install with: pip install 'hypergan[web]'"
                    ) from exc
                raise
            return 0 if rc is None else int(rc)
        elif args.command == "server-status":
            _print_json(hg.viewer_status(args.run_dir))
        elif args.command == "stop-server":
            if getattr(args, "all", False):
                killed = hg.stop_all_servers()
                _print_json({"status": "stopped", "killed_pids": killed, "count": len(killed)})
            else:
                if args.run_dir is None:
                    raise ValueError("run_dir is required unless --all is specified")
                _print_json(hg.stop_viewer(args.run_dir))
        elif args.command == "contributions":
            _print_json(hg.contributions(args.run_dir, map_revision=args.map_revision,
                                        cursor=args.cursor, limit=args.limit, max_bytes=args.max_bytes))
        elif args.command == "project":
            res = hg.project(args.run_dir, map_spec=args.map_spec, follow=args.follow, limit=args.limit,
                             on_progress=lambda p: (print(json.dumps(p), flush=True) if args.follow else _print_json(p)))
            if not args.follow and res is not None:
                _print_json(res)
        elif args.command == "checkpoint":
            if args.status is not None:
                if args.attempt_id is not None:
                    raise ValueError("--attempt-id cannot be combined with --status")
                _print_json(hg.checkpoint_status(args.run_dir, args.status))
            else:
                _print_json(hg.request_checkpoint(args.run_dir, attempt_id=args.attempt_id, request_id=args.request_id))
        elif args.command == "checkpoints":
            if getattr(args, "checkpoints_command", None) == "prune":
                if getattr(args, "all", False):
                    _print_json(hg.prune_checkpoints(
                        args.run_dir, dry_run=args.dry_run, all_runs=True, max_gb=args.max_gb,
                    ))
                else:
                    try:
                        from .registry import resolve_destructive_target
                        target = resolve_destructive_target(args.run_dir)
                    except (ValueError, FileNotFoundError):
                        target = args.run_dir
                    _print_json(hg.prune_checkpoints(target, dry_run=args.dry_run, max_gb=args.max_gb))
        elif args.command == "build":
            budgets = {
                key: val
                for key, val in (
                    ("max_size_mb", getattr(args, "max_size_mb", None)),
                    ("max_latency_ms", getattr(args, "max_latency_ms", None)),
                    ("min_psnr", getattr(args, "min_psnr", None)),
                    ("min_ssim", getattr(args, "min_ssim", None)),
                    ("max_abs_err", getattr(args, "max_abs_err", None)),
                    ("max_luma_err", getattr(args, "max_luma_err", None)),
                )
                if val is not None
            }
            res = hg.build(
                args.run_dir,
                output=args.output,
                targets=args.targets,
                checkpoint=args.checkpoint,
                precision=args.precision,
                keep_sensitive_fp32=args.keep_sensitive_fp32,
                opset=args.opset,
                batch=args.batch,
                bake_prior=args.bake_prior,
                output_adapter=args.output_adapter,
                layout=args.layout,
                conditioner=args.conditioner,
                prompt_bank=args.prompt_bank,
                remote_endpoint=args.remote_endpoint,
                include_preprocessor=args.include_preprocessor,
                verify=args.verify,
                budgets=budgets or None,
                unroll_loops=args.unroll_loops,
                moe_lowering=args.moe_lowering,
                window_2d_mode=args.window_2d_mode,
                external_data_threshold_mb=args.external_data_threshold_mb,
                ort_web_dir=args.ort_web_dir,
                include_example_inputs=args.include_example_inputs,
                device=args.device,
                force=args.force,
            )
            if getattr(args, "json", False):
                _print_json(res.to_dict())
            else:
                print(res.primary_artifact)
        elif args.command == "data-check":
            _print_json(hg.data_check(args.config, output=args.output))
        elif args.command == "download-data":
            if getattr(args, "list_datasets", False):
                datasets = hg.list_datasets()
                if getattr(args, "json", False):
                    _print_json({"datasets": datasets})
                else:
                    for ds in datasets:
                        mib = ds["expected_bytes"] / (1024 * 1024)
                        print(f"{ds['name']} ({ds['version']}) - {ds['expected_bytes']} bytes ({mib:.2f} MiB) - {ds['url']}")
                        print(f"  {ds['usage_notice']}")
            elif getattr(args, "info", False):
                info = hg.dataset_info(args.dataset)
                if getattr(args, "json", False):
                    _print_json(info)
                else:
                    mib = info["expected_bytes"] / (1024 * 1024)
                    print(f"Dataset:         {info['name']} ({info['title']})")
                    print(f"Version:         {info['version']}")
                    print(f"Source URL:      {info['url']}")
                    print(f"Archive:         {info['archive_filename']} ({info['expected_bytes']} bytes, {mib:.2f} MiB)")
                    print(f"Archive SHA256:  {info['archive_sha256']}")
                    print(f"Extracted dir:   {info['extracted_dir']}")
                    print(f"Data factory:    {info['factory']}")
                    print("Pinned files:")
                    for fname, fsha in info["files_sha256"].items():
                        print(f"  {fname}: {fsha}")
                    print(f"Citation:        {info['citation']}")
                    print(f"Usage notice:    {info['usage_notice']}")
            else:
                hg.dataset_info(args.dataset)
                if args.output is None:
                    raise ValueError("hypergan download-data requires --output DIR (or pass --info / --list)")
                res = hg.download_dataset(
                    args.dataset,
                    args.output,
                    cache_dir=args.cache_dir,
                    url=args.url,
                    source_archive=args.source_archive,
                    verify_only=args.verify_only,
                    timeout=args.timeout,
                )
                if getattr(args, "json", False):
                    _print_json(res)
                else:
                    print(f"Prepared dataset: {res['dataset']} ({res['version']})")
                    print(f"Root directory:   {res['root']}")
                    print(f"Manifest:         {res['manifest_path']}")
                    print(f"Usage notice:     {res['usage_notice']}")
                    print("\nConfiguration snippet:\n" + res["config_snippet"].rstrip())
        elif args.command == "preflight":
            cfg = hg.load(args.config)
            _warnings(hg.resolve(cfg))
            _print_json(hg.preflight(cfg, profile=args.profile, runtime=args.runtime))
        elif args.command in {"new", "validate", "recipes", "convert"}:
            if args.command == "new":
                if getattr(args, "list_templates", False):
                    from .recipe_generator import format_starter_templates
                    print(format_starter_templates())
                    return 0
                proj_dir = getattr(args, "project", None)
                tmpl = getattr(args, "template", None)
                if getattr(args, "conditional", False) and tmpl is None:
                    tmpl = "conditional"
                res_opt = getattr(args, "resolution", None)
                out_opt = getattr(args, "output", None)
                if proj_dir is not None:
                    dataset_arg = args.dataset if args.dataset is not None else args.path
                    info = hg.init_project(
                        proj_dir,
                        template=tmpl,
                        resolution=res_opt,
                        data_dir=dataset_arg,
                        output_config=out_opt,
                        device=args.device,
                    )
                    if getattr(args, "json", False):
                        _print_json(info)
                    else:
                        print(f"Initialized HyperGAN project in {info['project_dir']}")
                        print(f"  Workspace config: {info['workspace_config']}")
                        print(f"  Starter recipe:   {info['recipe_path']}")
                        print("Next steps:")
                        for step_cmd in info["next_steps"]:
                            print(f"  {step_cmd}")
                    return 0
                if out_opt is not None and args.path is not None and args.dataset is None:
                    dataset_arg = args.path
                    target_dest = out_opt
                else:
                    dataset_arg = args.dataset
                    target_dest = out_opt if out_opt is not None else args.path
                if target_dest is None:
                    raise ValueError("path is required (or pass `hypergan new --list` to see starter templates)")
                # One naming rule for every template: a .toml path is the file,
                # anything else is a directory holding model.toml.
                dest = target_dest if target_dest.suffix == ".toml" and not target_dest.is_dir() else target_dest / "model.toml"
                if dataset_arg is not None or (tmpl is not None and tmpl != "gaussian-grid") or res_opt is not None:
                    from .recipe_generator import generate_recipe
                    saved = generate_recipe(
                        dataset_dir=dataset_arg,
                        output_path=dest,
                        device=args.device,
                        template=tmpl or "dcgan",
                        resolution=res_opt,
                    )
                    if getattr(args, "json", False):
                        # generate_recipe names the model after its file.
                        _print_json({"recipe": str(saved), "name": saved.stem, "device": args.device, "template": tmpl or "dcgan"})
                    else:
                        print(saved)
                else:
                    from .config import validate_device
                    validate_device(args.device)
                    m = hg.packaged("gaussian-grid")
                    if args.device:
                        m = hg.override(m, {"train.device": args.device})
                    if dest.exists():
                        raise FileExistsError(f"{dest} already exists; choose a new path")
                    saved = Path(hg.save(m, dest)).resolve()
                    if getattr(args, "json", False):
                        _print_json({"recipe": str(saved), "device": args.device, "template": "gaussian-grid"})
                    else:
                        print(saved)
            elif args.command == "recipes":
                _print_json(hg.packaged_list())
            elif args.command == "convert":
                raw = hg.load_recipe(args.recipe)
                m = hg.lift(raw, base=args.recipe.parent)
                saved = hg.save(m, args.output)
                print(saved)
            else:
                validate_path = args.path
                if validate_path.is_dir() and not (validate_path / "model.toml").is_file():
                    configs_dir = validate_path / "configs"
                    cand_tomls = _project_recipes(configs_dir)
                    if cand_tomls:
                        validate_path = cand_tomls[0]
                    elif (validate_path / "hypergan.toml").is_file():
                        ws_info = hg.load_workspace(validate_path / "hypergan.toml")
                        if getattr(args, "json", False):
                            _print_json(ws_info)
                        else:
                            print(
                                f"note: {validate_path / 'hypergan.toml'} is a workspace config; place model recipes in {validate_path / 'configs'}/*.toml",
                                file=sys.stderr,
                            )
                        return 0
                elif validate_path.is_file() and validate_path.name == "hypergan.toml":
                    ws_info = hg.load_workspace(validate_path)
                    configs_dir = validate_path.parent / "configs"
                    cand_tomls = _project_recipes(configs_dir)
                    if cand_tomls:
                        print(
                            f"note: {validate_path} is a workspace config; validating project recipe {cand_tomls[0]}",
                            file=sys.stderr,
                        )
                        validate_path = cand_tomls[0]
                    else:
                        if getattr(args, "json", False):
                            _print_json(ws_info)
                        else:
                            print(
                                f"note: {validate_path} is a workspace config (place model recipes in configs/*.toml)",
                                file=sys.stderr,
                            )
                        return 0

                m = hg.load(validate_path)
                if not validate_path.exists() and getattr(m, "path", None) is not None:
                    validate_path = m.path
                v_sets = _parse_set_overrides(args.sets) if getattr(args, "sets", None) else {}
                if v_sets:
                    v_sets = hg._expand_override_shorthand(m, v_sets)
                    m = hg.override(m, v_sets)
                warnings = hg.validate(m)
                for warning in warnings:
                    print(f"warning: {warning}", file=sys.stderr)
                do_runtime = getattr(args, "runtime", False)
                do_data = getattr(args, "data", False)

                def _run_check_data(model_obj):
                    try:
                        return hg.check_data(model_obj, output=getattr(args, "output", None))
                    except ValueError as exc:
                        msg = str(exc)
                        if "data.factory='image_folder'" in msg or "requires dataset.type = 'image_folder'" in msg:
                            spec_d = getattr(model_obj, "spec", {}) if hasattr(model_obj, "spec") else {}
                            ds_sec = (spec_d.get("data") or spec_d.get("dataset") or {}) if isinstance(spec_d, dict) else {}
                            ds_type = (
                                ds_sec.get("builtin")
                                or ds_sec.get("factory")
                                or ds_sec.get("dataset")
                                or ds_sec.get("type")
                                or "synthetic"
                            ) if isinstance(ds_sec, dict) else "synthetic"
                            raise ValueError(
                                f"--data validation requires an image_folder dataset (recipe uses data = {ds_type!r}, which has no image directory to verify)"
                            ) from exc
                        raise

                if do_runtime and do_data:
                    resolved_cfg = dict(hg.resolve(m))
                    resolved_cfg["preflight"] = hg.preflight_check(m, profile=getattr(args, "profile", None), runtime=True)
                    resolved_cfg["data_check"] = _run_check_data(m)
                    _print_json(resolved_cfg)
                elif do_runtime:
                    _print_json(hg.preflight_check(m, profile=getattr(args, "profile", None), runtime=True))
                elif do_data:
                    _print_json(_run_check_data(m))
                elif getattr(args, "json", False):
                    _print_json(hg.resolve(m))
                else:
                    spec_d = getattr(m, "spec", m) if hasattr(m, "spec") else m
                    r_name = spec_d.get("name", validate_path.stem)
                    t_sec = spec_d.get("training", spec_d.get("train", {}))
                    dev = t_sec.get("device", "cuda")
                    steps = t_sec.get("steps", "--")
                    bs = t_sec.get("batch_size", "--")
                    print(f"Valid: {validate_path}")
                    print(f"  Recipe:     {r_name}")
                    print(f"  Device:     {dev}")
                    print(f"  Batch size: {bs}")
                    print(f"  Steps:      {steps}")
        elif args.command in {"train", "resume"}:
            from .execution import SERVICE_TIMEOUTS
            from .registry import is_run_dir as _is_valid_run_dir
            explicit_run_dir = getattr(args, "run_dir", None) is not None
            is_cpu_override = str(getattr(args, "devices", "") or "").strip().lower() == "cpu"
            fed_overrides = _collect_federated_cli_overrides(args)
            mirror_cfg = _resolve_cli_mirror_config(args)
            args._mirror_config = mirror_cfg
            if mirror_cfg is not None and getattr(args, "federated", None) == "worker":
                raise ValueError(
                    "--mirror cannot be used with --federated worker; "
                    "only the federated Master owns canonical run state"
                )
            suppress_local_viewer = bool(mirror_cfg is not None and not getattr(args, "server", False))
            local_launch_options = {
                "progress_every": getattr(args, "progress_every", None),
                "progress_json": bool(getattr(args, "progress_json", False) or getattr(args, "json", False)),
                "no_server": bool(getattr(args, "no_server", False) or suppress_local_viewer),
                "server": bool(getattr(args, "server", False)),
                "server_port": getattr(args, "server_port", None),
                "server_host": getattr(args, "server_host", None),
                "auth": getattr(args, "auth", None),
                "public_origin": getattr(args, "public_origin", None),
                "open_browser": bool(getattr(args, "open", False)),
                "viewer_dev": bool(getattr(args, "viewer_dev", False)),
            }
            options = dict(profile=args.profile,
                           service_policy={name: getattr(args, name) for name in SERVICE_TIMEOUTS
                                           if getattr(args, name) is not None},
                           devices=getattr(args, "devices", None),
                           nodes=getattr(args, "nodes", None),
                           node_rank=getattr(args, "node_rank", None),
                           rendezvous=getattr(args, "rendezvous", None),
                           strategy=getattr(args, "strategy", None),
                           sync_every=getattr(args, "sync_every", None),
                           federated=fed_overrides,
                           local_launch_options=local_launch_options,
                           **({"mirror": mirror_cfg} if mirror_cfg is not None else {}),
                           checkpoint_every=args.checkpoint_every, max_seconds=args.max_seconds,
                           stop_after_steps=args.stop_after_steps,
                           preview_every=args.preview_every, preview_keep=args.preview_keep,
                           preview_name=args.preview_name)
            sets = _parse_set_overrides(args.sets) if getattr(args, "sets", None) else {}
            is_resume_cmd = args.command == "resume"
            if not is_resume_cmd:
                if getattr(args, "config", None) is None and getattr(args, "config_opt", None) is not None:
                    rd = getattr(args, "run_dir", None)
                    if rd is not None and _is_valid_run_dir(rd.resolve()):
                        args.config = rd
                    else:
                        args.config = args.config_opt
                        args.config_opt = None
                if getattr(args, "config", None) is None and getattr(args, "run_dir", None) is None:
                    _parser().error("the following arguments are required: config")
            target_arg = getattr(args, "run_dir", None) if is_resume_cmd else getattr(args, "config", None)
            if target_arg is None:
                target_arg = getattr(args, "config", None) or getattr(args, "run_dir", None)

            if is_resume_cmd:
                target_path = hg.resolve_run_target(target_arg)
                is_run_dir = True
            else:
                target_path = target_arg.resolve() if target_arg else None
                is_run_dir = bool(target_path and target_path.is_dir() and (
                    (target_path / "manifest.json").is_file() or (target_path / "recipe.toml").is_file() or (target_path / "summary.json").is_file()
                ))
                if not is_run_dir and target_arg is not None and not target_path.exists():
                    from .config import resolve_packaged_model_path
                    pkg_cand = resolve_packaged_model_path(target_arg)
                    if pkg_cand is not None:
                        target_path = pkg_cand
                if (
                    not is_run_dir
                    and not explicit_run_dir
                    and target_arg is not None
                    and not target_path.exists()
                    and not str(target_arg).endswith(".toml")
                ):
                    try:
                        cand_resolved = hg.resolve_run_target(target_arg)
                        if _is_valid_run_dir(cand_resolved):
                            target_path = cand_resolved
                            is_run_dir = True
                    except Exception:
                        pass

            if is_run_dir:
                args.run_dir = target_path
                config_override = getattr(args, "config", None) if is_resume_cmd else getattr(args, "config_opt", None)
                manifest_p = args.run_dir / "manifest.json"
                manifest_data = {}
                if manifest_p.is_file():
                    try:
                        manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                if (
                    is_resume_cmd
                    and getattr(args, "federated", None) != "worker"
                    and getattr(args, "steps", None) is None
                    and not sets
                    and getattr(args, "checkpoint", None) is None
                    and config_override is None
                    and getattr(args, "stop_after_steps", None) is None
                    and getattr(args, "max_seconds", None) is None
                    and not getattr(args, "progress_json", False)
                ):
                    m_status = str(manifest_data.get("status") or "").lower()
                    m_steps = manifest_data.get("steps")
                    m_cfg = manifest_data.get("config") if isinstance(manifest_data.get("config"), dict) else {}
                    m_total = (
                        manifest_data.get("total_steps")
                        or manifest_data.get("max_steps")
                        or (m_cfg.get("training", {}) if isinstance(m_cfg.get("training"), dict) else {}).get("steps")
                        or (m_cfg.get("train", {}) if isinstance(m_cfg.get("train"), dict) else {}).get("steps")
                    )
                    if m_status in ("complete", "completed") and isinstance(m_steps, int) and isinstance(m_total, int) and m_total > 0 and m_steps >= m_total:
                        msg = f"Run '{args.run_dir.name}' is already complete at step {m_steps}/{m_total}. Pass --steps <N> to extend training."
                        if getattr(args, "json", False):
                            payload = {
                                "status": "complete",
                                "already_complete": True,
                                "run_dir": str(args.run_dir),
                                "steps": m_steps,
                                "total_steps": m_total,
                                "message": msg,
                            }
                            if output is not None:
                                output.result(payload, run_dir=args.run_dir, human=False)
                            else:
                                _print_json(payload)
                        else:
                            print(msg)
                        return 0

                if config_override:
                    m = hg.load(config_override)
                else:
                    try:
                        m = _load_stored_run_model(args.run_dir)
                    except Exception:
                        m = None
                if m and sets:
                    sets = hg._expand_override_shorthand(m, sets)
                    m = hg.override(m, sets)
                if is_cpu_override:
                    if m:
                        m = hg.override(m, {"train.device": "cpu"})
                    sets["train.device"] = "cpu"

                run_spec = {}
                if m and isinstance(m.spec, dict):
                    run_spec = m.spec.get("run", {})
                elif manifest_data and isinstance(manifest_data.get("config"), dict):
                    run_spec = manifest_data["config"].get("run", {})
                if not run_spec:
                    recipe_p = args.run_dir / "recipe.toml"
                    if recipe_p.is_file():
                        try:
                            import tomllib
                            r_data = tomllib.loads(recipe_p.read_text(encoding="utf-8"))
                            if isinstance(r_data, dict):
                                run_spec = r_data.get("run", {})
                        except Exception:
                            pass
                if not run_spec:
                    launch_dir = args.run_dir / "launch"
                    if launch_dir.is_dir():
                        l_files = sorted(launch_dir.glob("*.json"))
                        if l_files:
                            try:
                                l_obj = json.loads(l_files[-1].read_text(encoding="utf-8"))
                                run_spec = l_obj.get("run", {})
                            except Exception:
                                pass

                ws_path = hg.find_workspace(args.run_dir)
                if not ws_path:
                    launch_dir = args.run_dir / "launch"
                    if launch_dir.is_dir():
                        l_files = sorted(launch_dir.glob("*.json"))
                        for lf in reversed(l_files):
                            try:
                                l_obj = json.loads(lf.read_text(encoding="utf-8"))
                                for a in l_obj.get("argv", []):
                                    if a.endswith(".toml") and Path(a).is_file():
                                        cand_ws = hg.find_workspace(Path(a))
                                        if cand_ws:
                                            ws_path = cand_ws
                                            break
                                if ws_path:
                                    break
                            except Exception:
                                pass
                if not ws_path and os.environ.get("HYPERGAN_WORKSPACE"):
                    ws_path = Path(os.environ["HYPERGAN_WORKSPACE"])
                ws_data = hg.load_workspace(ws_path) if ws_path else {}

                _maybe_reexec(run_spec, ws_path, ws_data, args.run_dir, _cli_argv(args))

                resume_model = m if (config_override or sets) else None
                resume_options = dict(options)
                if getattr(args, "allow_dependency_change", False):
                    resume_options["allow_dependency_change"] = True
                if not is_resume_cmd:
                    if getattr(args, "init_from", None) is None and getattr(args, "init_checkpoint", None) is not None:
                        raise ValueError("--init-checkpoint requires --init-from")
                    if getattr(args, "init_from", None) is not None:
                        from .weight_transfer import resolve_init_provenance
                        resume_options["_repeat_train"] = True
                        resume_options["_init_spec"] = resolve_init_provenance(
                            args.init_from,
                            init_checkpoint=getattr(args, "init_checkpoint", None),
                            optimizer_mode=getattr(args, "init_optimizers", "auto"),
                            ema_mode=getattr(args, "init_ema", "checkpoint"),
                            strict_ambiguous=bool(getattr(args, "init_strict_ambiguous", False)),
                        )
                prepared = hg.prepare_resume(args.run_dir, getattr(args, "checkpoint", None), resume_model, steps=getattr(args, "steps", None), sets=sets, **resume_options)
            else:
                config_path = target_path
                if config_path is not None:
                    if config_path.is_dir() and not (config_path / "model.toml").is_file():
                        configs_dir = config_path / "configs"
                        cand_tomls = _project_recipes(configs_dir)
                        if cand_tomls:
                            print(
                                f"note: '{config_path}' is a project directory; selected recipe '{cand_tomls[0]}'",
                                file=sys.stderr,
                            )
                            config_path = cand_tomls[0]
                        elif (config_path / "hypergan.toml").is_file():
                            raise ValueError(
                                f"No recipes found in {configs_dir}. Place a model recipe in {configs_dir}/*.toml or specify a recipe file directly."
                            )
                    elif config_path.is_file() and config_path.name == "hypergan.toml":
                        configs_dir = config_path.parent / "configs"
                        cand_tomls = _project_recipes(configs_dir)
                        if cand_tomls:
                            print(
                                f"note: '{config_path}' is a workspace config; selected recipe '{cand_tomls[0]}'",
                                file=sys.stderr,
                            )
                            config_path = cand_tomls[0]
                        else:
                            raise ValueError(
                                f"No recipes found in {configs_dir}. Place a model recipe in {configs_dir}/*.toml or specify a recipe file directly."
                            )
                custom_name = getattr(args, "name", None)
                if args.run_dir is None:
                    args.run_dir = hg._default_run_dir(config_path, name=custom_name)
                else:
                    args.run_dir = args.run_dir.resolve()

                m = hg.load(config_path)
                if custom_name:
                    m = hg.override(m, {"name": custom_name})
                if sets:
                    sets = hg._expand_override_shorthand(m, sets)
                    m = hg.override(m, sets)
                if is_cpu_override:
                    m = hg.override(m, {"train.device": "cpu"})

                train_options = dict(options)
                if getattr(args, "init_from", None) is not None or getattr(args, "init_checkpoint", None) is not None:
                    train_options.update(
                        init_from=getattr(args, "init_from", None),
                        init_checkpoint=getattr(args, "init_checkpoint", None),
                        init_optimizers=getattr(args, "init_optimizers", "auto"),
                        init_ema=getattr(args, "init_ema", "checkpoint"),
                        init_strict_ambiguous=bool(getattr(args, "init_strict_ambiguous", False)),
                    )

                if not explicit_run_dir and (args.run_dir / "manifest.json").is_file() and os.environ.get("_HYPERGAN_REEXEC") != "1":
                    try:
                        hg.prepare(m, args.run_dir, args.steps, **train_options)
                    except ValueError as exc:
                        if hg._config_differs(exc):
                            old_run_dir = args.run_dir
                            branch_stem = custom_name or config_path.stem
                            full_name, _ = hg.generate_run_slug(branch_stem, parent_dir=old_run_dir.parent)
                            args.run_dir = (old_run_dir.parent / full_name).resolve()
                            print(
                                f"note: '{old_run_dir.name}' has a different configuration; starting new run in '{args.run_dir}'",
                                file=sys.stderr,
                            )

                run_spec = m.spec.get("run", {}) if isinstance(m.spec, dict) else {}
                ws_path = hg.find_workspace(config_path)
                ws_data = hg.load_workspace(ws_path) if ws_path else {}

                def _record_launch(attempt, target_py, target_srcs, target_envs):
                    # The re-executed process trains from the lowered recipe written here.
                    args.run_dir.mkdir(parents=True, exist_ok=True)
                    from .provenance import write_launch_provenance, snapshot_config_sources
                    from .model_file import collect_source_files

                    sources = collect_source_files(config_path, ws_path.parent if ws_path else None)
                    snapshot_config_sources(args.run_dir, sources, entry_file=config_path)
                    meta = {
                        "argv": list(sys.argv),
                        "executable": target_py or sys.executable,
                        "run": run_spec,
                        "environment": target_envs,
                    }
                    if target_srcs:
                        meta["src_paths"] = target_srcs
                        meta["worktree"] = target_srcs[0]
                    write_launch_provenance(args.run_dir, attempt=attempt, metadata=meta)

                    from .toml_writer import dumps as _dumps
                    recipe_text = _dumps(hg.lower(m), table_depth=3)
                    if (args.run_dir / "manifest.json").is_file():
                        recipe_dest = args.run_dir / "launch" / f"recipe-{attempt:04d}.toml"
                    else:
                        recipe_dest = args.run_dir / "recipe.toml"
                    recipe_dest.write_text(recipe_text, encoding="utf-8")
                    return _reconstruct_argv_for_reexec(
                        ["hypergan", *_cli_argv(args)],
                        str(config_path),
                        str(recipe_dest),
                        str(args.run_dir),
                        orig_arg_str=str(target_arg) if target_arg is not None else None,
                    )

                _maybe_reexec(run_spec, ws_path, ws_data, args.run_dir, _cli_argv(args), prepare=_record_launch)

                prepared = hg.prepare(m, args.run_dir, args.steps, **train_options)

            _warnings(prepared.config)
            from .metrics import manual_evaluation_hint, manual_evaluation_reminder

            labels = {"run": str(args.run_dir),
                      "config_path": str(getattr(args, "config", None) or args.run_dir)}
            hint = manual_evaluation_hint(prepared.config, **labels)
            if hint:
                print(f"hint: {hint}", file=sys.stderr)
            config_dict = getattr(prepared.config, 'spec', prepared.config)
            fed_cfg = getattr(prepared, "federated", None)
            fed_role = getattr(fed_cfg, "role", None)
            if fed_role not in ("master", "worker", "local"):
                fed_cfg = None
                fed_role = None
            prog_every = args.progress_every if args.progress_every is not None else ((config_dict.get('run', {}) or {}).get('progress_every') if isinstance(config_dict, dict) else None)
            viewer_disabled = fed_role in ("worker", "local") or suppress_local_viewer
            output.configure(args.run_dir, progress_every=prog_every,
                             evaluation_reminder=manual_evaluation_reminder(prepared.config, **labels),
                             viewer_enabled=(False if viewer_disabled else None))
            if fed_role in ("worker", "local"):
                _validate_no_server_conflicts(args)
                from contextlib import nullcontext
                viewer_ctx = nullcontext()
            else:
                viewer_ctx = _training_viewer(args, config=config_dict)
            with viewer_ctx:
                if not getattr(args, "progress_json", False) and not getattr(args, "json", False) and not getattr(args, "quiet", False):
                    exp_name = config_dict.get("name") if isinstance(config_dict, dict) else (target_path.stem if target_path else args.run_dir.name)
                    train_sec = (config_dict.get("training") or config_dict.get("train") or {}) if isinstance(config_dict, dict) else {}
                    dev = "cpu" if is_cpu_override else train_sec.get("device", "cuda")
                    dashboard_url = getattr(args, "_dashboard_url", None)
                    execution = (getattr(prepared, 'profile', None) or {}).get('execution')
                    header_kwargs = {"execution": execution, "host": getattr(args, 'server_host', None)}
                    if fed_cfg is not None:
                        header_kwargs["federated"] = fed_cfg
                    if mirror_cfg is not None:
                        header_kwargs["mirror"] = mirror_cfg
                    _print_training_header(args.run_dir, exp_name or str(args.run_dir.name), dev, dashboard_url,
                                           **header_kwargs)
                is_tty = bool(getattr(output.stdout.original, "isatty", lambda: False)()) if output and hasattr(output, "stdout") else False
                is_profiled = getattr(prepared, "profile", None) is not None
                human_footer = (not is_resume_cmd and not is_profiled or is_tty) and not getattr(args, "progress_json", False) and not getattr(args, "json", False) and not getattr(args, "quiet", False)
                run_manifest = prepared.run(on_event=output.progress)
                dash_footer = getattr(args, "_dashboard_url", None) or ("headless (viewer disabled)" if (args.no_server or suppress_local_viewer) else None)
                output.result(run_manifest, run_dir=args.run_dir, human=human_footer, dashboard_url=dash_footer)
        elif args.command == "join":
            import uuid
            from .federated.config import (
                DEFAULT_TOKEN_ENV,
                _validate_master_uri,
                _validate_tls_pin,
            )

            master_uri = _validate_master_uri(args.master_uri)
            tls_pin = None if args.tls_pin is None else _validate_tls_pin(args.tls_pin, "--pin")
            if "?pin=" in master_uri and tls_pin is not None:
                uri_pin = master_uri.split("?pin=", 1)[1]
                if uri_pin != tls_pin:
                    raise ValueError(
                        f"Conflicting TLS pins between master_uri ({uri_pin}) and --pin ({tls_pin})"
                    )

            join_run_dir = Path(args.run_dir) if args.run_dir is not None else (Path("runs") / f"worker-{uuid.uuid4().hex[:8]}")
            eff_token = args.token
            if eff_token is None:
                env_token = os.environ.get(DEFAULT_TOKEN_ENV)
                if env_token and env_token.strip():
                    eff_token = env_token

            fed_ov: dict[str, object] = {}
            if args.heartbeat is not None:
                fed_ov["heartbeat_interval"] = args.heartbeat
            if args.reconnect_max is not None:
                fed_ov["reconnect_max_seconds"] = args.reconnect_max
            if getattr(args, "async_sync", None) is not None:
                fed_ov["async_sync"] = args.async_sync
            if getattr(args, "reverse_merge_alpha", None) is not None:
                fed_ov["reverse_merge_alpha"] = args.reverse_merge_alpha
            if getattr(args, "max_overlap_steps", None) is not None:
                fed_ov["max_overlap_steps"] = args.max_overlap_steps
            if getattr(args, "wire_compression", None) is not None:
                fed_ov["wire_compression"] = args.wire_compression
            if getattr(args, "quic_streams", None) is not None:
                fed_ov["quic_streams"] = args.quic_streams
            if getattr(args, "quic_fallback", None) is not None:
                fed_ov["quic_fallback"] = args.quic_fallback

            from .federated.worker import join_federated_swarm

            join_kwargs = {
                "token": eff_token,
                "tls_pin": tls_pin,
                "devices": args.devices,
                "device": args.device,
                "batch_size": args.batch_size,
                "precision": args.precision,
                "data_root": args.data_root,
                "label": args.label,
                "max_round_seconds": args.max_round_seconds,
                "sync_every_steps": args.sync_every,
                "federated_overrides": (fed_ov or None),
                "trust_remote_config": bool(args.trust_remote_config),
                "max_seconds": args.max_seconds,
                "stop_after_steps": args.stop_after_steps,
            }
            if getattr(args, "strategy", None) is not None:
                join_kwargs["strategy"] = args.strategy
            if getattr(args, "island_sync_every", None) is not None:
                if (args.strategy is None or args.strategy == "gradient_allreduce") and args.island_sync_every != 1:
                    raise ValueError(
                        "gradient_allreduce requires --island-sync-every 1; "
                        "pass --strategy parameter_average or pseudo_gradient for intra-island local SGD"
                    )
                join_kwargs["island_sync_every"] = args.island_sync_every
            if getattr(args, "quiet", False):
                join_kwargs["quiet"] = True
            receipt = join_federated_swarm(
                master_uri,
                join_run_dir,
                **join_kwargs,
            )
            if getattr(args, "json", False):
                _print_json(receipt)
            elif not getattr(args, "quiet", False):
                if isinstance(receipt, dict):
                    wid = receipt.get("worker_id", "?")
                    reason = receipt.get("exit_reason", receipt.get("status", "completed"))
                    l_steps = receipt.get("local_steps", receipt.get("total_local_steps", 0))
                    syncs = receipt.get("syncs", receipt.get("sync_count", 0))
                    print(f"Worker {wid} finished ({reason}): local_steps={l_steps}, syncs={syncs}, run_dir={join_run_dir}")
                else:
                    print(receipt)
        elif args.command == "sample":
            raw_inputs = getattr(args, "inputs", None) or []
            parsed_inputs = None
            if raw_inputs:
                if len(raw_inputs) == 1 and "=" not in raw_inputs[0]:
                    val = raw_inputs[0].strip()
                    if val.startswith(("{", "[")):
                        try:
                            parsed_inputs = json.loads(val)
                        except Exception:
                            parsed_inputs = val
                    elif Path(val).is_file() and Path(val).suffix.lower() == ".json":
                        try:
                            parsed_inputs = json.loads(Path(val).read_text(encoding="utf-8"))
                        except Exception:
                            parsed_inputs = Path(val)
                    else:
                        parsed_inputs = Path(val) if Path(val).is_file() else val
                else:
                    parsed_inputs = {}
                    for item in raw_inputs:
                        if "=" not in item:
                            raise ValueError(
                                f"Invalid --input '{item}'; expected KEY=PATH or KEY=JSON when multiple --input flags are given"
                            )
                        k, v = item.split("=", 1)
                        k = k.strip()
                        v = v.strip()
                        if not k or not v:
                            raise ValueError(f"Invalid --input '{item}'; expected non-empty KEY=PATH")
                        if v.startswith(("{", "[")):
                            try:
                                parsed_inputs[k] = json.loads(v)
                            except Exception:
                                parsed_inputs[k] = v
                        elif Path(v).is_file() and Path(v).suffix.lower() == ".json":
                            try:
                                parsed_inputs[k] = json.loads(Path(v).read_text(encoding="utf-8"))
                            except Exception:
                                parsed_inputs[k] = Path(v)
                        elif Path(v).is_file():
                            parsed_inputs[k] = Path(v)
                        else:
                            parsed_inputs[k] = v

            target_raw = args.run_dir
            target_p = Path(target_raw) if target_raw is not None else None
            if (
                target_p is not None
                and target_p.is_dir()
                and (target_p / "model.pt").is_file()
                and not (target_p / "manifest.json").is_file()
            ):
                target_p = target_p / "model.pt"
            is_pt_bundle = bool(target_p and (str(target_p).lower().endswith(".pt") or (target_p.is_file() and target_p.suffix.lower() == ".pt")))

            if is_pt_bundle:
                if not target_p.is_file():
                    raise FileNotFoundError(f"Bundle file not found: {target_p}")
                bundle_cfg = None
                eff_seed = args.seed
                if eff_seed is None or getattr(args, "sampler", None):
                    try:
                        import torch
                        state = torch.load(target_p, map_location="cpu", weights_only=True)
                        cfg = state.get("config", {}) if isinstance(state, dict) else {}
                        if isinstance(cfg, dict):
                            bundle_cfg = cfg
                            if eff_seed is None:
                                s_cfg = (cfg.get("sampling") or cfg.get("sample") or {})
                                eff_seed = s_cfg.get("seed") if isinstance(s_cfg, dict) else None
                    except Exception:
                        pass
                if eff_seed is None or not isinstance(eff_seed, int):
                    eff_seed = 42

                s = hg.sample(
                    target_p,
                    count=args.count or 16,
                    seed=eff_seed,
                    output=args.output,
                    inputs=parsed_inputs,
                    checkpoint=getattr(args, "checkpoint", None),
                    default_image_png=True,
                    device=getattr(args, "device", None),
                    output_dir=getattr(args, "output_dir", None),
                )
                view_path = None
                if getattr(args, "sampler", None):
                    view_obj = hg.view(s, args.sampler, run=bundle_cfg if bundle_cfg is not None else target_p)
                    if not hasattr(view_obj, "save"):
                        raise TypeError(f"sampler {args.sampler!r} returned {type(view_obj).__name__}, "
                                        "which has no save(path) to write it with")
                    view_out = _sampler_output_path(s.path, args.sampler, view_obj)
                    view_path = view_obj.save(view_out) or view_out
                if getattr(args, "json", False):
                    result = {"sample": str(s.path), "path": str(s.path)}
                    if view_path is not None:
                        result["view"] = str(view_path)
                    _print_json(result)
                else:
                    print(s.path)
                    if view_path is not None:
                        print(view_path)
            else:
                resolved_run = hg.resolve_run_target(target_raw)
                eff_seed = args.seed
                if eff_seed is None:
                    manifest_p = resolved_run / "manifest.json"
                    if manifest_p.is_file():
                        try:
                            m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
                            cfg = m_data.get("config", {}) if isinstance(m_data.get("config"), dict) else {}
                            s_cfg = (cfg.get("sampling") or cfg.get("sample") or {}) if isinstance(cfg, dict) else {}
                            eff_seed = s_cfg.get("seed") if isinstance(s_cfg, dict) else None
                        except Exception:
                            pass
                    if eff_seed is None:
                        recipe_p = resolved_run / "recipe.toml"
                        if recipe_p.is_file():
                            try:
                                import tomllib
                                r_data = tomllib.loads(recipe_p.read_text(encoding="utf-8"))
                                s_cfg = (r_data.get("sampling") or r_data.get("sample") or {}) if isinstance(r_data, dict) else {}
                                eff_seed = s_cfg.get("seed") if isinstance(s_cfg, dict) else None
                            except Exception:
                                pass
                if eff_seed is None or not isinstance(eff_seed, int):
                    eff_seed = 42

                s = hg.sample(
                    resolved_run,
                    count=args.count or 16,
                    seed=eff_seed,
                    inputs=parsed_inputs,
                    output=args.output,
                    checkpoint=getattr(args, "checkpoint", None),
                    default_image_png=True,
                    device=getattr(args, "device", None),
                    output_dir=getattr(args, "output_dir", None),
                )
                view_path = None
                if getattr(args, "sampler", None):
                    view_obj = hg.view(s, args.sampler, run=resolved_run)
                    if not hasattr(view_obj, "save"):
                        raise TypeError(f"sampler {args.sampler!r} returned {type(view_obj).__name__}, "
                                        "which has no save(path) to write it with")
                    view_out = _sampler_output_path(s.path, args.sampler, view_obj)
                    # A custom save() may return None; the file is still at view_out.
                    view_path = view_obj.save(view_out) or view_out
                if getattr(args, "json", False):
                    result = {"sample": str(s.path), "path": str(s.path)}
                    if view_path is not None:
                        result["view"] = str(view_path)
                    _print_json(result)
                else:
                    print(s.path)
                    if view_path is not None:
                        print(view_path)
        elif args.command == "queue":
            from .queue import (
                queue_add,
                queue_ls,
                queue_status,
                queue_stop,
                queue_clear,
                queue_run,
                install_service as queue_install_service,
                format_queue_table,
                format_queue_status,
            )
            if getattr(args, "queue_command", None) is None:
                args.queue_command = "status"
                if not hasattr(args, "job_id"):
                    args.job_id = None
                if not hasattr(args, "lines"):
                    args.lines = 20
                if not hasattr(args, "json"):
                    args.json = False
                if not hasattr(args, "queue_file"):
                    args.queue_file = None

            if args.queue_command == "add":
                res = queue_add(
                    args.model_file,
                    devices=args.devices,
                    run_dir=args.run_dir,
                    name=args.name,
                    steps=getattr(args, "steps", None),
                    sets=getattr(args, "sets", None),
                    no_web=getattr(args, "no_web", False),
                    wait=args.wait,
                    queue_file=getattr(args, "queue_file", None),
                )
                if getattr(args, "json", False):
                    _print_json(res)
                else:
                    print(f"Enqueued {res['id']}: {res['name']} (devices: {res.get('devices') or 'default'}, status: {res['status']})")
            elif args.queue_command == "ls":
                jobs = queue_ls(status_filter=getattr(args, "status", None), queue_file=getattr(args, "queue_file", None))
                if getattr(args, "json", False):
                    _print_json(jobs)
                else:
                    print(format_queue_table(jobs))
            elif args.queue_command == "status":
                st = queue_status(job_id=getattr(args, "job_id", None), queue_file=getattr(args, "queue_file", None), lines=getattr(args, "lines", 20))
                if getattr(args, "json", False):
                    _print_json(st)
                else:
                    print(format_queue_status(st))
            elif args.queue_command in {"stop", "clear"}:
                stop_all = getattr(args, "all", False) or (args.queue_command == "clear")
                job_id = getattr(args, "job_id", None)
                if not job_id and not stop_all:
                    raise ValueError("Specify a job_id to stop (e.g. `hypergan queue stop <job_id>`) or pass `--all`.")
                res = queue_stop(job_id=job_id, stop_all=stop_all, queue_file=getattr(args, "queue_file", None))
                if getattr(args, "json", False):
                    _print_json(res)
                else:
                    print(res["message"])
            elif args.queue_command == "run":
                is_json = bool(getattr(args, "json", False))
                return queue_run(
                    devices=args.devices,
                    poll_interval=args.poll_interval,
                    once=args.once,
                    no_web=getattr(args, "no_web", False),
                    queue_file=getattr(args, "queue_file", None),
                    json_output=is_json,
                )
            elif args.queue_command == "install-service":
                path, instructions = queue_install_service(
                    devices=args.devices,
                    name=args.name,
                    dry_run=args.dry_run,
                )
                print(instructions)
    except KeyboardInterrupt:
        if getattr(args, "json", False):
            envelope = {
                "ok": False,
                "error": {
                    "type": "KeyboardInterrupt",
                    "message": "interrupted",
                    "details": {},
                },
            }
            print(json.dumps(envelope, indent=2), file=sys.stdout)
        else:
            print("error: interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, KeyError, argparse.ArgumentTypeError) as exc:
        if _debug(args):
            import traceback
            traceback.print_exc(file=sys.stderr)
        if getattr(args, "json", False):
            envelope = _format_error_envelope(exc)
            print(json.dumps(envelope, indent=2), file=sys.stdout)
        else:
            if isinstance(exc, ModuleNotFoundError) and exc.name and exc.name.split(".")[0] in {"torch", "particlegan", "numpy"}:
                print("error: training dependencies are missing; install 'hypergan[train]' in this environment", file=sys.stderr)
            elif isinstance(exc, ModuleNotFoundError) and exc.name and exc.name.split(".")[0] in {"starlette", "uvicorn"}:
                print(f"error: web/mirror serving dependencies are missing ({exc.name}); install 'hypergan[web]' in this environment", file=sys.stderr)
            else:
                print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _debug(args):
    return bool(getattr(args, "debug", False)) or os.environ.get("HYPERGAN_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    raise SystemExit(main())
