"""Public train/resume routing with torch-free validation before local viewing.

Recipes select the native device. Explicit profiles select fixed-topology
replication; deadlines are attempt policy, never numerical checkpoint identity.
Use a Python main guard when selecting a replicated profile.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .config import config_values, fingerprint, load_config, resolve_config, resume_compatible
from .model_file import ConfigError
from .previews import sample_name
from .execution_profiles import MAX_PROFILE_BYTES, load_execution_profile, profile_from_execution, resolve_execution_profile
from .main_guard import require_main_guard
from .metric_plugins import enabled_custom

PROFILE_NAMES = ('cpu-single', 'cpu-replicated-gloo', 'cuda-replicated-nccl')
SERVICE_TIMEOUTS = ('startup_timeout', 'command_timeout', 'collective_timeout',
                    'total_timeout', 'observer_timeout', 'preview_timeout')
MAX_METADATA_BYTES = 16 * 1024 * 1024
# Where this node joins this launch; distributed checkpoint topology omits them too.
PER_LAUNCH_KEYS = ('node_rank', 'rendezvous')
_LOCAL_LAUNCH_KEYS = (
    'profile',
    'progress_every',
    'progress_json',
    'no_server',
    'server',
    'server_port',
    'server_host',
    'auth',
    'public_origin',
    'open_browser',
    'viewer_dev',
)


def _read_metadata(path):
    with Path(path).open('rb') as stream:
        payload = stream.read(MAX_METADATA_BYTES + 1)
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError('Run/checkpoint metadata exceeds its byte bound')
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError('Run/checkpoint metadata must be a JSON object')
    return value


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _same_topology(exec_a, exec_b):
    if exec_a is None and exec_b is None:
        return True
    if exec_a is None or exec_b is None:
        return False
    keys = set(exec_a.keys()) | set(exec_b.keys())
    for k in keys:
        if k in ('node_rank', 'rendezvous'):
            continue
        if not _same(exec_a.get(k), exec_b.get(k)):
            return False
    return True


def _differences(current, original):
    """Name the resolved top-level sections that differ, including defaulted fields."""
    keys = sorted(set(current) | set(original))
    return [key for key in keys if not _same(current.get(key), original.get(key))]


def _training_config(config_path, steps=None):
    config = load_config(config_path)
    if steps is not None:
        # load_config re-resolves and keeps the retention, launch and source tables.
        config = load_config({**config, 'training': {**config['training'], 'steps': steps}})
    return config


def _profile(value, config):
    if value is None:
        return None
    if isinstance(value, str) and value in PROFILE_NAMES:
        return resolve_execution_profile({'schema_version': 1, 'execution': {'name': value}}, config)
    if isinstance(value, (str, Path)):
        return load_execution_profile(value, config)
    from .execution_preflight import _resolve_profile
    return _resolve_profile(value, config)


def _execution(profile):
    if profile is None or profile['execution']['name'] == 'cpu-single':
        return None
    return profile['execution']


def _numerical_identity(execution):
    """An execution table without its per-launch keys, as checkpoints record it."""
    if not isinstance(execution, dict):
        return execution
    return {key: value for key, value in execution.items() if key not in PER_LAUNCH_KEYS}


def _is_follower(profile=None, config=None):
    """Whether an explicit profile or environment runs a follower node (node_rank > 0).

    Node 0 alone owns a shared run's manifest, checkpoints and resume selection,
    so a follower checks none of them: it mirrors node 0's command stream.
    """
    if profile is not None and config is not None:
        if isinstance(profile, str) and profile in PROFILE_NAMES:
            return False
        try:
            execution = _execution(_profile(profile, config))
            if execution is not None and execution.get('node_rank', 0) > 0:
                return True
        except Exception:
            pass
    if isinstance(profile, dict):
        exec_cfg = profile.get('execution', {})
        if isinstance(exec_cfg, dict) and (exec_cfg.get('node_rank', 0) > 0 or exec_cfg.get('rank', 0) > 0):
            return True
    for env_key in ('NODE_RANK', 'GROUP_RANK', 'SLURM_NODEID'):
        val = os.environ.get(env_key)
        if val is not None:
            try:
                if int(val) > 0:
                    return True
            except (ValueError, TypeError):
                pass
    return False


def _policy(profile, service_policy):
    if service_policy is not None and not isinstance(service_policy, dict):
        raise ValueError('service_policy must be a dictionary of replicated deadlines')
    if _execution(profile) is None:
        if service_policy:
            raise ValueError('Service timeout options require a replicated execution profile')
        return None
    from .replicated_execution import _policy as resolve_policy
    return resolve_policy(profile, service_policy)


def _validate_saved_checkpoint_topology(topology):
    if not isinstance(topology, dict) or topology.get('name') not in PROFILE_NAMES[1:]:
        raise ValueError('Resume checkpoint numerical execution identity differs from valid topology schema')
    for key in ('world_size', 'accumulation_steps', 'nodes', 'ranks_per_node',
                'global_batch_size', 'local_batch_size', 'microbatch_size'):
        if key in topology:
            val = topology[key]
            if type(val) is not int or isinstance(val, bool) or val < 1:
                raise ValueError('Resume checkpoint numerical execution identity differs from valid topology schema')


def _checkpoint(run_dir, checkpoint, manifest, execution, total_steps, current_config=None, raw_profile=None, *args, **kwargs):
    """Pin a complete generation across checkpoints/ and distributed-checkpoints/ without torch.

    The adapter validates all payload bytes, runtime, data and implementation
    during restore, under the run lock and before publishing a new attempt.
    """
    from .checkpoints import resolve_resume_checkpoint_dir
    target, pointer = resolve_resume_checkpoint_dir(run_dir, checkpoint, run_manifest=manifest)
    info = _read_metadata(target / 'manifest.json')
    if type(info.get('schema_version')) is not int or info['schema_version'] not in (1, 2):
        raise ValueError('Unsupported training checkpoint schema')
    if type(info.get('step')) is not int or not 0 <= info['step'] <= total_steps:
        raise ValueError('Checkpoint step is outside the original schedule')
    if pointer is not None and (type(pointer.get('step')) is not int or pointer['step'] != info['step']):
        raise ValueError('Checkpoint pointer step differs from generation')
    allowed_kinds = (
        ('hypergan-distributed-training-checkpoint',)
        if target.parent.name == 'distributed-checkpoints'
        else ('hypergan-training-checkpoint', 'hypergan-distributed-training-checkpoint')
    )
    if info.get('kind') not in allowed_kinds:
        raise ValueError(f'Unsupported or mismatched training checkpoint kind {info.get("kind")!r}')
    if info['kind'] == 'hypergan-training-checkpoint' and info['schema_version'] != 1:
        raise ValueError('Unsupported training checkpoint schema')
    if info.get('run_id') != manifest['run_id']:
        raise ValueError('Checkpoint belongs to a different run')
    is_dist_ckpt = info['kind'] == 'hypergan-distributed-training-checkpoint'
    identity = info.get('identity', {}) if is_dist_ckpt else info
    if not isinstance(identity, dict):
        raise ValueError('Resume checkpoint configuration differs from the run manifest')
    if identity.get('config_sha256') != manifest['config_sha256']:
        saved_config = identity.get('config')
        ref_config = (
            manifest['config']
            if isinstance(manifest.get('config'), dict) and manifest['config']
            else current_config
        )
        if (
            not isinstance(saved_config, dict)
            or not isinstance(ref_config, dict)
            or not resume_compatible(
                ref_config,
                saved_config,
                allow_device_change=True,
                allow_batch_size_change=True,
            )
            or fingerprint(saved_config) != identity.get('config_sha256')
        ):
            raise ValueError('Resume checkpoint configuration differs from the run manifest')
    from .checkpoint_compatibility import validate_checkpoint_compatibility
    validate_checkpoint_compatibility(identity)
    if is_dist_ckpt:
        _validate_saved_checkpoint_topology(identity.get('topology'))
        if execution and raw_profile is None:
            topology = identity.get('topology', {})
            if not isinstance(topology, dict):
                raise ValueError('Resume checkpoint numerical execution identity differs from the run manifest')
            exec_num = _numerical_identity(execution)
            if (topology.get('accumulation_steps') or 1) != (exec_num.get('accumulation_steps') or 1):
                raise ValueError('Resume checkpoint numerical execution identity differs from the run manifest')
            if topology.get('name') != exec_num.get('name'):
                raise ValueError('Resume checkpoint numerical execution identity differs from the run manifest')
            if topology.get('world_size') == exec_num.get('world_size'):
                if any(not _same(topology.get(key), value) for key, value in exec_num.items()):
                    raise ValueError('Resume checkpoint numerical execution identity differs from the run manifest')
    if info.get('event_boundary') is None:
        raise ValueError('Controller checkpoint requires a durable event boundary')
    from .run_state import validate_event_boundary
    validate_event_boundary(run_dir, info)
    return target


def detect_cluster_environment() -> dict:
    """Auto-detect multi-node cluster settings from Slurm and torchrun environment variables."""
    detected = {}
    # Nodes: SLURM_NNODES, NNODES
    nodes_raw = os.environ.get("SLURM_NNODES") or os.environ.get("NNODES")
    if nodes_raw:
        try:
            val = int(nodes_raw)
            if val >= 1:
                detected["nodes"] = val
        except ValueError:
            pass

    # Node Rank: SLURM_NODEID, NODE_RANK, GROUP_RANK
    rank_raw = os.environ.get("SLURM_NODEID") or os.environ.get("NODE_RANK") or os.environ.get("GROUP_RANK")
    if rank_raw:
        try:
            val = int(rank_raw)
            if val >= 0:
                detected["node_rank"] = val
        except ValueError:
            pass

    # Rendezvous: MASTER_ADDR and MASTER_PORT
    master_addr = os.environ.get("MASTER_ADDR")
    if master_addr:
        master_port = os.environ.get("MASTER_PORT", "29500")
        detected["rendezvous"] = f"tcp://{master_addr}:{master_port}"

    return detected



def _sync_prior_device(config):
    if not isinstance(config, dict):
        return
    dev = config.get("training", {}).get("device")
    if isinstance(dev, str) and dev:
        prior_args = config.get("prior", {}).get("args")
        if isinstance(prior_args, dict) and "device" in prior_args:
            prior_args["device"] = dev


def _requests_single_device(*, devices=None, device=None, nodes=None, strategy=None, sync_every=None, context_path=None):
    """True when explicit CLI/API arguments request single-device execution rather than inheriting saved replication."""
    cluster_env = detect_cluster_environment()
    eff_nodes = int(nodes) if nodes is not None else int(cluster_env.get("nodes") or 1)
    if eff_nodes > 1 or strategy is not None or (sync_every is not None and int(sync_every) > 1):
        return False
    if devices is not None:
        from .workspace import find_workspace, load_workspace, resolve_device_aliases
        ws_path = None
        for cand in (os.environ.get("HYPERGAN_WORKSPACE"), context_path, Path.cwd()):
            if cand is not None:
                try:
                    p = Path(cand)
                    ws_path = p if (p.is_file() and p.name == "hypergan.toml") else find_workspace(p)
                    if ws_path:
                        break
                except Exception:
                    pass
        ws_data = load_workspace(ws_path) if ws_path else {}
        resolved = resolve_device_aliases(devices, ws_data)
        dev_list = [d.strip() for d in (resolved if isinstance(resolved, list) else str(resolved).split(",")) if d.strip()]
        return len(dev_list) == 1
    if device is not None:
        return True
    return False


def _apply_execution_options(
    devices=None,
    device=None,
    nodes=None,
    node_rank=None,
    rendezvous=None,
    strategy=None,
    sync_every=None,
    config=None,
    profile=None,
    context_path=None,
):
    if device is not None:
        if isinstance(config, dict) and "training" in config:
            config["training"]["device"] = device
        elif isinstance(config, dict):
            config.setdefault("training", {})["device"] = device
        _sync_prior_device(config)
    cli_devices = devices
    cli_nodes = nodes
    cli_node_rank = node_rank
    cli_rendezvous = rendezvous
    cli_strategy = strategy
    cli_sync_every = sync_every
    from .workspace import find_workspace, load_workspace, resolve_device_aliases
    env_ws = os.environ.get("HYPERGAN_WORKSPACE")
    source_p = config.get("_source_path") if isinstance(config, dict) else None
    ws_path = None
    for cand in (env_ws, source_p, context_path, Path.cwd()):
        if cand is not None:
            try:
                p = Path(cand)
                if p.is_file() and p.name == "hypergan.toml":
                    ws_path = p
                else:
                    ws_path = find_workspace(p)
                if ws_path:
                    break
            except Exception:
                pass
    ws_data = load_workspace(ws_path) if ws_path else {}

    # 4-tier precedence: CLI > Env > TOML > Defaults
    cluster_env = detect_cluster_environment()

    # 1. nodes
    if nodes is None:
        nodes = cluster_env.get("nodes")
    if nodes is None and isinstance(config, dict):
        nodes = config.get("run", {}).get("nodes")
    if nodes is None and ws_data:
        nodes = ws_data.get("run", {}).get("nodes")
    if nodes is None:
        nodes = 1
    else:
        nodes = int(nodes)

    # 2. node_rank
    if node_rank is None:
        node_rank = cluster_env.get("node_rank")
    if node_rank is None and isinstance(config, dict):
        node_rank = config.get("run", {}).get("node_rank")
    if node_rank is None and ws_data:
        node_rank = ws_data.get("run", {}).get("node_rank")
    if node_rank is None:
        node_rank = 0
    else:
        node_rank = int(node_rank)

    # 3. rendezvous
    if rendezvous is None:
        rendezvous = cluster_env.get("rendezvous")
    if rendezvous is None and isinstance(config, dict):
        rendezvous = config.get("run", {}).get("rendezvous")
    if rendezvous is None and ws_data:
        rendezvous = ws_data.get("run", {}).get("rendezvous")
    if rendezvous is None and nodes == 1:
        rendezvous = "file://"

    # 4. strategy
    if strategy is None and isinstance(config, dict):
        strategy = config.get("aggregation", {}).get("strategy", config.get("run", {}).get("strategy"))
    if strategy is None and ws_data:
        strategy = ws_data.get("aggregation", {}).get("strategy", ws_data.get("run", {}).get("strategy"))
    if strategy is None:
        strategy = "gradient_allreduce"

    # 5. sync_every
    if sync_every is None and isinstance(config, dict):
        sync_every = (
            config.get("aggregation", {}).get("sync_every_steps")
            or config.get("aggregation", {}).get("sync_every")
            or config.get("run", {}).get("sync_every_steps")
            or config.get("run", {}).get("sync_every")
        )
    if sync_every is None and ws_data:
        sync_every = (
            ws_data.get("aggregation", {}).get("sync_every_steps")
            or ws_data.get("aggregation", {}).get("sync_every")
            or ws_data.get("run", {}).get("sync_every_steps")
            or ws_data.get("run", {}).get("sync_every")
        )
    if sync_every is None:
        sync_every = 1
    else:
        sync_every = int(sync_every)

    # 6. devices
    if device is not None and devices is None:
        if isinstance(config, dict) and "training" in config:
            config["training"]["device"] = device

    if devices is None:
        if isinstance(config, dict):
            devices = config.get("run", {}).get("devices")
    if devices is None and ws_data:
        devices = ws_data.get("run", {}).get("devices")

    dev_list = []
    if devices is not None:
        resolved = resolve_device_aliases(devices, ws_data)
        dev_list = [d.strip() for d in (resolved if isinstance(resolved, list) else resolved.split(",")) if d.strip()]
        dev_list = [d[5:] if d.lower().startswith("cuda:") else d for d in dev_list]

    local_ranks = len(dev_list) if dev_list else 1

    if len(dev_list) > 1:
        _set_visible_devices(",".join(dev_list))
        if isinstance(config, dict) and "training" in config:
            config["training"]["device"] = "cuda"
            _sync_prior_device(config)
    elif len(dev_list) == 1:
        if dev_list[0].lower() == "cpu":
            _set_visible_devices("", order=False)
            if isinstance(config, dict) and "training" in config:
                config["training"]["device"] = "cpu"
                _sync_prior_device(config)
        else:
            _set_visible_devices(dev_list[0])
            if isinstance(config, dict) and "training" in config:
                config["training"]["device"] = "cuda"
                _sync_prior_device(config)

    # Determine runtime name
    is_cpu = (
        (dev_list and dev_list[0].lower() == "cpu")
        or (isinstance(config, dict) and config.get("training", {}).get("device") == "cpu")
    )
    name = "cpu-replicated-gloo" if is_cpu else "cuda-replicated-nccl"

    explicit_single_device = (
        nodes == 1
        and cli_strategy is None
        and (cli_sync_every is None or int(cli_sync_every) <= 1)
        and (
            (cli_devices is not None and len(dev_list) == 1)
            or (device is not None and not dev_list)
        )
    )
    if explicit_single_device and profile is not None:
        prof_name_existing = (
            profile
            if isinstance(profile, str)
            else (
                profile.get("execution", {}).get("name")
                if isinstance(profile, dict) and isinstance(profile.get("execution"), dict)
                else None
            )
        )
        if prof_name_existing in ("cpu-replicated-gloo", "cuda-replicated-nccl"):
            profile = None

    # Dynamic profile synthesis if profile is None and multi-node or multi-GPU or DiLoCo is active
    is_replicated_needed = (
        not explicit_single_device
        and (nodes > 1 or local_ranks > 1 or strategy != "gradient_allreduce" or sync_every > 1)
    )

    if profile is None and is_replicated_needed:
        eff_local_ranks = local_ranks if (dev_list or nodes > 1) else 2
        if eff_local_ranks * nodes >= 2 or cli_strategy is not None or (cli_sync_every is not None and int(cli_sync_every) > 1):
            agg_dict = {
                "strategy": strategy,
                "sync_every_steps": sync_every,
                "outer_lr": float(config.get("aggregation", {}).get("outer_lr", 1.0)) if isinstance(config, dict) else 1.0,
                "outer_momentum": float(config.get("aggregation", {}).get("outer_momentum", 0.0)) if isinstance(config, dict) else 0.0,
            }
            exec_dict = {
                "name": name,
                "world_size": eff_local_ranks * nodes,
                "nodes": nodes,
                "node_rank": node_rank,
                "ranks_per_node": eff_local_ranks,
                "accumulation_steps": 1,
                "aggregation": agg_dict,
            }
            if rendezvous is not None:
                exec_dict["rendezvous"] = rendezvous
            profile = {
                "schema_version": 1,
                "execution": exec_dict,
                "aggregation": agg_dict,
            }
            if isinstance(config, dict) and "training" in config:
                config["training"]["device"] = "cpu" if is_cpu else "cuda"
                _sync_prior_device(config)
    elif profile is not None:
        has_cli_or_env_override = (
            cli_nodes is not None
            or cluster_env.get("nodes") is not None
            or cli_node_rank is not None
            or cluster_env.get("node_rank") is not None
            or cli_rendezvous is not None
            or cluster_env.get("rendezvous") is not None
            or len(dev_list) > 1
            or cli_strategy is not None
            or cli_sync_every is not None
        )
        if has_cli_or_env_override:
            if isinstance(profile, str) and profile in PROFILE_NAMES:
                eff_local_ranks = 1 if profile == "cpu-single" else (local_ranks if (dev_list or nodes > 1) else 2)
                profile = {
                    "schema_version": 1,
                    "execution": {
                        "name": profile,
                        "world_size": eff_local_ranks * nodes,
                        "nodes": nodes,
                        "node_rank": node_rank,
                        "ranks_per_node": eff_local_ranks,
                        "accumulation_steps": 1,
                        "aggregation": {
                            "strategy": strategy,
                            "sync_every_steps": sync_every,
                            "outer_lr": float(config.get("aggregation", {}).get("outer_lr", 1.0)) if isinstance(config, dict) else 1.0,
                            "outer_momentum": float(config.get("aggregation", {}).get("outer_momentum", 0.0)) if isinstance(config, dict) else 0.0,
                        },
                    },
                }
                if rendezvous is not None:
                    profile["execution"]["rendezvous"] = rendezvous
            elif isinstance(profile, dict) and "execution" in profile:
                profile = deepcopy(profile)
                old_exec = profile["execution"]
                old_nodes = old_exec.get("nodes", 1)
                old_world = old_exec.get("world_size", 1)
                old_rpn = old_exec.get("ranks_per_node")
                if type(old_rpn) is not int or old_rpn < 1:
                    old_rpn = (
                        max(1, old_world // max(1, old_nodes))
                        if type(old_world) is int and type(old_nodes) is int
                        else 1
                    )
                if cli_nodes is not None or cluster_env.get("nodes") is not None or len(dev_list) > 1:
                    new_nodes = nodes if (cli_nodes is not None or cluster_env.get("nodes") is not None) else old_nodes
                    new_rpn = len(dev_list) if len(dev_list) > 1 else old_rpn
                    new_world = new_rpn * new_nodes
                    profile["execution"]["nodes"] = new_nodes
                    profile["execution"]["ranks_per_node"] = new_rpn
                    profile["execution"]["world_size"] = new_world
                    if len(dev_list) > 1:
                        profile["execution"]["name"] = name
                    if (new_nodes, new_rpn, new_world) != (old_nodes, old_rpn, old_world):
                        for k in ("global_batch_size", "local_batch_size", "microbatch_size", "accumulation_algorithm"):
                            profile["execution"].pop(k, None)
                        profile.pop("preflight", None)
                if cli_node_rank is not None or cluster_env.get("node_rank") is not None:
                    profile["execution"]["node_rank"] = node_rank
                if cli_rendezvous is not None or cluster_env.get("rendezvous") is not None:
                    profile["execution"]["rendezvous"] = rendezvous
                if cli_strategy is not None or cli_sync_every is not None:
                    agg = profile.get("aggregation") or profile["execution"].get("aggregation") or {}
                    agg = deepcopy(agg)
                    if cli_strategy is not None:
                        agg["strategy"] = cli_strategy
                    if cli_sync_every is not None:
                        agg["sync_every_steps"] = cli_sync_every
                    if "aggregation" in profile:
                        profile["aggregation"] = agg
                    if "aggregation" in profile.get("execution", {}):
                        profile["execution"]["aggregation"] = deepcopy(agg)

    prof_name = (
        profile
        if isinstance(profile, str)
        else (profile.get("execution", {}).get("name") if isinstance(profile, dict) and isinstance(profile.get("execution"), dict) else None)
    )
    if prof_name == "cuda-replicated-nccl" and isinstance(config, dict):
        cur_dev = str(config.get("training", {}).get("device") or "")
        if cur_dev.startswith("cuda:"):
            config["training"]["device"] = "cuda"
            _sync_prior_device(config)

    return profile, devices


def _apply_devices(devices, config, profile, context_path):
    return _apply_execution_options(devices=devices, config=config, profile=profile, context_path=context_path)


def _set_visible_devices(value, *, order=True):
    """Mask GPUs for this process; refuse once CUDA has read the old mask."""
    value = str(value).strip()
    if value and os.environ.get("CUDA_VISIBLE_DEVICES") != value:
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            raise ValueError(f"Cannot select devices {value!r}: CUDA is already initialized in this "
                             "process, so CUDA_VISIBLE_DEVICES no longer applies. Pass devices before any "
                             "CUDA use, or set CUDA_VISIBLE_DEVICES before starting Python.")
    if order and value:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = value


def _extract_profile_federated(profile):
    """Extract an optional raw [federated] table from an execution profile dict or TOML path."""
    if profile is None:
        return None
    if isinstance(profile, dict):
        return profile.get('federated')
    if isinstance(profile, str) and profile in PROFILE_NAMES:
        return None
    if isinstance(profile, (str, Path)):
        path = Path(profile)
        with path.open('rb') as source:
            data = source.read(MAX_PROFILE_BYTES + 1)
        if len(data) > MAX_PROFILE_BYTES:
            raise ValueError(f'Execution profile exceeds {MAX_PROFILE_BYTES} bytes: {path}')
        try:
            values = tomllib.loads(data.decode('utf-8'))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError(f'Invalid execution profile TOML in {path}: {exc}') from exc
        if isinstance(values, dict):
            return values.get('federated')
    return None


def _load_saved_federated_config(run_dir, manifest=None, checkpoint=None):
    """Load persisted non-secret FederatedConfig dict from checkpoint federated_state.json or manifest."""
    from .federated.config import sanitize_saved_federated_config

    saved_raw = None
    if run_dir is not None:
        run_path = Path(run_dir)
        if run_path.is_dir():
            ckpt_dir = None
            try:
                from .checkpoints import resolve_resume_checkpoint_dir
                ckpt_dir, _ = resolve_resume_checkpoint_dir(run_path, checkpoint, run_manifest=manifest)
            except Exception:
                ckpt_dir = None
            if ckpt_dir is not None:
                fed_state_path = Path(ckpt_dir) / 'federated_state.json'
                if fed_state_path.is_file():
                    try:
                        fed_state = _read_metadata(fed_state_path)
                        fc = fed_state.get('federated_config')
                        if isinstance(fc, dict) and fc:
                            saved_raw = fc
                    except Exception:
                        pass
    if saved_raw is None and isinstance(manifest, dict):
        mfed = manifest.get('federated')
        if isinstance(mfed, dict):
            fc = mfed.get('config')
            if isinstance(fc, dict) and fc:
                saved_raw = fc
            elif mfed.get('role') == 'master':
                saved_raw = {
                    k: v for k, v in mfed.items()
                    if v is not None and k not in ('token', 'tls_pin')
                }
    return sanitize_saved_federated_config(saved_raw)


def _resolve_federated_options(config, profile, federated, saved_federated=None):
    """Resolve FederatedConfig from saved run policy, profile [federated], config [federated], and explicit overrides."""
    profile_fed = _extract_profile_federated(profile)
    config_fed = config.get('federated') if isinstance(config, dict) else None
    if saved_federated is None and profile_fed is None and config_fed is None and federated is None:
        return None

    from .federated.config import FederatedConfig, resolve_federated_config, sanitize_saved_federated_config

    if isinstance(federated, FederatedConfig):
        return resolve_federated_config(federated)
    if federated is not None and not isinstance(federated, dict):
        raise ValueError(
            f'federated configuration must be a dict, FederatedConfig, or None, got {type(federated).__name__}'
        )

    def _to_table(value, source_name):
        if value is None:
            return None
        if isinstance(value, FederatedConfig):
            return value.to_dict()
        if isinstance(value, dict):
            return dict(value)
        raise ValueError(f'{source_name} must be a table or FederatedConfig, got {type(value).__name__}')

    saved_table = sanitize_saved_federated_config(saved_federated) if saved_federated is not None else None
    prof_table = _to_table(profile_fed, 'profile.federated')
    cfg_table = _to_table(config_fed, 'config.federated')

    base = dict(saved_table) if saved_table is not None else None
    if prof_table is not None:
        if base is None:
            base = dict(prof_table)
        else:
            if (
                prof_table.get('transport') in ('quic', 'dual')
                and 'tls' not in prof_table
                and base.get('tls') == 'off'
            ):
                base.pop('tls', None)
            base.update(prof_table)
    if cfg_table is not None:
        if base is None:
            base = dict(cfg_table)
        else:
            defaults = FederatedConfig().to_dict()
            if (
                cfg_table.get('transport') in ('quic', 'dual')
                and 'tls' not in cfg_table
                and base.get('tls') == 'off'
            ):
                base.pop('tls', None)
            for key, value in cfg_table.items():
                if key not in base:
                    base[key] = value
                elif value is None or (key == 'islands' and not value):
                    continue
                elif value != defaults.get(key):
                    base[key] = value

    if (
        base is not None
        and isinstance(federated, dict)
        and federated.get('role') == 'local'
        and base.get('role') == 'master'
        and federated.get('bind') is None
    ):
        base.pop('bind', None)

    return resolve_federated_config(base, cli_overrides=federated)


def _resolve_local_islands(devices, fed_cfg, config, context_path):
    """Eagerly resolve and validate local federated island topology."""
    from .federated.config import parse_island_spec

    effective_devices = devices
    if effective_devices is None and not fed_cfg.islands and isinstance(config, dict):
        effective_devices = config.get('run', {}).get('devices')
    if effective_devices is not None and not fed_cfg.islands:
        has_semicolon = (
            (';' in effective_devices)
            if isinstance(effective_devices, str)
            else (isinstance(effective_devices, (list, tuple))
                  and any(isinstance(item, str) and ';' in item for item in effective_devices))
        )
        is_blank_str = isinstance(effective_devices, str) and not effective_devices.strip()
        if not has_semicolon and not is_blank_str:
            from .workspace import find_workspace, load_workspace, resolve_device_aliases

            ws_path = None
            env_ws = os.environ.get('HYPERGAN_WORKSPACE')
            source_p = config.get('_source_path') if isinstance(config, dict) else None
            for cand in (env_ws, source_p, context_path, Path.cwd()):
                if cand is not None:
                    try:
                        p = Path(cand)
                        ws_path = p if (p.is_file() and p.name == 'hypergan.toml') else find_workspace(p)
                        if ws_path:
                            break
                    except Exception:
                        pass
            ws_data = load_workspace(ws_path) if ws_path else {}
            if ws_data or (isinstance(effective_devices, str) and effective_devices.strip().lower() == 'auto'):
                effective_devices = resolve_device_aliases(effective_devices, ws_data)
    return parse_island_spec(effective_devices, fed_cfg.islands)


def _normalize_local_launch_options(local_launch_options, raw_profile, profile_has_federated):
    if local_launch_options is not None and not isinstance(local_launch_options, dict):
        raise ValueError('local_launch_options must be a dictionary')
    opts = {k: v for k, v in (local_launch_options or {}).items() if k in _LOCAL_LAUNCH_KEYS}
    if raw_profile is not None and not profile_has_federated and 'profile' not in opts:
        opts['profile'] = raw_profile
    return opts or None


def _normalize_mirror(mirror):
    """Validate and normalize an optional Master mirror configuration (Torch-free)."""
    if mirror is None:
        return None
    from .mirror.protocol import MirrorConfig

    if isinstance(mirror, str):
        cfg = MirrorConfig(url=mirror)
    elif isinstance(mirror, MirrorConfig):
        cfg = mirror
    else:
        raise ValueError(
            f'mirror configuration must be a MirrorConfig, URL string, or None, got {type(mirror).__name__}'
        )
    return cfg.validate(require_url=True, resolve_env=True)


@dataclass(frozen=True)
class PreparedExecution:
    """Validated routing; running rechecks config and checkpoint under controller ownership."""
    operation: str
    config: dict
    run_dir: Path
    config_path: object
    checkpoint: object
    steps: object
    profile: object
    service_policy: object
    controls: dict
    repeat_train: bool = False
    devices: object = None
    nodes: object = None
    node_rank: object = None
    rendezvous: object = None
    strategy: object = None
    sync_every: object = None
    device: object = None
    allow_device_change: bool = False
    allow_batch_size_change: bool = False
    allow_dependency_change: bool = False
    federated: object = None
    local_launch_options: object = None
    init_from: object = None
    init_checkpoint: object = None
    init_optimizers: str = 'auto'
    init_ema: str = 'checkpoint'
    init_strict_ambiguous: bool = False
    init_spec: object = None
    mirror: object = None

    def run(self, *, on_event=None):
        exec_cfg = _execution(self.profile)
        if exec_cfg is not None and exec_cfg.get('node_rank', 0) > 0:
            from .replicated_execution import run_follower
            return run_follower(self.config, self.run_dir, self.steps,
                                profile=self.profile, service_policy=self.service_policy)

        # Revalidate files/options before dispatch: preparation is not a lock and
        # caller code may have changed the config while starting the viewer.
        mirror_kw = {'mirror': self.mirror} if self.mirror is not None else {}
        if self.operation == 'train':
            current = prepare_train(self.config_path, self.run_dir, self.steps,
                profile=self.profile, service_policy=self.service_policy, devices=self.devices,
                device=self.device,
                nodes=self.nodes, node_rank=self.node_rank, rendezvous=self.rendezvous,
                strategy=self.strategy, sync_every=self.sync_every,
                federated=self.federated, local_launch_options=self.local_launch_options,
                init_from=self.init_from, init_checkpoint=self.init_checkpoint,
                init_optimizers=self.init_optimizers, init_ema=self.init_ema,
                init_strict_ambiguous=self.init_strict_ambiguous,
                **mirror_kw,
                **self.controls)
        else:
            current = prepare_resume(self.run_dir, self.checkpoint, self.config_path,
                steps=self.steps, _repeat_train=self.repeat_train,
                _allow_device_change=self.allow_device_change,
                _allow_batch_size_change=self.allow_batch_size_change,
                allow_dependency_change=self.allow_dependency_change,
                _init_spec=self.init_spec,
                profile=self.profile, service_policy=self.service_policy, devices=self.devices,
                device=self.device,
                nodes=self.nodes, node_rank=self.node_rank, rendezvous=self.rendezvous,
                strategy=self.strategy, sync_every=self.sync_every,
                federated=self.federated, local_launch_options=self.local_launch_options,
                **mirror_kw,
                **self.controls)
        if current.operation != self.operation:
            raise FileExistsError(f'Run directory appeared after training was prepared: {self.run_dir}')
        if fingerprint(current.config) != fingerprint(self.config) or not _same(_execution(current.profile), _execution(self.profile)):
            raise ValueError('Prepared numerical configuration or execution identity changed')
        if self.federated is not None and current.federated != self.federated:
            raise ValueError('Prepared federated configuration changed')
        if self.mirror is not None and current.mirror != self.mirror:
            raise ValueError('Prepared mirror configuration changed')
        if self.operation == 'train' and not _same(current.init_spec, self.init_spec):
            raise ValueError('Prepared --init-from weight-transfer source changed')
        if self.repeat_train and not _same(config_values(current.config), config_values(self.config)):
            raise ValueError('Prepared training configuration changed')

        fed_cfg = self.federated
        if fed_cfg is not None:
            fed_role = fed_cfg.role
            if fed_role == 'local':
                from .federated.local import run_federated_local

                if (
                    self.config_path is not None
                    and self.device is None
                    and not self.allow_device_change
                    and not self.allow_batch_size_change
                ):
                    config, steps = self.config_path, self.steps
                else:
                    config, steps = _launch_config(current.config, self.config_path), None
                local_opts = dict(self.local_launch_options or {})
                local_profile = local_opts.pop('profile', None)
                return run_federated_local(
                    config, self.run_dir, steps,
                    federated_config=fed_cfg,
                    devices=self.devices,
                    device=self.device,
                    profile=local_profile,
                    service_policy=self.service_policy,
                    allow_dependency_change=self.allow_dependency_change,
                    **mirror_kw,
                    **self.controls,
                    **local_opts,
                )

            inner_profile = self.profile if _execution(self.profile) is not None else None
            if (
                self.devices is None
                and self.device is None
                and not self.allow_device_change
                and not self.allow_batch_size_change
            ):
                config, steps = self.config_path, self.steps
            else:
                config, steps = _launch_config(current.config, self.config_path), None

            if fed_role == 'worker':
                from .federated.worker import run_federated_worker

                if config is None:
                    config, steps = _launch_config(current.config, self.config_path), None
                return run_federated_worker(
                    config, self.run_dir, steps,
                    federated_config=fed_cfg,
                    inner_profile=inner_profile,
                    service_policy=self.service_policy,
                    max_seconds=self.controls.get('max_seconds'),
                    stop_after_steps=self.controls.get('stop_after_steps'),
                )

            if self.operation == 'train' or self.controls.get('preview_every') or enabled_custom(current.config):
                require_main_guard('Previews and custom metrics')

            from .federated.master import resume_federated_master, run_federated_master

            if self.operation == 'train':
                return run_federated_master(
                    config, self.run_dir, steps,
                    federated_config=fed_cfg,
                    inner_profile=inner_profile,
                    service_policy=self.service_policy,
                    on_event=on_event,
                    **mirror_kw,
                    **self.controls,
                )
            return resume_federated_master(
                self.run_dir, self.checkpoint, config,
                federated_config=fed_cfg,
                inner_profile=inner_profile,
                service_policy=self.service_policy,
                steps=steps,
                require_same_config=self.repeat_train,
                allow_device_change=self.allow_device_change,
                allow_batch_size_change=self.allow_batch_size_change,
                allow_dependency_change=self.allow_dependency_change,
                on_event=on_event,
                **mirror_kw,
                **self.controls,
            )

        if self.operation == 'train' or self.controls.get('preview_every') or enabled_custom(current.config):
            # Fail before step 0 rather than at the first preview or metric job.
            require_main_guard('Previews and custom metrics')
        if _execution(self.profile) is None:
            from .training import train as run_train, resume as run_resume
            options = {}
        else:
            from .replicated_execution import run_train, run_resume
            options = {'profile': self.profile, 'service_policy': self.service_policy}
        if (
            self.devices is None
            and self.device is None
            and not self.allow_device_change
            and not self.allow_batch_size_change
        ):
            # The controller reloads config_path under the run lock and rejects late edits.
            config, steps = self.config_path, self.steps
        else:
            # A device or batch-size override exists in the prepared configuration, so run
            # exactly that (steps included); reloading config_path or manifest would drop it.
            config, steps = _launch_config(current.config, self.config_path), None
        if self.operation == 'train':
            if self.init_spec is not None:
                options = dict(options, init_spec=self.init_spec)
            return run_train(config, self.run_dir, steps,
                             on_event=on_event, **options, **mirror_kw, **self.controls)
        return run_resume(self.run_dir, self.checkpoint, config,
                          steps=steps, require_same_config=self.repeat_train,
                          allow_device_change=self.allow_device_change,
                          allow_batch_size_change=self.allow_batch_size_change,
                          allow_dependency_change=self.allow_dependency_change,
                          on_event=on_event, **options, **mirror_kw, **self.controls)


def _launch_config(config, config_path):
    """The resolved configuration plus the source path its provenance snapshot reads."""
    config = dict(config)
    source = config_path.get('_source_path') if isinstance(config_path, dict) else config_path
    if '_source_path' not in config and isinstance(source, (str, Path)):
        config['_source_path'] = str(source)
    return config


# Written into a new run directory before its first manifest: the CLI's
# re-exec launch record and recipe, and the run lock.
_PRE_MANIFEST_ENTRIES = {'.run.lock', 'launch', 'config-source', 'recipe.toml'}


def _is_run(run_dir):
    """Whether an existing run_dir is a run to continue (True) or a new run's unstarted launch (False).

    Anything else is refused: training never writes into a directory that
    HyperGAN did not create.
    """
    if (run_dir / 'manifest.json').is_file():
        return True
    if not run_dir.is_dir():
        raise ValueError(f'Run directory path exists and is not a directory: {run_dir}')
    entries = sorted(p.name for p in run_dir.iterdir())
    if entries and set(entries) <= _PRE_MANIFEST_ENTRIES:
        return False  # A launch that stopped before its first manifest; start it again.
    found = ('it is empty' if not entries else 'it contains '
             + ', '.join(entries[:5]) + (', ...' if len(entries) > 5 else ''))
    raise ValueError(f'{run_dir} exists but is not a HyperGAN run (no manifest.json; {found}); '
                     'choose a new run directory or remove this one')


def _is_follower_launch(profile, devices, config_path, steps, run_dir):
    """Whether prepare_train's profile is a follower's, which never resumes node 0's run itself."""
    if profile is None or (isinstance(profile, str) and profile in PROFILE_NAMES):
        return False
    config = _training_config(config_path, steps)
    profile, _ = _apply_devices(devices, config, profile, run_dir)
    return _is_follower(profile, config)


def prepare_train(config_path, run_dir, steps=None, *, profile=None, service_policy=None,
                  devices=None, device=None, nodes=None, node_rank=None, rendezvous=None, strategy=None, sync_every=None,
                  federated=None, local_launch_options=None, mirror=None,
                  init_from=None, init_checkpoint=None, init_optimizers='auto', init_ema='checkpoint',
                  init_strict_ambiguous=False,
                  checkpoint_every=None, max_seconds=None, stop_after_steps=None,
                  preview_every=None, preview_keep=None, preview_keep_source=None,
                  preview_name=None):
    """Create a run or resume its latest full checkpoint with the same configuration."""
    from .run_controller import _controls, resolve_preview_keep
    from .weight_transfer import resolve_init_provenance, validate_init_options

    mirror_cfg = _normalize_mirror(mirror)
    opt_mode, ema_mode, strict_amb, _ = validate_init_options(
        optimizer_mode=init_optimizers,
        ema_mode=init_ema,
        strict_ambiguous=init_strict_ambiguous,
    )
    if init_from is None and init_checkpoint is not None:
        raise ValueError('init_checkpoint requires init_from')

    raw_profile = profile
    raw_devices = devices
    run_dir = Path(run_dir).resolve() if run_dir is not None else None
    config = _training_config(config_path, steps)
    profile_fed = _extract_profile_federated(raw_profile)
    fed_cfg = _resolve_federated_options(config, raw_profile, federated)
    if fed_cfg is not None and init_from is not None:
        raise ValueError('Cannot combine --init-from with --federated training')
    is_fed_local = fed_cfg is not None and fed_cfg.role == 'local'
    is_fed_worker = fed_cfg is not None and fed_cfg.role == 'worker'
    if mirror_cfg is not None and is_fed_worker:
        raise ValueError('--mirror cannot be used with --federated worker; only the federated Master owns canonical run state')
    eff_local_opts = None

    if is_fed_local:
        # Local federated mode spawns separate OS processes per island over loopback TCP;
        # do NOT collapse multi-GPU --devices into a single in-process NCCL profile.
        if device is not None and isinstance(config, dict):
            config.setdefault('training', {})['device'] = device
            _sync_prior_device(config)
        parsed_islands = _resolve_local_islands(devices, fed_cfg, config, run_dir if run_dir else config_path)
        fed_cfg = replace(fed_cfg, islands=parsed_islands)
        eff_local_opts = _normalize_local_launch_options(local_launch_options, raw_profile, profile_fed is not None)
        profile = None
    else:
        profile, devices = _apply_execution_options(
            devices=devices, device=device, nodes=nodes, node_rank=node_rank, rendezvous=rendezvous,
            strategy=strategy, sync_every=sync_every, config=config, profile=profile,
            context_path=run_dir if run_dir else config_path
        )
        profile = _profile(profile, config)

    is_follower = _is_follower(profile, config)
    init_spec = None
    if init_from is not None and not is_follower and not is_fed_worker:
        init_spec = resolve_init_provenance(
            init_from,
            init_checkpoint=init_checkpoint,
            optimizer_mode=opt_mode,
            ema_mode=ema_mode,
            strict_ambiguous=strict_amb,
        )
    if (
        run_dir is not None
        and not is_fed_worker
        and not is_follower
        and run_dir.exists()
        and _is_run(run_dir)
    ):
        return prepare_resume(run_dir, config_path=config_path, steps=steps, _repeat_train=True,
            _init_spec=init_spec,
            profile=raw_profile, service_policy=service_policy, devices=raw_devices, device=device,
            nodes=nodes, node_rank=node_rank, rendezvous=rendezvous, strategy=strategy, sync_every=sync_every,
            federated=federated, local_launch_options=local_launch_options, mirror=mirror_cfg,
            checkpoint_every=checkpoint_every, max_seconds=max_seconds,
            stop_after_steps=stop_after_steps, preview_every=preview_every,
            preview_keep=preview_keep, preview_keep_source=preview_keep_source,
            preview_name=preview_name)
    run_cfg = config.get('run', {}) if isinstance(config, dict) else {}
    if checkpoint_every is None:
        checkpoint_every = run_cfg.get('checkpoint_every', 1000)
    if preview_every is None:
        preview_every = run_cfg.get('preview_every', 'auto')
    preview_keep, preview_keep_source = resolve_preview_keep({}, preview_keep, preview_keep_source)
    preview_name = sample_name(preview_name)
    _controls(checkpoint_every, max_seconds, stop_after_steps, preview_every, preview_keep, preview_name)
    if is_fed_local and service_policy and any(',' in island for island in fed_cfg.islands):
        if not isinstance(service_policy, dict):
            raise ValueError('service_policy must be a dictionary of replicated deadlines')
        policy = dict(service_policy)
    else:
        policy = _policy(profile, service_policy)
    if _execution(profile) is not None:
        from .replicated_execution import MAX_SAMPLE_COUNT
        if config['sampling']['count'] > MAX_SAMPLE_COUNT:
            raise ValueError(f'Replicated final inference sample count exceeds {MAX_SAMPLE_COUNT}')
    controls = dict(checkpoint_every=checkpoint_every, max_seconds=max_seconds,
                    stop_after_steps=stop_after_steps, preview_every=preview_every,
                    preview_keep=preview_keep, preview_keep_source=preview_keep_source,
                    preview_name=preview_name)
    return PreparedExecution('train', config, run_dir, config_path, None, steps, profile, policy, controls, False,
                             devices, nodes, node_rank, rendezvous, strategy, sync_every, device,
                             federated=fed_cfg, local_launch_options=eff_local_opts,
                             init_from=init_from, init_checkpoint=init_checkpoint,
                             init_optimizers=opt_mode, init_ema=ema_mode,
                             init_strict_ambiguous=strict_amb, init_spec=init_spec,
                             mirror=mirror_cfg)


def prepare_resume(run_dir, checkpoint=None, config_path=None, *, steps=None, _repeat_train=False,
                   _allow_device_change=False, _allow_batch_size_change=False,
                   allow_dependency_change=False, _init_spec=None,
                   profile=None, service_policy=None, devices=None, device=None,
                   nodes=None, node_rank=None, rendezvous=None, strategy=None, sync_every=None,
                   federated=None, local_launch_options=None, mirror=None,
                   checkpoint_every=None, max_seconds=None, stop_after_steps=None,
                   preview_every=None, preview_keep=None, preview_keep_source=None,
                   preview_name=None):
    """Infer persisted numerical routing or validate an elastic cross-topology migration."""
    from .run_controller import _controls, resolve_preview_keep
    mirror_cfg = _normalize_mirror(mirror)
    raw_profile = profile
    explicit_device_requested = bool(devices is not None or device is not None or _allow_device_change)
    single_device_requested = _requests_single_device(
        devices=devices, device=device, nodes=nodes, strategy=strategy, sync_every=sync_every, context_path=run_dir
    )
    run_dir = Path(run_dir).resolve() if run_dir is not None else None
    is_follower = _is_follower(profile) or (node_rank is not None and node_rank > 0)
    cand_config = None
    if config_path is not None:
        try:
            cand_config = load_config(config_path)
            if not is_follower and isinstance(cand_config, dict):
                cand_rank = cand_config.get('run', {}).get('node_rank')
                if cand_rank is not None and int(cand_rank) > 0:
                    is_follower = True
        except Exception:
            cand_config = None

    profile_fed = _extract_profile_federated(raw_profile)
    early_fed_cfg = _resolve_federated_options(cand_config, raw_profile, federated)
    is_fed_worker = early_fed_cfg is not None and early_fed_cfg.role == 'worker'

    manifest = {}
    saved = None
    if not is_follower and not is_fed_worker:
        if run_dir is None or not run_dir.is_dir():
            raise ValueError(f'Run directory does not exist or is not a directory: {run_dir}')
        if not (run_dir / 'manifest.json').is_file():
            raise ValueError(f'{run_dir} has no manifest.json, so it is not a resumable HyperGAN run '
                             '(its first attempt never started); train into it again or choose another run directory')
        manifest = _read_metadata(run_dir / 'manifest.json')
        required = {'schema_version', 'run_id', 'config', 'config_sha256', 'next_sample_sequence'}
        if not required.issubset(manifest) or type(manifest['schema_version']) is not int or manifest['schema_version'] != 1:
            raise ValueError('Run manifest has no supported full recovery contract')
        config = _training_config(config_path, steps) if config_path is not None else resolve_config(manifest['config'])
        if config_path is None and steps is not None:
            raise ValueError('A training step override requires an explicit configuration')
        saved = manifest.get('execution')
        if 'execution' in manifest and (not isinstance(saved, dict) or saved.get('name') not in PROFILE_NAMES[1:]):
            raise ValueError('Run has no supported numerical execution identity')
        if saved is not None:
            saved_profile = profile_from_execution(saved)
            # Validate saved execution types strictly even when scaling down to single-device.
            resolve_execution_profile(deepcopy(saved_profile), resolve_config({
                **config_values(config),
                'training': {
                    **config_values(config)['training'],
                    'device': 'cpu' if saved.get('name') == 'cpu-replicated-gloo' else 'cuda',
                    'batch_size': saved.get('global_batch_size', config['training']['batch_size'])
                    if type(saved.get('global_batch_size')) is int and saved.get('global_batch_size') >= 1
                    else config['training']['batch_size'],
                },
            }))
            if profile is None and not single_device_requested:
                profile = saved_profile
    else:
        if config_path is not None:
            config = _training_config(config_path, steps)
        elif run_dir is not None and (run_dir / 'manifest.json').is_file():
            manifest = _read_metadata(run_dir / 'manifest.json')
            config = resolve_config(manifest['config'])
            saved = manifest.get('execution')
            if isinstance(saved, dict) and saved.get('name') in PROFILE_NAMES[1:] and profile is None and not single_device_requested:
                profile = profile_from_execution(saved)
        elif run_dir is not None and (run_dir / 'recipe.toml').is_file():
            config = _training_config(run_dir / 'recipe.toml', steps)
        elif run_dir is not None and (run_dir / 'model.toml').is_file():
            config = _training_config(run_dir / 'model.toml', steps)
        else:
            if is_fed_worker:
                raise ValueError('Federated worker resume requires an explicit configuration (pass --config or recipe.toml)')
            raise ValueError('Follower node resume without shared filesystem requires an explicit configuration (pass --config or recipe.toml)')

    saved_fed = (
        _load_saved_federated_config(run_dir, manifest, checkpoint=checkpoint)
        if not is_follower and not is_fed_worker
        else None
    )
    fed_cfg = _resolve_federated_options(config, raw_profile, federated, saved_federated=saved_fed)
    is_fed_local = fed_cfg is not None and fed_cfg.role == 'local'
    is_fed_worker = fed_cfg is not None and fed_cfg.role == 'worker'
    if mirror_cfg is not None and is_fed_worker:
        raise ValueError('--mirror cannot be used with --federated worker; only the federated Master owns canonical run state')
    eff_local_opts = None

    if is_fed_local:
        if device is not None and isinstance(config, dict):
            config.setdefault('training', {})['device'] = device
            _sync_prior_device(config)
        parsed_islands = _resolve_local_islands(devices, fed_cfg, config, run_dir)
        fed_cfg = replace(fed_cfg, islands=parsed_islands)
        eff_local_opts = _normalize_local_launch_options(local_launch_options, raw_profile, profile_fed is not None)
        profile = None
    else:
        profile, devices = _apply_execution_options(
            devices=devices, device=device, nodes=nodes, node_rank=node_rank, rendezvous=rendezvous,
            strategy=strategy, sync_every=sync_every, config=config, profile=profile,
            context_path=run_dir
        )
        if not is_follower and isinstance(profile, dict) and _execution(profile) and _execution(profile).get('node_rank', 0) > 0:
            is_follower = True

    saved_dev = (
        str(manifest.get('config', {}).get('training', {}).get('device') or '')
        if isinstance(manifest.get('config'), dict) and isinstance(manifest['config'].get('training'), dict)
        else ''
    )
    cur_dev = str(config.get('training', {}).get('device') or '') if isinstance(config, dict) else ''
    same_cuda_family = saved_dev.split(':')[0] == 'cuda' and cur_dev.split(':')[0] == 'cuda'
    allow_device_change = bool(explicit_device_requested or same_cuda_family)
    allow_batch_size_change = bool(_allow_batch_size_change)
    if not is_follower and not is_fed_worker:
        if _repeat_train:
            if _init_spec is not None:
                from .weight_transfer import verify_init_provenance_match
                verify_init_provenance_match(manifest.get('init_from'), _init_spec)
            original = config_values(resolve_config(manifest['config']))
            changed = _differences(config_values(config), original)
            if changed and not resume_compatible(
                config,
                original,
                include_observation=True,
                allow_device_change=allow_device_change,
                allow_batch_size_change=allow_batch_size_change,
            ):
                # Resolved defaults are part of the recorded configuration, so a default
                # that changed between releases surfaces here instead of silently applying.
                if set(changed) <= {'metrics', 'samplers', 'checkpoints'}:
                    remedy = '`hypergan resume RUN --config CONFIG` continues this run with changed observation settings'
                elif 'components' in changed:
                    remedy = (
                        f'use a new run directory for a different numerical configuration '
                        f'(or warm-start with `hypergan train <new.toml> --init-from {run_dir}`)'
                    )
                else:
                    remedy = 'use a new run directory for a different numerical configuration'
                raise ConfigError('Training configuration differs from the original run in '
                                  + ', '.join(changed) + '; ' + remedy)
        if fingerprint(config) != manifest['config_sha256']:
            compat = resume_compatible(
                config,
                manifest['config'],
                allow_device_change=allow_device_change,
                allow_batch_size_change=allow_batch_size_change,
            )
            if (not compat
                    or fingerprint(manifest['config']) != manifest['config_sha256']):
                diffs = getattr(compat, 'differences', ())
                diff_str = f" in {', '.join(diffs)}" if diffs else ""
                hint = (
                    f" To warm-start a modified architecture from this run's weights, run: "
                    f"hypergan train <new.toml> --init-from {run_dir}"
                    if any(d == 'components' or d.startswith('components.') for d in diffs)
                    else ""
                )
                raise ConfigError(f'Resume configuration differs from the original run{diff_str}; only an increased '
                                  'training.steps with unchanged constant learning rate (lr_floor=1), or enabling '
                                  'pinned training-image skipping, or changing its pixel cache, is allowed' + hint)
    profile = None if is_fed_local else _profile(profile, config)
    execution = _execution(profile)
    is_follower = is_follower or (execution is not None and execution.get('node_rank', 0) > 0)
    if not is_follower and not is_fed_worker and saved is not None and execution is not None:
        exec_num = _numerical_identity(execution)
        saved_num = _numerical_identity(saved)
        if isinstance(raw_profile, dict) and 'accumulation_steps' in raw_profile.get('execution', {}):
            if (exec_num.get('accumulation_steps') or 1) != (saved_num.get('accumulation_steps') or 1):
                raise ValueError('Resume numerical execution identity differs from the run manifest')
    if is_fed_local and service_policy and any(',' in island for island in fed_cfg.islands):
        if not isinstance(service_policy, dict):
            raise ValueError('service_policy must be a dictionary of replicated deadlines')
        policy = dict(service_policy)
    else:
        policy = _policy(profile, service_policy)
    run_cfg = (config.get('run', {}) if isinstance(config, dict) else {}) or (manifest.get('config', {}).get('run', {}) if isinstance(manifest.get('config'), dict) else {})
    if checkpoint_every is None:
        checkpoint_every = manifest.get('checkpoint_every', run_cfg.get('checkpoint_every', 1000))
    if preview_every is None:
        preview_every = manifest.get('preview_every', run_cfg.get('preview_every', 'auto'))
    preview_keep, preview_keep_source = resolve_preview_keep(manifest, preview_keep, preview_keep_source)
    preview_name = sample_name(manifest.get('preview_name') if preview_name is None else preview_name)
    _controls(checkpoint_every, max_seconds, stop_after_steps, preview_every, preview_keep, preview_name)
    checkpoint = (
        _checkpoint(run_dir, checkpoint, manifest, execution, config['training']['steps'], config, raw_profile)
        if not is_follower and not is_fed_worker
        else None
    )
    controls = dict(checkpoint_every=checkpoint_every, max_seconds=max_seconds,
                    stop_after_steps=stop_after_steps, preview_every=preview_every,
                    preview_keep=preview_keep, preview_keep_source=preview_keep_source,
                    preview_name=preview_name)
    return PreparedExecution('resume', config, run_dir, config_path, checkpoint, steps, profile, policy, controls, _repeat_train,
                             devices, nodes, node_rank, rendezvous, strategy, sync_every,
                             device, allow_device_change, allow_batch_size_change,
                             bool(allow_dependency_change),
                             federated=fed_cfg, local_launch_options=eff_local_opts,
                             init_spec=_init_spec, mirror=mirror_cfg)


def train(config_path, run_dir, steps=None, *, federated=None, on_event=None, **options):
    """Create or resume a run, permitting constant-rate target extensions."""
    return prepare_train(config_path, run_dir, steps, federated=federated, **options).run(on_event=on_event)


def resume(run_dir, checkpoint=None, config_path=None, *, federated=None, on_event=None, **options):
    """Resume using the saved profile; explicit profile changes must match exactly."""
    return prepare_resume(run_dir, checkpoint, config_path, federated=federated, **options).run(on_event=on_event)
