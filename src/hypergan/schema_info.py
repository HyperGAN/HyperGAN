"""Schema introspection for hypergan-model/1 specification."""
from typing import Any, Dict, Optional

from .federated.config import (
    DEFAULT_LOCAL_BIND,
    DEFAULT_MASTER_BIND,
    DEFAULT_TOKEN_ENV,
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
    FederatedConfig,
)

_FED_DEFAULTS = FederatedConfig()


MODEL_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "format": "hypergan-model/1",
    "version": 1,
    "title": "HyperGAN Model Specification",
    "description": "Declarative TOML specification for HyperGAN 2.0 models, networks, losses, and run policies.",
    "type": "object",
    "required": ["format", "name"],
    "sections": {
        "format": {
            "type": "string",
            "description": "Schema format identifier, must be 'hypergan-model/1'.",
            "default": "hypergan-model/1",
        },
        "name": {
            "type": "string",
            "description": "Unique model identifier or slug, e.g. 'cifar10-dcgan' or 'demo/gaussian-grid'.",
        },
        "description": {
            "type": "string",
            "description": "Human-readable description of the model architecture and intended dataset.",
            "default": "",
        },
        "defaults": {
            "type": "string",
            "description": "Numerical formulation preset ('particlegan', 'particlegan:<preset>', '<engine>', '<engine>:<preset>', or 'hypergan'; defaults to 'hypergan' when omitted, while starter templates write 'particlegan').",
            "choices": ["particlegan", "particlegan:unified_v22", "particlegan:unified_v21", "particlegan:unified_v20", "particlegan:unified_v19", "particlegan:unified_v18", "particlegan:unified_v17", "particlegan:unified_v16", "particlegan:axiom", "particlegan:unified_v15", "particlegan:unified_v12", "particlegan:unified_v11", "particlegan:empf", "particlegan:bispf_optimized", "particlegan:rhbi_optimized", "hypergan"],
            "default": "hypergan",
        },
        "extends": {
            "type": "string",
            "description": "Path or packaged model name this configuration inherits from.",
        },
        "engine": {
            "type": "object",
            "description": "Optional pluggable trainer-level engine plugin selector ([engine]).",
            "fields": {
                "name": {
                    "type": "string",
                    "description": "Registered engine plugin name discovered via 'hypergan.engines' entry points (default 'particlegan'; mutually exclusive with factory).",
                },
                "factory": {
                    "type": "string",
                    "description": "Explicit engine class or zero-arg factory in 'module:object' format (mutually exclusive with name).",
                },
                "args": {
                    "type": "object",
                    "description": "Opaque finite JSON-serializable engine-specific arguments validated Torch-free by the engine.",
                    "default": {},
                },
            },
        },
        "data": {
            "type": "object",
            "description": "Dataset provider configuration ([data] or alias [dataset]).",
            "fields": {
                "builtin": {
                    "type": "string",
                    "description": "Built-in dataset loader identifier.",
                    "choices": ["gaussian_grid", "cifar10", "paired_linear", "image_folder"],
                },
                "factory": {
                    "type": "string",
                    "description": "Custom Python batch generator callable in module:Class format.",
                },
                "dataset": {
                    "type": "string",
                    "description": "Custom item-level Dataset class in module:Class format.",
                },
                "root": {
                    "type": "string",
                    "description": "Root filesystem path to dataset directory.",
                },
                "width": {
                    "type": "integer",
                    "description": "Target image width in pixels for image_folder (required by ImageFolder).",
                },
                "height": {
                    "type": "integer",
                    "description": "Target image height in pixels for image_folder (required by ImageFolder).",
                },
                "channels": {
                    "type": "integer",
                    "description": "Number of image color channels (1 for L, 3 for RGB).",
                    "default": 3,
                },
                "mode": {
                    "type": "string",
                    "description": "Color mode for image_folder ('RGB' or 'L').",
                    "choices": ["RGB", "L"],
                    "default": "RGB",
                },
                "resize": {
                    "type": "string",
                    "description": "Spatial resize policy for image_folder.",
                    "choices": ["center_crop", "pad", "stretch", "none"],
                    "default": "none",
                },
                "alpha": {
                    "type": "string",
                    "description": "Alpha compositing mode for RGBA/palette images.",
                    "choices": ["composite_white", "composite_black", "error"],
                    "default": "error",
                },
                "follow_symlinks": {
                    "type": "boolean",
                    "description": "Whether image_folder should traverse directory symlinks.",
                    "default": False,
                },
                "batch_size": {
                    "type": "integer",
                    "description": "Global batch size per training step (alias for train.batch_size).",
                },
                "shuffle": {
                    "type": "boolean",
                    "description": "Whether item-level datasets shuffle items each epoch.",
                    "default": True,
                },
                "workers": {
                    "type": "integer",
                    "description": "Number of background worker threads for item-level datasets.",
                    "default": 0,
                },
                "args": {
                    "type": "object",
                    "description": "Optional subtable of constructor arguments passed to the dataset or factory.",
                },
            },
        },
        "prior": {
            "type": "object",
            "description": "Latent distribution or ParticleGAN learned particle table.",
            "fields": {
                "kind": {
                    "type": "string",
                    "description": "Prior distribution family (alias: 'type').",
                    "choices": ["particles", "mog", "gaussian"],
                    "default": "particles",
                },
                "z_dim": {
                    "type": "integer",
                    "description": "Dimensionality of latent code vector.",
                    "default": 4,
                },
                "num_particles": {
                    "type": "integer",
                    "description": "Number of learned latent particles or mixture components.",
                    "default": 20000,
                },
                "init_std": {
                    "type": "number",
                    "description": "Initial standard deviation for latent draws or particle centers.",
                    "default": 1.0,
                },
                "fixed_sigma": {
                    "type": "number",
                    "description": "Fixed isotropic Gaussian noise scale for 'mog' priors.",
                },
                "sigma_rel": {
                    "type": "number",
                    "description": "Relative nearest-neighbor sigma calibration scale for 'mog' priors.",
                    "default": 0.025,
                },
                "learnable": {
                    "type": "boolean",
                    "description": "Whether particle centers are updated by the prior optimizer.",
                    "default": True,
                },
                "standardize": {
                    "type": "boolean",
                    "description": "Whether to standardize learned 'mog' particle centers across rows.",
                    "default": True,
                },
                "initialization_seed": {
                    "type": "integer",
                    "description": "Dedicated deterministic RNG seed for initializing the particle table.",
                },
                "initialization_device": {
                    "type": "string",
                    "description": "Device used to draw initial particle table ('execution' or 'cpu').",
                    "choices": ["execution", "cpu"],
                    "default": "execution",
                },
            },
        },
        "networks": {
            "type": "object",
            "description": "Declared neural network components (generator, critics, encoders, auxiliary).",
            "properties": {
                "role": {
                    "type": "string",
                    "description": "Functional role in the GAN training graph.",
                    "choices": ["generator", "critic", "encoder", "auxiliary"],
                },
                "hndl": {
                    "type": "string",
                    "description": "Relative path to native HNDL (.hndl) network source file.",
                },
                "file": {
                    "type": "string",
                    "description": "Alternative key for .hndl file path.",
                },
                "source": {
                    "type": "string",
                    "description": "Inline HNDL architecture DSL string.",
                },
                "module": {
                    "type": "string",
                    "description": "Custom PyTorch nn.Module class or factory in module:Class format.",
                },
                "reuse": {
                    "type": "string",
                    "description": "Name of another declared network whose weights are shared for this pass.",
                },
                "freeze_parameters": {
                    "type": "boolean",
                    "description": "When true on a reused network, blocks parameter gradients while keeping input gradients.",
                    "default": False,
                },
                "inputs": {
                    "type": "object",
                    "description": "Mapping from network input argument ports to graph bindings ('latent', 'candidate', 'batch.real', '<network>').",
                },
                "input_shape": {
                    "type": "array",
                    "description": "Input tensor shape contract for HNDL networks, e.g. ['B', 128] or { z = ['B', 128] }.",
                },
                "output_shape": {
                    "type": "array",
                    "description": "Output tensor shape contract for HNDL networks, e.g. ['B', 1] or ['B', 3, 64, 64].",
                },
                "input_dtype": {
                    "type": "string",
                    "description": "Optional input tensor dtype for HNDL networks (e.g. 'float32' or 'int64').",
                },
                "trainable": {
                    "type": "boolean",
                    "description": "Whether optimizer updates parameters for this network.",
                    "default": True,
                },
                "args": {
                    "type": "object",
                    "description": "Constructor arguments for module networks or HNDL template parameters/providers.",
                },
            },
        },
        "losses": {
            "type": "array",
            "description": "Array of objective loss tables ([[losses]]) minimized during training.",
            "items": {
                "type": "object",
                "fields": {
                    "type": {
                        "type": "string",
                        "description": "Objective loss family.",
                        "choices": ["adversarial", "prior", "reconstruction", "objective"],
                    },
                    "id": {
                        "type": "string",
                        "description": "Unique identifier for metrics publication (required for 'objective' and secondary 'adversarial' terms).",
                    },
                    "critic": {
                        "type": "string",
                        "description": "Name of the critic network scoring real and fake samples (for type='adversarial').",
                    },
                    "real": {
                        "type": ["string", "object"],
                        "description": "Real-sample binding path or named binding table (e.g. 'real_pair' or { x = 'batch.real', z = 'encoder' }) for type='adversarial'.",
                        "default": "batch.real",
                    },
                    "fake": {
                        "type": ["string", "object"],
                        "description": "Generated-sample binding path or named binding table (e.g. 'fake_pair' or { x = 'generated', z = 'latent' }) for type='adversarial'.",
                        "default": "generated",
                    },
                    "joint": {
                        "type": "boolean",
                        "description": "Enable bidirectional BiGAN training via ParticleGAN joint_g_loss (keeps real-branch encoder gradients live in the generator/encoder phase and assigns role='encoder' networks a separate optimizer group).",
                        "default": False,
                    },
                    "penalty": {
                        "type": "number",
                        "description": "Critic gradient penalty coefficient (for type='adversarial'; 0 disables).",
                        "default": 1.0,
                    },
                    "critic_weight": {
                        "type": "number",
                        "description": "Critic-phase adversarial multiplier. Defaults to weight.",
                    },
                    "generator_weight": {
                        "type": "number",
                        "description": "Generator-phase adversarial multiplier. Defaults to weight.",
                    },
                    "weight": {
                        "type": "number",
                        "description": "Scalar multiplier on this loss term.",
                        "default": 1.0,
                    },
                    "fn": {
                        "type": "string",
                        "description": "Loss function ('mse', 'l1', or 'module:callable') for 'reconstruction'/'objective' losses.",
                        "default": "mse",
                    },
                    "input": {
                        "type": "string",
                        "description": "Input binding for 'reconstruction'/'objective' losses (defaults to 'generated' for reconstruction).",
                    },
                    "target": {
                        "type": "string",
                        "description": "Target binding for 'reconstruction'/'objective' losses (defaults to 'batch.real' for reconstruction).",
                    },
                    "inputs": {
                        "type": "object",
                        "description": "Named argument bindings table for custom multi-input losses or conditional critics.",
                    },
                    "detach": {
                        "type": "array",
                        "description": "List of input port names to detach before gradient computation.",
                        "default": ["target"],
                    },
                    "rows": {
                        "type": "string",
                        "description": "Particle table subset regularized by type='prior' loss.",
                        "choices": ["sampled_unique", "full"],
                        "default": "sampled_unique",
                    },
                },
            },
        },
        "penalty": {
            "type": "object",
            "description": "Shared critic gradient-penalty schedule and anchor settings.",
            "fields": {
                "kappa": {
                    "type": "number",
                    "description": "Scale factor for ParticleGAN critic gradient penalty.",
                    "default": 1.0,
                },
                "lazy_k": {
                    "type": "integer",
                    "description": "Lazy regularization interval in training steps.",
                    "default": 1,
                },
                "anchor_weight": {
                    "type": "number",
                    "description": "Anchor stabilization weight.",
                    "default": 1.0,
                },
                "anchor_decay": {
                    "type": "number",
                    "description": "EMA decay for critic anchor stabilization in [0, 1).",
                    "default": 0.999,
                },
            },
        },
        "train": {
            "type": "object",
            "description": "Unified training schedule, optimizer, and backend determinism settings.",
            "fields": {
                "steps": {
                    "type": "integer",
                    "description": "Total logical training steps to execute.",
                    "default": 5,
                },
                "batch_size": {
                    "type": "integer",
                    "description": "Global batch size per training step.",
                    "default": 16,
                },
                "seed": {
                    "type": "integer",
                    "description": "Master RNG seed for deterministic initialization.",
                    "default": 42,
                },
                "device": {
                    "type": "string",
                    "description": "Target compute device ('cuda', 'cuda:0', 'cuda:1', 'cpu').",
                    "default": "cpu",
                },
                "initialization": {
                    "type": "string",
                    "description": "Network weight initialization policy.",
                    "choices": ["constructor", "deterministic_orthogonal"],
                    "default": "constructor",
                },
                "precision": {
                    "type": "string",
                    "description": "Training-step numerical precision and memory layout ('float32' or 'bf16_channels_last'; defaults from the ParticleGAN preset when defaults='particlegan', else 'float32'). Master weights, optimizers, EMA, and inference stay FP32.",
                    "choices": ["float32", "bf16_channels_last"],
                    "default": "float32",
                },
                "lr": {
                    "type": "number",
                    "description": "Base generator/encoder Adam learning rate.",
                    "default": 0.0006,
                },
                "d_lr_mult": {
                    "type": "number",
                    "description": "Critic learning-rate multiplier relative to lr.",
                    "default": 1.5,
                },
                "prior_lr_mult": {
                    "type": "number",
                    "description": "Learnable prior learning-rate multiplier relative to lr.",
                    "default": 10.0,
                },
                "betas": {
                    "type": "array",
                    "description": "Adam [beta1, beta2] coefficients for network parameters.",
                    "default": [0.0, 0.999],
                },
                "prior_betas": {
                    "type": "array",
                    "description": "Adam [beta1, beta2] coefficients for learnable prior parameters.",
                    "default": [0.0, 0.999],
                },
                "implementation": {
                    "type": "string",
                    "description": "Adam optimizer kernel implementation.",
                    "choices": ["recipe", "device_adam", "torch_fused_adam"],
                    "default": "device_adam",
                },
                "ema": {
                    "type": "number",
                    "description": "Exponential moving average decay for inference generator weights in [0, 1).",
                    "default": 0.995,
                },
                "lr_anneal_start": {
                    "type": "number",
                    "description": "Fraction of total steps where learning-rate annealing begins.",
                    "default": 0.6,
                },
                "lr_floor": {
                    "type": "number",
                    "description": "Final learning-rate floor multiplier (1.0 keeps LR constant for step extension).",
                    "default": 0.05,
                },
                "every_steps": {
                    "type": "integer",
                    "description": "Cadence in steps for writing scalar training metrics.",
                    "default": 10,
                },
                "checkpoint_every": {
                    "type": "integer",
                    "description": "Default step interval between durable checkpoints.",
                    "default": 1000,
                },
                "preview_every": {
                    "type": ["integer", "string"],
                    "oneOf": [{"type": "integer", "minimum": 0}, {"const": "auto"}],
                    "description": "After step 0, sample about every 5 seconds of training (auto), every N updates, or only on demand (0).",
                    "default": "auto",
                },
                "progress_every": {
                    "type": "integer",
                    "description": "Default step interval between CLI progress lines.",
                    "default": 100,
                },
                "backend": {
                    "type": "object",
                    "description": "CUDA/cuDNN determinism and TF32 backend flags.",
                },
            },
        },
        "sampling": {
            "type": "object",
            "description": "Periodic preview and inference sampling configuration.",
            "fields": {
                "count": {
                    "type": "integer",
                    "description": "Number of samples rendered in periodic preview grids.",
                    "default": 256,
                },
                "seed": {
                    "type": "integer",
                    "description": "Deterministic RNG seed for preview sampling.",
                    "default": 123,
                },
                "mode": {
                    "type": "string",
                    "description": "Preview representation mode: 'auto' detects image previews automatically (including image-shaped sampling outputs or comparisons on non-image domains), 'image' forces PNG-only image previews without requiring image-shaped batch.real, and 'tensor' forces raw JSON tensor previews.",
                    "choices": ["auto", "image", "tensor"],
                    "default": "auto",
                },
                "output": {
                    "type": "string",
                    "description": "Primary generator output binding to sample.",
                    "default": "generator",
                },
                "views": {
                    "type": "object",
                    "description": "Up to 4 named output bindings rendered as extra preview grids.",
                },
                "comparison": {
                    "type": "array",
                    "description": "List of 2 to 4 {label, binding} columns for side-by-side comparison grids.",
                },
            },
        },
        "samplers": {
            "type": "object",
            "description": "Named read-side visualization samplers ([samplers.<name>]).",
        },
        "checkpoints": {
            "type": "object",
            "description": "Model checkpoint creation and retention policies.",
            "fields": {
                "latest_only": {
                    "type": "boolean",
                    "description": "Retain only the latest published training checkpoint across all attempts.",
                    "default": False,
                },
                "keep_last": {
                    "type": "integer",
                    "description": "Number of most recent checkpoints to retain.",
                    "default": 3,
                },
                "keep_best": {
                    "type": "object",
                    "description": "Best-checkpoint retention criteria ({metric, mode, count} or integer count).",
                    "default": {"metric": "fid50k_train", "mode": "min", "count": 2},
                },
                "keep_every": {
                    "type": "integer",
                    "description": "Step interval to retain perpetual milestone checkpoints.",
                    "default": 50000,
                },
                "max_gb": {
                    "type": ["number", "boolean", "null"],
                    "description": "Per-run checkpoint disk budget in GiB (0/false/null disables). When exceeded, evicts lowest-priority checkpoints (step 0, power-of-2 thinned milestones, abandoned tips, older keep_last, lower-ranked keep_best) while always preserving latest and active evaluations.",
                    "default": 4.0,
                },
                "export_bundle": {
                    "type": "string",
                    "description": "When to automatically export standalone EMA generator bundles.",
                    "choices": ["on_eval", "on_checkpoint", "never"],
                    "default": "on_eval",
                },
            },
        },
        "build": {
            "type": "object",
            "description": "Observation-only defaults for `hypergan build` edge artifact compilation and verification (excluded from run fingerprints).",
            "fields": {
                "default_targets": {
                    "type": "array",
                    "description": "Default build target list when `-t/--target` is not passed on the CLI (`bundle`, `onnx`, `safetensors`, `pt`, `pt2`, `web`, `unity`, `unreal`, `godot`).",
                    "default": ["bundle"],
                },
                "precision": {
                    "type": "string",
                    "description": "Weight and compute precision for compiled edge targets.",
                    "choices": ["auto", "fp16", "fp32"],
                    "default": "auto",
                },
                "keep_sensitive_fp32": {
                    "type": "boolean",
                    "description": "Keep RGB/palette heads, luminance lock, norms, softmax, and overflow-flagged nodes in FP32 when lowering to FP16.",
                    "default": True,
                },
                "opset": {
                    "type": "integer",
                    "description": "Target ONNX opset version for dynamo ONNX lowering (18-25).",
                    "default": 20,
                },
                "batch": {
                    "type": "string",
                    "description": "Batch dimension contract (`auto`, `dynamic`, or `static:1`; `auto` picks `static:1` for `web`/`unity`/`unreal`/`godot` and `dynamic` otherwise).",
                    "choices": ["auto", "dynamic", "static:1"],
                    "default": "auto",
                },
                "bake_prior": {
                    "type": "string",
                    "description": "Particle prior packaging mode (auto-skipped for fresh_gaussian / gaussian priors).",
                    "choices": ["sidecar", "inline", "both", "none"],
                    "default": "sidecar",
                },
                "output_adapter": {
                    "type": "string",
                    "description": "Optional in-graph output pixel conversion epilogue.",
                    "choices": ["none", "rgb01", "rgba01", "rgba_u8"],
                    "default": "none",
                },
                "layout": {
                    "type": "string",
                    "description": "Output tensor memory layout for 4D image generators.",
                    "choices": ["nchw", "nhwc"],
                    "default": "nchw",
                },
                "conditioner": {
                    "type": "string",
                    "description": "Conditioner artifact mode recorded in conditioner/spec.json.",
                    "choices": ["manifest", "prompt-bank", "remote-endpoint"],
                    "default": "manifest",
                },
                "include_preprocessor": {
                    "type": "boolean",
                    "description": "Keep parameter-free auxiliary preprocessors (such as colorization `luma`) inside the compiled graph.",
                    "default": False,
                },
                "external_data_threshold_mb": {
                    "type": "integer",
                    "description": "Size threshold in MiB above which ONNX weights split into a sibling `.onnx_data` file.",
                    "default": 512,
                },
                "hndl": {
                    "type": "object",
                    "description": "HNDL static-export preparation overrides (`unroll_loops`, `moe_lowering`, `window_2d_mode`, `strip_autocast_checks`).",
                },
                "verify": {
                    "type": "object",
                    "description": "Build-time ORT parity, domain-invariant, and size/latency budget thresholds (`mode`, `min_psnr`, `min_ssim`, `max_abs_err`, `max_luma_err`, `max_size_mb`, `max_latency_ms`).",
                },
            },
        },
        "run": {
            "type": "object",
            "description": "Runtime device topology, viewer autostart, and output cadence settings.",
            "fields": {
                "checkpoint_every": {
                    "type": "integer",
                    "description": "Step interval between atomic checkpoint commits.",
                    "default": 1000,
                },
                "preview_every": {
                    "type": ["integer", "string"],
                    "oneOf": [{"type": "integer", "minimum": 0}, {"const": "auto"}],
                    "description": "After step 0, sample about every 5 seconds of training (auto), every N updates, or only on demand (0).",
                    "default": "auto",
                },
                "progress_every": {
                    "type": "integer",
                    "description": "Step interval for emitting CLI progress lines.",
                    "default": 100,
                },
                "devices": {
                    "type": "string",
                    "description": "Target GPU device specification, e.g. '0', '0,1', 'gpu0,gpu1', 'cuda:0', or 'cpu'.",
                },
                "viewer": {
                    "type": "boolean",
                    "description": "Automatically start the background Web Observatory during training.",
                },
                "cpu_threads": {
                    "type": "integer",
                    "description": "PyTorch intra-op CPU thread limit per worker.",
                },
                "nodes": {
                    "type": "integer",
                    "description": "Number of cluster nodes participating in distributed training.",
                    "default": 1,
                },
                "strategy": {
                    "type": "string",
                    "description": "Distributed replica aggregation strategy.",
                    "choices": ["gradient_allreduce", "parameter_average", "pseudo_gradient"],
                    "default": "gradient_allreduce",
                },
            },
        },
        "aggregation": {
            "type": "object",
            "description": "Distributed replica synchronization and outer-optimizer settings.",
            "fields": {
                "strategy": {
                    "type": "string",
                    "description": "Replica aggregation strategy.",
                    "choices": ["gradient_allreduce", "parameter_average", "pseudo_gradient"],
                    "default": "gradient_allreduce",
                },
                "sync_every_steps": {
                    "type": "integer",
                    "description": "Synchronization cadence in local steps (alias: 'sync_every').",
                    "default": 1,
                },
                "outer_lr": {
                    "type": "number",
                    "description": "Outer optimizer learning rate for pseudo_gradient / DiLoCo.",
                    "default": 1.0,
                },
                "outer_momentum": {
                    "type": "number",
                    "description": "Outer Nesterov momentum factor in [0.0, 1.0).",
                    "default": 0.0,
                },
            },
        },
        "federated": {
            "type": "object",
            "description": "Hierarchical asynchronous federated training topology, outer-merge rule, staleness damping, and wire transport settings.",
            "fields": {
                "role": {
                    "type": "string",
                    "description": "Node role in the federated topology: 'master' parameter server, 'worker' island connecting to a master, or 'local' single-host multi-island launcher.",
                    "choices": list(ROLES),
                    "default": _FED_DEFAULTS.role,
                },
                "bind": {
                    "type": "string",
                    "description": f"Host:port listen address for master or local orchestrator (defaults to '{DEFAULT_MASTER_BIND}' for role='master' and '{DEFAULT_LOCAL_BIND}' for role='local'; unused for worker).",
                },
                "master": {
                    "type": "string",
                    "description": "Master TCP/TLS/QUIC endpoint URI ('tcp://<host>:<port>', 'tls://<host>:<port>[?pin=sha256:<64hex>]', or 'quic://<host>:<port>[?pin=sha256:<64hex>]', port 1-65535). Required when role='worker'.",
                },
                "token": {
                    "type": "string",
                    "description": f"Optional shared authentication token for master/worker handshake; falls back to the {DEFAULT_TOKEN_ENV} environment variable when omitted.",
                },
                "islands": {
                    "type": ["array", "string"],
                    "description": "Local multi-island device grouping for role='local' (at least 2 islands), e.g. ['0', '1'], ['0,1', '2,3'], ['cpu', 'cpu'], or ';'-separated string '0,1;2,3'.",
                    "default": [],
                },
                "node_id": {
                    "type": "integer",
                    "description": "Optional explicit positive integer worker identifier (assigned automatically by the master when omitted).",
                },
                "warmup_steps": {
                    "type": "integer",
                    "description": "Number of initial master-only training steps (>= 0) executed before publishing active state so worker islands begin syncing.",
                    "default": _FED_DEFAULTS.warmup_steps,
                },
                "sync_every_steps": {
                    "type": "integer",
                    "description": "Number of local training steps each island executes between federated parameter synchronizations (>= 1).",
                    "default": _FED_DEFAULTS.sync_every_steps,
                },
                "stagger_offset": {
                    "type": "integer",
                    "description": "Optional per-worker step offset (>= 0) to stagger initial sync bursts across islands.",
                    "default": _FED_DEFAULTS.stagger_offset,
                },
                "cooldown_steps": {
                    "type": "integer",
                    "description": "Number of final master-only refinement steps (>= 0) executed after federated merging completes.",
                    "default": _FED_DEFAULTS.cooldown_steps,
                },
                "stop_on": {
                    "type": "string",
                    "description": "Global stopping criterion: 'effective_steps' (sum of synchronized island steps) or 'master_steps' (master merge/step counter).",
                    "choices": list(STOP_ON_MODES),
                    "default": _FED_DEFAULTS.stop_on,
                },
                "merge_rule": {
                    "type": "string",
                    "description": "Master outer-update merge rule applied to incoming island deltas or weights (custom rules may also be registered programmatically).",
                    "choices": list(MERGE_RULES),
                    "default": _FED_DEFAULTS.merge_rule,
                },
                "outer_lr": {
                    "type": "number",
                    "description": "Outer learning rate (> 0) scaling federated parameter deltas on the master.",
                    "default": _FED_DEFAULTS.outer_lr,
                },
                "outer_momentum": {
                    "type": "number",
                    "description": "Outer momentum factor in [0.0, 1.0) for delayed_nesterov (default: 0.9) and quorum_diloco (default: 0.0 for GAN minimax saddle-point stability; set explicitly to enable Nesterov momentum).",
                    "default": _FED_DEFAULTS.outer_momentum,
                },
                "mix_alpha": {
                    "type": "number",
                    "description": "Convex mixing coefficient in (0.0, 1.0] for weight_average merges.",
                    "default": _FED_DEFAULTS.mix_alpha,
                },
                "staleness_decay": {
                    "type": "string",
                    "description": "Staleness weighting schedule for asynchronous updates based on master-version lag.",
                    "choices": list(STALENESS_MODES),
                    "default": _FED_DEFAULTS.staleness_decay,
                },
                "staleness_exponent": {
                    "type": "number",
                    "description": "Non-negative decay exponent (>= 0.0) used by polynomial staleness damping.",
                    "default": _FED_DEFAULTS.staleness_exponent,
                },
                "staleness_hinge": {
                    "type": "integer",
                    "description": "Lag threshold in master versions (>= 0) before hinge staleness damping begins.",
                    "default": _FED_DEFAULTS.staleness_hinge,
                },
                "quorum": {
                    "type": "integer",
                    "description": "Minimum number of worker updates (>= 1) accumulated before applying a quorum merge.",
                    "default": _FED_DEFAULTS.quorum,
                },
                "quorum_grace_seconds": {
                    "type": "number",
                    "description": "Grace window in seconds (>= 0.0) to wait for straggling updates once quorum thresholds engage.",
                    "default": _FED_DEFAULTS.quorum_grace_seconds,
                },
                "sync_optimizer_state": {
                    "type": "string",
                    "description": "How inner Adam/prior optimizer moments are synchronized across islands ('merge', 'moments_only', 'master', or 'local'). 'moments_only' blends Adam moments and masked prior rows while keeping ParticleGAN unified_v22/unified_v21/unified_v20/unified_v19/unified_v18 feedback controllers strictly Master-owned.",
                    "choices": list(OPT_SYNC_MODES),
                    "default": _FED_DEFAULTS.sync_optimizer_state,
                },
                "ema_mode": {
                    "type": "string",
                    "description": "How inference EMA generator weights are maintained ('master' updated centrally, or 'merge' averaged from islands).",
                    "choices": list(EMA_MODES),
                    "default": _FED_DEFAULTS.ema_mode,
                },
                "wire_dtype": {
                    "type": "string",
                    "description": "Tensor precision used when serializing parameter deltas, outbound snapshots, EMA weights, and multi-element (>= 64 elements) floating optimizer moments over the network (scalars, step counters, and positive/simplex vectors stay float32; master merges stay float32/float64).",
                    "choices": list(WIRE_DTYPES),
                    "default": _FED_DEFAULTS.wire_dtype,
                },
                "max_delta_norm": {
                    "type": "number",
                    "description": "Maximum global L2 norm for clipping incoming island parameter deltas (>= 0.0; 0.0 disables clipping).",
                    "default": _FED_DEFAULTS.max_delta_norm,
                },
                "step_scale_deltas": {
                    "type": "boolean",
                    "description": "Whether to normalize incoming island deltas by local step counts relative to sync_every_steps.",
                    "default": _FED_DEFAULTS.step_scale_deltas,
                },
                "connect_timeout": {
                    "type": "number",
                    "description": "TCP connection/handshake timeout in seconds (> 0.0).",
                    "default": _FED_DEFAULTS.connect_timeout,
                },
                "sync_timeout": {
                    "type": "number",
                    "description": "RPC request/response timeout in seconds (> 0.0) for parameter synchronization.",
                    "default": _FED_DEFAULTS.sync_timeout,
                },
                "max_payload_bytes": {
                    "type": "integer",
                    "description": "Maximum allowed serialized wire frame size in bytes (>= 1).",
                    "default": _FED_DEFAULTS.max_payload_bytes,
                },
                "fail_on_worker_error": {
                    "type": "boolean",
                    "description": "Whether the master/local orchestrator immediately aborts the run when a worker island fails.",
                    "default": _FED_DEFAULTS.fail_on_worker_error,
                },
                "heartbeat_interval": {
                    "type": "number",
                    "description": "Worker heartbeat cadence in seconds (> 0.0; must be strictly less than worker_lease_seconds).",
                    "default": _FED_DEFAULTS.heartbeat_interval,
                },
                "worker_lease_seconds": {
                    "type": "number",
                    "description": "Master lease expiry window in seconds (> heartbeat_interval) before silent workers transition to dropped.",
                    "default": _FED_DEFAULTS.worker_lease_seconds,
                },
                "reconnect_max_seconds": {
                    "type": "number",
                    "description": "Maximum total seconds (>= 0.0) a worker retries transient disconnects with jittered backoff before exiting (0 disables retries).",
                    "default": _FED_DEFAULTS.reconnect_max_seconds,
                },
                "reconnect_max_backoff": {
                    "type": "number",
                    "description": "Per-attempt ceiling in seconds (> 0.0) for worker exponential reconnect backoff.",
                    "default": _FED_DEFAULTS.reconnect_max_backoff,
                },
                "preemption_flush_timeout": {
                    "type": "number",
                    "description": "Maximum seconds (> 0.0) allowed for a worker's SIGTERM/spot-preemption partial-round final flush.",
                    "default": _FED_DEFAULTS.preemption_flush_timeout,
                },
                "min_flush_steps": {
                    "type": "integer",
                    "description": "Minimum local steps (>= 1) completed mid-round before a preempted worker attempts a final partial-round flush.",
                    "default": _FED_DEFAULTS.min_flush_steps,
                },
                "max_snapshot_lag": {
                    "type": "integer",
                    "description": "Maximum master-step lag (>= 0) tolerated before a newly joining worker triggers a fresh master snapshot refresh.",
                    "default": _FED_DEFAULTS.max_snapshot_lag,
                },
                "max_connections": {
                    "type": "integer",
                    "description": "Maximum concurrent TCP/TLS worker connections (>= 1) served by the master coordinator.",
                    "default": _FED_DEFAULTS.max_connections,
                },
                "max_concurrent_transfers": {
                    "type": "integer",
                    "description": "Maximum concurrent large outbound snapshot/state transfers (>= 1) serialized by the master coordinator to prevent uplink thundering-herd starvation.",
                    "default": _FED_DEFAULTS.max_concurrent_transfers,
                },
                "label": {
                    "type": "string",
                    "description": "Optional human-readable worker label shown in master logs and Swarm Observatory roster.",
                },
                "max_round_seconds": {
                    "type": "number",
                    "description": "Optional wall-clock cap in seconds (>= 0.0) per worker local round for heterogeneous GPUs (0.0 disables time capping).",
                    "default": _FED_DEFAULTS.max_round_seconds,
                },
                "min_round_steps": {
                    "type": "integer",
                    "description": "Minimum local steps (>= 1) a worker completes before max_round_seconds can end a round early.",
                    "default": _FED_DEFAULTS.min_round_steps,
                },
                "step_scale_mode": {
                    "type": "string",
                    "description": "Work-conserving delta scaling mode for partial/heterogeneous rounds ('auto', 'linear', 'sqrt', or 'none'). 'auto' selects 'sqrt' when max_round_seconds > 0 and 'linear' otherwise.",
                    "choices": list(STEP_SCALE_MODES),
                    "default": _FED_DEFAULTS.step_scale_mode,
                },
                "allow_heterogeneous_batch_size": {
                    "type": "boolean",
                    "description": "Whether workers with a different local batch size than master may join under 3-tier contracts.",
                    "default": _FED_DEFAULTS.allow_heterogeneous_batch_size,
                },
                "allow_heterogeneous_precision": {
                    "type": "boolean",
                    "description": "Whether workers with a different training precision (e.g. float32 vs bf16_channels_last) may join under 3-tier contracts.",
                    "default": _FED_DEFAULTS.allow_heterogeneous_precision,
                },
                "strict_config_parity": {
                    "type": "boolean",
                    "description": "Whether master enforces strict legacy config_sha256 parity instead of 3-tier heterogeneous model/data/frozen contracts.",
                    "default": _FED_DEFAULTS.strict_config_parity,
                },
                "outlier_mad_sigma": {
                    "type": "number",
                    "description": "Per-component rolling log-MAD z-score threshold (>= 0.0) to hard-reject delta norm outliers (0.0 disables).",
                    "default": _FED_DEFAULTS.outlier_mad_sigma,
                },
                "outlier_soft_sigma": {
                    "type": "number",
                    "description": "Per-component rolling log-MAD z-score threshold (>= 0.0) to soft-clip elevated delta norms (0.0 disables).",
                    "default": _FED_DEFAULTS.outlier_soft_sigma,
                },
                "max_gp_spike_ratio": {
                    "type": "number",
                    "description": "Maximum allowed worker gp_mean / max(master_ema_gp, 1.0) ratio (>= 0.0) before pre-unpack rejection (with a 10x single-step gp_max catastrophic ceiling; falls back to gp_max when gp_mean is absent; 0.0 disables).",
                    "default": _FED_DEFAULTS.max_gp_spike_ratio,
                },
                "worker_strike_limit": {
                    "type": "integer",
                    "description": "Consecutive rejection strike limit (>= 0) before master auto-quarantines a flaky/Byzantine worker (0 disables quarantine).",
                    "default": _FED_DEFAULTS.worker_strike_limit,
                },
                "quorum_aggregator": {
                    "type": "string",
                    "description": "Batch aggregation rule for quorum_diloco ('mean' or 'trimmed_mean', which drops the highest-norm outlier when batch size >= 3).",
                    "choices": list(QUORUM_AGGREGATORS),
                    "default": _FED_DEFAULTS.quorum_aggregator,
                },
                "tls": {
                    "type": "string",
                    "description": "Coordinator TLS transport mode: 'off' (plain TCP), 'auto' (ephemeral self-signed cert + SHA-256 pin), or 'cert' (explicit PEM cert/key).",
                    "choices": list(TLS_MODES),
                    "default": _FED_DEFAULTS.tls,
                },
                "tls_cert": {
                    "type": "string",
                    "description": "Path to PEM TLS certificate file (required when tls='cert').",
                },
                "tls_key": {
                    "type": "string",
                    "description": "Path to PEM TLS private key file (required when tls='cert').",
                },
                "tls_pin": {
                    "type": "string",
                    "description": "Expected master TLS certificate DER SHA-256 pin ('sha256:<64hex>') verified in constant time by workers before sending auth tokens.",
                },
                "async_sync": {
                    "type": "boolean",
                    "description": "Enable zero-stall asynchronous sync overlap on workers: snapshots trainable state asynchronously and keeps stepping on GPU while syncing in the background, then reverse-merges overlap progress when the Master reply arrives.",
                    "default": _FED_DEFAULTS.async_sync,
                },
                "reverse_merge_alpha": {
                    "type": "number",
                    "description": "Carry-over weight in [0.0, 1.0] for async overlap reverse-merge: theta_new = theta_master + alpha * (theta_cur - theta_snap). Set 1.0 for full carry-over or 0.0 to hard-reset to Master weights.",
                    "default": _FED_DEFAULTS.reverse_merge_alpha,
                },
                "max_overlap_steps": {
                    "type": "integer",
                    "description": "Maximum local GPU training steps allowed while an async sync RPC is in flight (>= 0; 0 defaults to the round target steps, i.e. at most 1 round in flight).",
                    "default": _FED_DEFAULTS.max_overlap_steps,
                },
                "quorum_cosine_min": {
                    "type": "number",
                    "description": "Minimum leave-one-out cosine similarity in [-1.0, 1.0] required by quorum_diloco trimmed_mean when K >= 3 to reject anti-aligned sign-flip Byzantine updates (<= -1.0 disables).",
                    "default": _FED_DEFAULTS.quorum_cosine_min,
                },
                "quorum_min_trimmed": {
                    "type": "integer",
                    "description": "Minimum batch size (>= 1) required for full trimmed_mean protection; smaller grace-flushed batches apply unproven-worker trust capping and tighter MAD clipping.",
                    "default": _FED_DEFAULTS.quorum_min_trimmed,
                },
                "quorum_grace_adaptive": {
                    "type": "boolean",
                    "description": "Dynamically scale quorum_grace_seconds from rolling median inter-arrival times of accepted syncs.",
                    "default": _FED_DEFAULTS.quorum_grace_adaptive,
                },
                "delta_reply_ring_size": {
                    "type": "integer",
                    "description": "Number of recent weights-only Master state versions retained in memory for compact Master-to-Worker delta replies (>= 0; 0 disables delta replies).",
                    "default": _FED_DEFAULTS.delta_reply_ring_size,
                },
                "wire_compression": {
                    "type": "string",
                    "description": "Lossless wire payload compression codec for federated RPC frames ('none', 'auto', 'zstd', or 'zlib').",
                    "choices": list(WIRE_COMPRESSIONS),
                    "default": _FED_DEFAULTS.wire_compression,
                },
                "transport": {
                    "type": "string",
                    "description": "Federated coordinator wire transport protocol: 'tcp' (default), 'quic' (UDP/QUIC with TLS 1.3), or 'dual' (TCP + QUIC listeners).",
                    "choices": list(TRANSPORTS),
                    "default": _FED_DEFAULTS.transport,
                },
                "quic_streams": {
                    "type": "integer",
                    "description": "Number of parallel QUIC data streams per transfer in [1, 16] when transport uses QUIC.",
                    "default": _FED_DEFAULTS.quic_streams,
                },
                "quic_fallback": {
                    "type": "boolean",
                    "description": "Allow workers connecting via quic:// to fall back cleanly to tls:// TCP if UDP/QUIC is blocked by network firewalls.",
                    "default": _FED_DEFAULTS.quic_fallback,
                },
            },
        },
        "metrics": {
            "type": "object",
            "description": "Scalar training metric calculation and logging configuration.",
            "fields": {
                "preset": {
                    "type": "string",
                    "description": "Built-in scalar metric preset bundle.",
                    "choices": ["standard", "none"],
                    "default": "standard",
                },
                "every_steps": {
                    "type": "integer",
                    "description": "Frequency in training steps for scalar metric logging (alias: 'every').",
                    "default": 10,
                },
                "disable": {
                    "type": "array",
                    "description": "List of standard metric IDs to disable.",
                },
                "overrides": {
                    "type": "object",
                    "description": "Per-metric enable/disable overrides table.",
                },
            },
        },
        "evaluations": {
            "type": "object",
            "description": "Declared snapshot evaluation tasks ([evaluations.<id>], e.g. InceptionFID, DINOv2FD, InceptionSuite, DINOv2Suite, or SampleDiversity).",
            "fields": {
                "factory": {
                    "type": "string",
                    "description": "Evaluator class import path ('module:Class').",
                },
                "fn": {
                    "type": "string",
                    "description": "Evaluator function import path ('module:callable').",
                },
                "every": {
                    "type": "integer",
                    "description": "Interval in training steps for automatic evaluation (omit for manual trigger).",
                },
                "samples": {
                    "type": "integer",
                    "description": "Total number of generated and reference examples to evaluate.",
                },
                "batch_size": {
                    "type": "integer",
                    "description": "Batch size per evaluation forward pass.",
                },
                "seed": {
                    "type": "integer",
                    "description": "Deterministic RNG seed for evaluation draws.",
                },
                "prior_seed": {
                    "type": "integer",
                    "description": "Seed for the evaluation prior generator (default seed + 2).",
                },
                "data_seed": {
                    "type": "integer",
                    "description": "Seed for the evaluation data generator (default seed + 1).",
                },
                "inputs": {
                    "type": "object",
                    "description": "Bind plugin inputs to generated, reference, batch.<field> (tensor or typed reference fields), or named EMA network outputs.",
                },
                "device": {
                    "type": "string",
                    "description": "Execution device for the evaluation worker ('cuda', 'cuda:0', 'cpu').",
                },
                "execution_mode": {
                    "type": "string",
                    "default": "auto",
                    "choices": ["auto", "pause", "parallel"],
                    "description": "Interval evaluation scheduling mode ('auto' pauses training on shared GPUs and runs parallel on dedicated GPUs/CPU; 'pause' pauses training at update boundaries; 'parallel' runs asynchronously).",
                },
                "data": {
                    "type": "object",
                    "description": "Evaluation dataset table ({builtin/dataset/factory, ...}) or 'train' to reuse [data] with shuffle=false.",
                },
            },
        },
    },
}


def get_schema(section: Optional[str] = None) -> Dict[str, Any]:
    """Return the hypergan-model/1 specification, optionally filtered to a section.

    Args:
        section: Optional section name, e.g. 'train', 'data', 'networks', 'losses'.

    Returns:
        Full schema dictionary or section-specific subschema.
    """
    if section is None:
        return MODEL_SCHEMA
    sections = MODEL_SCHEMA["sections"]
    if section in sections:
        return {"format": MODEL_SCHEMA["format"], "section": section, **sections[section]}
    valid = sorted(sections.keys())
    raise KeyError(f"Unknown schema section '{section}'; available sections: {', '.join(valid)}")
