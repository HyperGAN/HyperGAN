# HyperGAN documentation

Start with the [README](https://github.com/HyperGAN/HyperGAN/blob/8eba0e15a5c0865b8d8fdf603ef35edb8756f279/README.md) for installation and the CLI tour, and the [glossary](https://github.com/HyperGAN/HyperGAN/blob/8eba0e15a5c0865b8d8fdf603ef35edb8756f279/GLOSSARY.md) for terms. Pages below are grouped by who they are for.

## User guide

Writing a model file, preparing data, training, watching and recovering runs.

- [Configuration](configuration.md): every table and field of a `hypergan-model/1` model file.
- [Python API Reference](python-api.md): full reference for `hypergan.api`, typed dataclasses, and non-blocking execution.
- [HNDL Architecture Reference](hndl-reference.md): syntax, operators and configuration of neural networks in HNDL.
- [Train on your own images](custom-images.md): image folders, alpha compositing, and dataset checks.
- [Custom PyTorch modules & datasets](custom-pytorch.md): integrating custom modules, losses, and datasets.
- [Particle LoRAs and frozen-model hosts](particle-sliders.md): routed shared banks, training ownership, checkpoints and inference.
- [Building and deploying models](deployment.md): `hypergan build` edge artifacts (`bundle`, `onnx`, `safetensors`, `pt`, `pt2`) and `LoadedGenerator` inference.
- [Image-folder data](image-data.md): image folders, preprocessing and dataset checks.
- [Image previews and samples](image-previews.md): preview grids during training and `hypergan sample`.
- [Image FID evaluation](image-fid.md): the pinned FID protocol and its `fid` extra.
- [Whitepaper benchmark & diagnostic report](benchmarks.md): reproducible HyperGAN 2.2.0 / ParticleGAN 0.12.0 (`unified_v12`) vs Adam + R1 benchmarks with Inception/DINOv2 PRDC suites and sample grids.
- [Web Observatory](local-web.md): `hypergan view`, the dashboard, authentication and the REST/SSE API.
- [Detached remote mirror](remote-mirror.md): `hypergan mirror`, streaming remote Colab/cloud Masters (`--mirror`), 3-tier `--from` fan-out, and local Observatory recording.
- [Observe a run and request a checkpoint](observation.md): events, progress and on-demand checkpoints.
- [Recover training runs](recovery.md): checkpoints, resume and compatibility rules.
- [Native CUDA training](cuda.md): single-GPU training and the CUDA test gate.
- [Public execution profiles](execution.md) and [execution profiles and preflight](execution-profiles.md): running on several devices.
- [Federated training](federated.md): hierarchical asynchronous TCP training across GPUs, megacluster islands, and hosts without transmitting frozen backbones.
- [Multi-GPU readiness before a paid run](multigpu-readiness.md): local gates, larger GPU counts, transport settings and cloud recovery limits.
- [Bounded scaling benchmark](scaling-benchmark.md): fixed-batch or weak-scaling measurements locally and on Modal, with resource estimates and rank evidence.
- [Google Colab benchmark orchestrator](colab.md): crash-proof multi-VM Colab GPU training, checkpoint resume sync, and EMA bundle evaluation.
- [Container profile](docker.md): building and running the Docker image.
- [AMD ROCm readiness](rocm.md): ROCm support status and the preflight script; no ROCm hardware run backs it yet.
- [Migrating from historical HyperGAN](migration.md): legacy configurations and checkpoints.

## Recipes

Measured, production, or exploratory model recipes under `examples/` (canonical runnable set) and `examples/archive/` (historical research ablations).

- [CIFAR with a frozen pretrained critic](cifar-recipe.md): the first measured image recipe.
- [CIFAR tiny transformer with a feature-only critic](cifar-tiny-transformer.md)
- [Tiny transformer generator at 128px](tiny-transformer.md)
- [128px logos with the CIFAR feature-only recipe](logos-tiny-transformer-features.md)
- [Logo colorization](colorization.md)
- [RGB logo AE-GAN at 256×256](logos-ae-gan.md)
- [Eight-color words](color-words.md)
- [Text-to-Image ParticleGAN with SigLIP2 & Jev-Vision-0.8B](text-to-image-jev-siglip2.md)
- [Simple StyleTransformer at 128px](simple-styletransformer.md)
- [TransGAN 128px with the section 3.4 recipe](transgan-stable.md) and its [comparison with the official TransGAN implementation](transgan-upstream-comparison.md)
- [Image recipe numerical controls](image-core.md): trainable and frozen components, and the numerical settings the image recipes share.

## Internals

Contracts for contributors working on the engine, distributed execution and storage.

- [ParticleGAN integration](particlegan.md): the boundary between ParticleGAN and HyperGAN.
- [Native HNDL integration](hndl-upstream-requirements.md): the HNDL operators the image recipes need.
- [Shared training lifecycle](run-lifecycle.md)
- [Foldlite DB integration](foldlitedb.md): event storage and shared reducers.
- [Event maps and file-backed views](event-views.md): how metric events become viewer series.
- [Distributed numerical groundwork](distributed.md), [fixed-topology CPU recovery](distributed-recovery.md) and [CPU gradient accumulation](accumulation.md)
- [Local CPU worker supervision](cpu-workers.md) and [persistent CPU worker commands](cpu-worker-service.md)
- [Replicated run service](replicated-run-service.md), [replicated CUDA training](replicated-cuda.md) and [bounded observation for replicated runs](replicated-observation.md)
- [Local two-GPU NCCL readiness](gpu-readiness.md)
- [CI and PyPI releases](releasing.md)
- [Versioned API docs and assets on S3](s3-releases.md)

The test layout and how to run each tier are in [tests/README.md](https://github.com/HyperGAN/HyperGAN/blob/8eba0e15a5c0865b8d8fdf603ef35edb8756f279/tests/README.md). Dated design notes and experiment reports are in [reports/](https://github.com/HyperGAN/HyperGAN/tree/8eba0e15a5c0865b8d8fdf603ef35edb8756f279/reports), with older ones under `reports/archive/`.
