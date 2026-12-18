"""Strictly Torch-free dummy engine plugin fixture for unit tests.

Torch and HyperGAN runtime modules are imported lazily inside ``create_trainer``
and ``create_replicated_trainer`` so config resolution and ``hypergan validate``
can be verified Torch-free in a clean subprocess.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


class DummyStatefulEngine:
    """Minimal stateful engine plugin wrapping ReferenceTrainer with extra state and sync hooks."""

    name: str = "dummy_stateful"

    def resolve_defaults(self, preset: str | None) -> dict[str, Any]:
        if preset is None or preset == "basic":
            return {
                "optimizer": {"lr": 0.0005},
                "training": {"ema": 0.99},
                "engine": {
                    "name": self.name,
                    "args": {
                        "tag": "basic_default",
                        "sync_mode": "merge",
                        "emit_online": True,
                    },
                },
            }
        if preset == "no_engine_section":
            return {
                "optimizer": {"lr": 0.0004},
                "gradient_penalty": {"coeff": 0.5},
            }
        raise ValueError(f"Unknown dummy_stateful preset: {preset!r}")

    def validate_engine_args(self, args: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        del config
        allowed = {"tag", "sync_mode", "emit_online", "scale", "custom_validator"}
        unknown = sorted(set(args) - allowed)
        if unknown:
            raise ValueError(f"Unknown dummy_stateful engine args: {', '.join(unknown)}")
        tag = str(args.get("tag", "default"))
        sync_mode = str(args.get("sync_mode", "merge"))
        if sync_mode not in ("merge", "master", "local"):
            raise ValueError(f"dummy_stateful.sync_mode must be merge, master, or local; got {sync_mode!r}")
        emit_online = bool(args.get("emit_online", True))
        scale = float(args.get("scale", 1.0))
        if scale <= 0:
            raise ValueError("dummy_stateful.scale must be positive")
        custom_validator = bool(args.get("custom_validator", False))
        return {
            "tag": tag,
            "sync_mode": sync_mode,
            "emit_online": emit_online,
            "scale": scale,
            "custom_validator": custom_validator,
        }

    def metric_definitions(self, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
        args = (config.get("engine") or {}).get("args") or {}
        if not args.get("emit_online", True):
            return {}
        return {
            "online/dummy_err": {
                "label": "Online dummy error",
                "unit": "loss",
                "panel": "Online",
                "direction": "minimize",
                "owner": "generator",
                "description": "Pre-update online dummy error emitted by DummyStatefulEngine.",
            }
        }

    def create_trainer(self, config: dict[str, Any]) -> Any:
        import torch
        from hypergan.training import ReferenceTrainer

        args = deepcopy((config.get("engine") or {}).get("args") or {})

        class _DummyStatefulTrainer(ReferenceTrainer):
            def __init__(self, cfg: dict[str, Any]):
                super().__init__(cfg)
                self._engine_args = args
                self._sync_mode = str(args.get("sync_mode", "merge"))
                self._emit_online = bool(args.get("emit_online", True))
                self._scale = float(args.get("scale", 1.0))
                # Island-local state (like mem_state) — persisted in checkpoints, NEVER synced across islands.
                self.local_memory = torch.zeros(2, dtype=torch.float32, device=self.device)
                # Shared stats state (like prior manipulator stats) — persisted AND synced across islands.
                self.shared_stat_count = 0
                self.shared_stat_sum = torch.zeros(2, dtype=torch.float32, device=self.device)
                self.applied_sync_events: list[tuple[str, float, int]] = []
                if args.get("custom_validator", False):
                    self.validate_update_scalars = self._custom_validate

            def _custom_validate(self, row: dict[str, Any], objective_count: int) -> None:
                del objective_count
                if "custom/only" not in row:
                    raise ValueError("custom validator expected 'custom/only'")

            def update(self, batch=None, latent_draw=None, *, generator_batch=None, generator_latent_draw=None):
                row, last_batch = super().update(
                    batch,
                    latent_draw,
                    generator_batch=generator_batch,
                    generator_latent_draw=generator_latent_draw,
                )
                with torch.no_grad():
                    real_mean = last_batch["real"].detach().float().mean(dim=0)[:2].to(self.device)
                    if real_mean.numel() < 2:
                        real_mean = torch.nn.functional.pad(real_mean, (0, 2 - real_mean.numel()))
                    self.local_memory = self.local_memory * 0.5 + real_mean * self._scale
                    self.shared_stat_count += 1
                    self.shared_stat_sum = self.shared_stat_sum + real_mean
                if self._emit_online:
                    row["online/dummy_err"] = float((self.local_memory.pow(2).mean()).item())
                if self._engine_args.get("custom_validator", False):
                    row["custom/only"] = float(self.step)
                return row, last_batch

            def extra_state_dict(self) -> dict[str, Any]:
                return {
                    "local_memory": self.local_memory.detach().cpu().clone(),
                    "shared_stat_count": int(self.shared_stat_count),
                    "shared_stat_sum": self.shared_stat_sum.detach().cpu().clone(),
                }

            def load_extra_state_dict(self, state: dict[str, Any]) -> None:
                self.local_memory = state["local_memory"].detach().to(device=self.device, dtype=torch.float32).clone()
                self.shared_stat_count = int(state["shared_stat_count"])
                self.shared_stat_sum = state["shared_stat_sum"].detach().to(device=self.device, dtype=torch.float32).clone()

            def extract_engine_sync_state(self) -> dict[str, Any] | None:
                if self._sync_mode == "local":
                    return None
                return {
                    "shared_stat_count": int(self.shared_stat_count),
                    "shared_stat_sum": self.shared_stat_sum.detach().cpu().clone(),
                }

            def apply_engine_sync_state(
                self,
                state: dict[str, Any],
                *,
                role: str = "worker",
                weight: float = 1.0,
            ) -> None:
                peer_count = int(state["shared_stat_count"])
                peer_sum = state["shared_stat_sum"].detach().to(device=self.device, dtype=torch.float32)
                self.applied_sync_events.append((role, float(weight), peer_count))
                if self._sync_mode == "local":
                    return
                if self._sync_mode == "master":
                    if role == "worker":
                        self.shared_stat_count = peer_count
                        self.shared_stat_sum = peer_sum.clone()
                    return
                # sync_mode == "merge"
                if role == "master":
                    self.shared_stat_count += peer_count
                    self.shared_stat_sum = self.shared_stat_sum + peer_sum
                else:
                    self.shared_stat_count = peer_count
                    self.shared_stat_sum = peer_sum.clone()

        return _DummyStatefulTrainer(config)

    def create_replicated_trainer(
        self,
        config: dict[str, Any],
        *,
        world_size: int,
        accumulation_steps: int,
        execution: dict[str, Any],
    ) -> Any:
        from hypergan.distributed_training import ReplicatedTrainer

        return ReplicatedTrainer(
            config,
            world_size=world_size,
            accumulation_steps=accumulation_steps,
            execution=execution,
        )


def make_dummy_engine() -> DummyStatefulEngine:
    """Zero-arg factory function returning a DummyStatefulEngine instance."""
    return DummyStatefulEngine()
