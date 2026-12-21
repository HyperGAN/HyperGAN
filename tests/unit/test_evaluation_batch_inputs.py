"""Validation, runtime resolution, type safety, and backwards compatibility for ``batch.*`` evaluation inputs."""
from __future__ import annotations

import copy
import hashlib
import subprocess
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar, NamedTuple

import numpy as np
import pytest
import torch

import hypergan as hg
from hypergan.artifacts import bundle_state
from hypergan.config import (
    config_values,
    fingerprint,
    observation_fingerprint,
    resolve_config,
)
from hypergan.data import EvaluationDataExhausted, ImageFolder
from hypergan.item_data import collate
from hypergan.metric_evaluation_worker import evaluate_snapshot
from hypergan.metric_plugins import _factory, check_evaluation_data
from hypergan.model_file import ModelFileError, lower
from hypergan.plugin_functions import SnapshotFunction, _concat_parts, _detach_cpu
from hypergan.recipes import detach, move_tensors
from hypergan.training import ReferenceTrainer


class CustomReadOnlyMapping(Mapping):
    """Minimal non-dict ``collections.abc.Mapping`` subclass for container-consistency tests."""

    def __init__(self, data: dict):
        self._data = dict(data)

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class RefTuple(NamedTuple):
    ids: torch.Tensor
    tags: list[str]


class RichTypedBatchData:
    """Batch-level dataset emitting tensors, nested dicts, collated lists, NamedTuples, ndarrays, and strings."""

    def __init__(self, *, count: int = 16, include_real: bool = True, real_mode: str = "vector",
                 require_grad_weight: bool = False, nan_weight: bool = False,
                 bad_field: str | None = None, huge_prompt_bytes: int = 0):
        self.count = int(count)
        self.include_real = bool(include_real)
        self.real_mode = str(real_mode)
        self.require_grad_weight = bool(require_grad_weight)
        self.nan_weight = bool(nan_weight)
        self.bad_field = bad_field
        self.huge_prompt_bytes = int(huge_prompt_bytes)
        self.cursor = 0

    def __len__(self) -> int:
        return self.count

    def resume_identity(self):
        return {
            "kind": "rich_typed_batch_data",
            "count": self.count,
            "include_real": self.include_real,
            "real_mode": self.real_mode,
        }

    def __call__(self, batch_size: int, *, generator: torch.Generator):
        if self.cursor + batch_size > self.count:
            raise EvaluationDataExhausted("RichTypedBatchData exhausted")
        ids = torch.arange(self.cursor, self.cursor + batch_size, dtype=torch.int64)
        self.cursor += batch_size

        batch: dict = {}
        if self.include_real:
            if self.real_mode == "row_id":
                batch["real"] = ids.clone()
            elif self.real_mode == "row_id_float":
                batch["real"] = ids.to(torch.float32).unsqueeze(1)
            else:
                batch["real"] = torch.stack([ids.to(torch.float32), ids.to(torch.float32) * 0.5], dim=1)

        weight = (ids.to(torch.float32) + 1.0)
        if self.nan_weight:
            weight = weight.clone()
            weight[0] = float("nan")
        if self.require_grad_weight:
            weight = weight.clone().requires_grad_(True)

        prompts = [f"prompt-{int(i)}" for i in ids.tolist()]
        if self.huge_prompt_bytes > 0:
            prompts = ["x" * self.huge_prompt_bytes for _ in prompts]

        tags = [f"tag-{int(i) % 3}" for i in ids.tolist()]
        batch.update({
            "condition": torch.stack([ids.to(torch.float32) * 0.25, ids.to(torch.float32) * -0.5], dim=1),
            "row_id": ids,
            "weight": weight,
            "prompt": prompts,
            "episode_id": [100 + int(i) for i in ids.tolist()],
            "records": [
                {"row": int(i), "tag": tags[k], "optional": (None if int(i) % 2 else f"opt-{int(i)}")}
                for k, i in enumerate(ids.tolist())
            ],
            "meta": {
                "id": ids + 1000,
                "tag": tags,
                "nested_score": weight * 2.0,
            },
            "pair": [ids.to(torch.float32).unsqueeze(1), (ids.to(torch.float32) + 10.0).unsqueeze(1)],
            "tuple_pair": (ids.to(torch.float32).unsqueeze(1), (ids.to(torch.float32) + 20.0).unsqueeze(1)),
            "mixed_pair": [ids.to(torch.float32).unsqueeze(1), prompts],
            "readonly_meta": MappingProxyType({"weight": weight, "tag": tags}),
            "custom_mapping": CustomReadOnlyMapping({"weight": weight, "tag": tags}),
            "named_ref": RefTuple(ids=ids + 500, tags=tags),
            "np_scores": np.arange(len(ids), dtype=np.float32) + 0.25,
        })

        if self.bad_field == "wrong_tensor_len":
            batch["bad"] = torch.zeros(batch_size + 1, 2)
        elif self.bad_field == "scalar_tensor":
            batch["bad"] = torch.tensor(1.0)
        elif self.bad_field == "bare_str":
            # Same character length as batch_size, but scalar str rather than sequence of strings.
            batch["bad"] = "a" * batch_size
        elif self.bad_field == "wrong_list_len":
            batch["bad"] = ["only-one"] * (batch_size + 1)
        elif self.bad_field == "empty_dict":
            batch["bad"] = {}
        elif self.bad_field == "bare_int":
            batch["bad"] = 42
        elif self.bad_field == "nan_float_list":
            batch["scores"] = [float("nan") if k == 0 else float(k) for k in range(batch_size)]

        return batch


class RichItemDataset:
    """Item-level dataset returning tensors, ints, strings, and nested metadata dicts."""

    def __init__(self, count: int = 10):
        self.count = int(count)

    def __len__(self) -> int:
        return self.count

    def identity(self):
        return {"kind": "rich_item_dataset", "count": self.count}

    def __getitem__(self, index: int):
        return {
            "real": torch.tensor([float(index), float(index) * 0.5], dtype=torch.float32),
            "row_id": index,
            "prompt": f"item-prompt-{index}",
            "optional_note": None if index % 2 else f"note-{index}",
            "meta": {
                "tag": f"t-{index % 2}",
                "score": float(index) + 0.5,
            },
        }


class TypedFieldsEvaluator:
    """Custom snapshot plugin consuming tensor and non-tensor ``batch.*`` reference fields."""

    def describe(self):
        return {
            "kind": "scalars",
            "outputs": {
                "row_id_sum": {"label": "Row ID Sum", "unit": "count", "direction": "none"},
                "prompt_matches": {"label": "Prompt Matches", "unit": "count", "direction": "maximize"},
                "meta_id_offset": {"label": "Meta ID Offset", "unit": "count", "direction": "none"},
                "np_score_sum": {"label": "NumPy Score Sum", "unit": "value", "direction": "none"},
            },
        }

    def evaluate(self, *, batches, context):
        total_row_id = 0
        prompt_matches = 0
        meta_offset_total = 0
        np_score_sum = 0.0
        seen = 0

        for batch in batches:
            gen = batch["generated"]
            row_id = batch["row_id"]
            weight = batch["weight"]
            prompts = batch["prompt"]
            episode_ids = batch["episode_id"]
            records = batch["records"]
            meta_id = batch["meta_id"]
            meta_tag = batch["meta_tag"]
            meta_all = batch["meta_all"]
            pair0 = batch["pair0"]
            named_ids = batch["named_ids"]
            np_scores = batch["np_scores"]

            bsz = len(gen)
            assert isinstance(gen, torch.Tensor) and not gen.requires_grad
            assert isinstance(row_id, torch.Tensor) and row_id.dtype == torch.int64 and not row_id.requires_grad
            assert isinstance(weight, torch.Tensor) and not weight.requires_grad
            assert gen.device == row_id.device == weight.device == meta_id.device == pair0.device == named_ids.device
            assert isinstance(prompts, list) and len(prompts) == bsz
            assert isinstance(episode_ids, list) and len(episode_ids) == bsz
            assert isinstance(records, list) and len(records) == bsz
            assert isinstance(meta_tag, list) and len(meta_tag) == bsz
            assert isinstance(meta_all, dict) and set(meta_all) == {"id", "tag", "nested_score"}
            assert not meta_all["nested_score"].requires_grad
            assert isinstance(np_scores, np.ndarray) and len(np_scores) == bsz

            for k, rid in enumerate(row_id.tolist()):
                if prompts[k] == f"prompt-{rid}" and episode_ids[k] == 100 + rid:
                    prompt_matches += 1
                assert records[k]["row"] == rid
                assert records[k]["tag"] == meta_tag[k] == f"tag-{rid % 3}"
                assert int(named_ids[k].item()) == rid + 500
                assert float(pair0[k, 0].item()) == float(rid)

            total_row_id += int(row_id.sum().item())
            meta_offset_total += int((meta_id - row_id).sum().item())
            np_score_sum += float(np_scores.sum())
            seen += bsz

        assert seen == context["sample_count"]
        return {
            "row_id_sum": total_row_id,
            "prompt_matches": prompt_matches,
            "meta_id_offset": meta_offset_total,
            "np_score_sum": np_score_sum,
        }


class ConditionalGenerator(torch.nn.Module):
    """Minimal conditional generator consuming ``latent`` and ``batch.condition``."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 2)

    def forward(self, x, cond):
        return self.proj(x) * 0.0 + cond


class ConditionalMatchEvaluator:
    """Verifies generator output matches ``batch.condition`` alongside non-tensor ``batch.prompt``."""

    def describe(self):
        return {"kind": "scalar", "label": "Cond Match", "unit": "value", "direction": "minimize"}

    def evaluate(self, *, batches, context):
        max_err = 0.0
        seen = 0
        for batch in batches:
            gen = batch["generated"]
            cond = batch["cond"]
            prompts = batch["prompt"]
            assert not gen.requires_grad and not cond.requires_grad
            assert gen.device == cond.device
            assert len(gen) == len(cond) == len(prompts)
            max_err = max(max_err, float((gen - cond).abs().max().item()))
            seen += len(gen)
        assert seen == context["sample_count"]
        return max_err


class NoRealFieldEvaluator:
    """Evaluator binding only generated + typed ``batch.*`` fields (no ``evaluation.reference`` / ``batch.real``)."""

    def describe(self):
        return {"kind": "scalar", "label": "Prompt Count", "unit": "count", "direction": "maximize"}

    def evaluate(self, *, batches, context):
        matched = 0
        for batch in batches:
            assert "reference" not in batch
            assert len(batch["generated"]) == len(batch["row_id"]) == len(batch["prompt"])
            for rid, prompt in zip(batch["row_id"].tolist(), batch["prompt"]):
                if prompt == f"prompt-{rid}":
                    matched += 1
        return float(matched)


class LegacyRowIdEvaluator:
    """Backwards-compatible evaluator using ``real_mode = 'row_id'`` + side-channel lookup."""

    SIDE_CHANNEL_LOOKUP: ClassVar[dict[int, str]] = {i: f"prompt-{i}" for i in range(32)}

    def describe(self):
        return {"kind": "scalar", "label": "Legacy Row ID Lookup", "unit": "count", "direction": "maximize"}

    def evaluate(self, *, batches, context):
        hits = 0
        for batch in batches:
            gen = batch["generated"]
            ref = batch["reference"]
            assert isinstance(gen, torch.Tensor) and isinstance(ref, torch.Tensor)
            assert len(gen) == len(ref)
            for rid in ref.reshape(-1).to(torch.int64).tolist():
                if self.SIDE_CHANNEL_LOOKUP.get(rid) == f"prompt-{rid}":
                    hits += 1
        return float(hits)


def score_concat_typed(generated, row_id, prompt, meta, records=None):
    """Plain function for ``SnapshotFunction(reduce='concat')`` over tensor + non-tensor fields."""
    assert isinstance(generated, torch.Tensor) and not generated.requires_grad
    assert isinstance(row_id, torch.Tensor) and not row_id.requires_grad
    assert isinstance(prompt, list) and len(prompt) == len(generated) == len(row_id)
    assert isinstance(meta, dict)
    assert isinstance(meta["tag"], list) and len(meta["tag"]) == len(generated)
    assert isinstance(meta["score"], torch.Tensor) and len(meta["score"]) == len(generated)
    if records is not None:
        assert isinstance(records, list) and len(records) == len(generated)
    matches = sum(1 for rid, text in zip(row_id.tolist(), prompt) if text.endswith(f"-{rid}"))
    return float(matches)


def score_stream_typed(batches):
    """Plain function for ``SnapshotFunction(reduce='stream')`` over tensor + non-tensor fields."""
    total = 0
    for batch in batches:
        for rid, text in zip(batch["row_id"].tolist(), batch["prompt"]):
            if text.endswith(f"-{rid}"):
                total += 1
    return float(total)


def score_struct_of_arrays(generated, pair, tuple_pair, mixed_pair, readonly_meta, custom_mapping, records):
    """Verify column-wise struct-of-arrays concatenation and per-sample list flattening."""
    n = len(generated)
    assert isinstance(pair, list) and len(pair) == 2
    assert isinstance(pair[0], torch.Tensor) and pair[0].shape == (n, 1)
    assert isinstance(pair[1], torch.Tensor) and pair[1].shape == (n, 1)
    assert isinstance(tuple_pair, tuple) and len(tuple_pair) == 2
    assert isinstance(tuple_pair[0], torch.Tensor) and tuple_pair[0].shape == (n, 1)
    assert isinstance(tuple_pair[1], torch.Tensor) and tuple_pair[1].shape == (n, 1)
    assert isinstance(mixed_pair, list) and len(mixed_pair) == 2
    assert isinstance(mixed_pair[0], torch.Tensor) and mixed_pair[0].shape == (n, 1)
    assert isinstance(mixed_pair[1], list) and len(mixed_pair[1]) == n
    assert all(isinstance(s, str) for s in mixed_pair[1])
    assert isinstance(readonly_meta, dict) and set(readonly_meta) == {"weight", "tag"}
    assert isinstance(readonly_meta["weight"], torch.Tensor) and readonly_meta["weight"].shape == (n,)
    assert not readonly_meta["weight"].requires_grad
    assert isinstance(readonly_meta["tag"], list) and len(readonly_meta["tag"]) == n
    assert isinstance(custom_mapping, dict) and set(custom_mapping) == {"weight", "tag"}
    assert isinstance(custom_mapping["weight"], torch.Tensor) and custom_mapping["weight"].shape == (n,)
    assert not custom_mapping["weight"].requires_grad
    assert isinstance(records, list) and len(records) == n
    assert all(isinstance(r, dict) for r in records)
    return float(pair[0].sum().item() + tuple_pair[0].sum().item())


@pytest.fixture(autouse=True)
def _single_thread_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _base_snapshot_spec(inputs, *, data_factory="gaussian_grid", data_args=None, factory="uninstalled.metrics:Eval"):
    return {
        "factory": factory,
        "mode": "snapshot",
        "trigger": "manual",
        "inputs": dict(inputs),
        "evaluation": {
            "device": "cpu",
            "sample_count": 7,
            "batch_size": 3,
            "seed": 42,
            "data": {"factory": data_factory, "args": dict(data_args or {})},
        },
    }


def _make_snapshot(tmp_path, custom_metrics, *, extra_components=None):
    config = resolve_config({})
    config["training"]["device"] = "cpu"
    config["prior"]["args"]["num_particles"] = 16
    if extra_components:
        config["components"].update(extra_components)
    config["metrics"]["custom"] = custom_metrics
    resolved = resolve_config(config_values(config))
    trainer = ReferenceTrainer(resolved)
    trainer.artifact_identity = {"run_id": "test-run", "attempt_id": "attempt-1"}
    bundle = bundle_state(trainer, {"real": torch.zeros(2, 2)}, include_evaluation_components=True)
    path = tmp_path / "snapshot.pt"
    torch.save(bundle, path)
    return trainer, path


def _run_eval(path, spec, identity):
    expected = _factory(spec["factory"], spec["args"])[1]
    return evaluate_snapshot(spec, expected, str(path), hashlib.sha256(path.read_bytes()).hexdigest(), identity)


# ---------------------------------------------------------------------------
# 1. Config & Model-File Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inputs",
    [
        {"generated": "evaluation.generated", "row_id": "batch.row_id"},
        {"generated": "evaluation.generated", "reference": "evaluation.reference", "prompt": "batch.prompt"},
        {"generated": "evaluation.generated", "meta_id": "batch.meta.id", "pair0": "batch.pair.0"},
        {"generated": "evaluation.generated", "real": "batch.real"},
        {"row_id": "batch.row_id", "nested": "batch.a.b.c"},
    ],
)
def test_validation_accepts_valid_batch_bindings_and_keeps_fingerprint_stable(inputs):
    base = resolve_config({})
    cfg = resolve_config({"metrics": {"custom": {"typed_eval": _base_snapshot_spec(inputs)}}})
    assert cfg["metrics"]["custom"]["typed_eval"]["inputs"] == inputs
    assert fingerprint(cfg) == fingerprint(base)
    assert observation_fingerprint(cfg) != observation_fingerprint(base)


def test_validation_with_batch_inputs_stays_torch_free():
    code = (
        "import sys; from hypergan.config import resolve_config; "
        "resolve_config({'metrics': {'custom': {'ev': {'factory': 'uninstalled.mod:Eval', 'mode': 'snapshot', "
        "'trigger': 'manual', 'inputs': {'generated': 'evaluation.generated', 'row_id': 'batch.row_id', "
        "'meta': 'batch.meta.tag'}, 'evaluation': {'device': 'cpu', 'sample_count': 4, 'batch_size': 2, "
        "'seed': 1, 'data': {'factory': 'gaussian_grid', 'args': {}}}}}}}); "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "bad_source, match",
    [
        ("batch", r"malformed batch binding"),
        ("batch.", r"malformed batch binding"),
        ("batch..row_id", r"malformed batch binding"),
        ("batch.row_id.", r"malformed batch binding"),
        ("batch. ", r"malformed batch binding"),
        ("batch.row id", r"malformed batch binding"),
        ("batch.\trow", r"malformed batch binding"),
        ("components", r"malformed component binding"),
        ("components.", r"malformed component binding"),
        ("components.enc.", r"malformed component binding"),
        ("components. ", r"malformed component binding"),
        ("", r"unsupported source"),
        ("update.g_loss", r"unsupported source"),
        ("latent", r"unsupported source"),
        ("candidate", r"unsupported source"),
        ("prior.means", r"unsupported source"),
        ("generated", r"unsupported source"),
        ("reference", r"unsupported source"),
        ("evaluation.unknown", r"unsupported source"),
        ("evaluation.reference.", r"unsupported source"),
        ("unknown.field", r"unsupported source"),
    ],
)
def test_validation_rejects_malformed_batch_and_invalid_snapshot_inputs(bad_source, match):
    spec = _base_snapshot_spec({"generated": "evaluation.generated", "bad": bad_source})
    with pytest.raises(ValueError, match=match):
        resolve_config({"metrics": {"custom": {"typed_eval": spec}}})


def test_scalar_metrics_still_reject_batch_bindings():
    spec = {
        "factory": "uninstalled.metrics:Scalar",
        "inputs": {"row_id": "batch.row_id"},
    }
    with pytest.raises(ValueError, match="supported update scalars"):
        resolve_config({"metrics": {"custom": {"bad_scalar": spec}}})


def test_model_file_lower_and_lift_roundtrip_batch_eval_inputs():
    model_spec = {
        "format": "hypergan-model/1",
        "data": {"builtin": "gaussian_grid"},
        "networks": {
            "g": {"role": "generator", "source": "linear()", "input_shape": ["B", 4], "output_shape": ["B", 2], "inputs": {"x": "latent"}},
            "d": {"role": "critic", "source": "linear()", "input_shape": ["B", 2], "output_shape": ["B", 1], "inputs": {"x": "candidate"}},
        },
        "losses": [{"type": "adversarial", "critic": "d"}],
        "evaluations": {
            "typed_eval": {
                "factory": f"{__name__}:TypedFieldsEvaluator",
                "device": "cpu",
                "samples": 8,
                "batch_size": 4,
                "seed": 7,
                "data": "train",
                "inputs": {
                    "generated": "generated",
                    "reference": "reference",
                    "row_id": "batch.row_id",
                    "meta_tag": "batch.meta.tag",
                },
            }
        },
    }
    lowered = lower(model_spec)
    resolved = resolve_config(lowered)
    expected_inputs = {
        "generated": "evaluation.generated",
        "reference": "evaluation.reference",
        "row_id": "batch.row_id",
        "meta_tag": "batch.meta.tag",
    }
    assert resolved["metrics"]["custom"]["typed_eval"]["inputs"] == expected_inputs

    lifted = hg.lift(resolved)
    assert lifted.spec["evaluations"]["typed_eval"]["inputs"] == {
        "generated": "generated",
        "reference": "reference",
        "row_id": "batch.row_id",
        "meta_tag": "batch.meta.tag",
    }
    re_lowered = lower(lifted.spec)
    assert re_lowered["metrics"]["custom"]["typed_eval"]["inputs"] == expected_inputs


@pytest.mark.parametrize("bad_binding", ["batch.", "batch..field", "unknown.field"])
def test_model_file_lower_rejects_malformed_batch_bindings(bad_binding):
    model_spec = {
        "format": "hypergan-model/1",
        "data": {"builtin": "gaussian_grid"},
        "networks": {
            "g": {"role": "generator", "source": "linear()", "input_shape": ["B", 4], "output_shape": ["B", 2], "inputs": {"x": "latent"}},
            "d": {"role": "critic", "source": "linear()", "input_shape": ["B", 2], "output_shape": ["B", 1], "inputs": {"x": "candidate"}},
        },
        "losses": [{"type": "adversarial", "critic": "d"}],
        "evaluations": {
            "bad_eval": {
                "factory": "uninstalled.mod:Eval",
                "samples": 8,
                "batch_size": 4,
                "seed": 7,
                "data": "train",
                "inputs": {"generated": "generated", "bad": bad_binding},
            }
        },
    }
    with pytest.raises(ModelFileError):
        lower(model_spec)


def test_model_file_bare_batch_and_whitespace_rejected_on_resolve():
    for bad_binding in ("batch", "batch. "):
        model_spec = {
            "format": "hypergan-model/1",
            "data": {"builtin": "gaussian_grid"},
            "networks": {
                "g": {"role": "generator", "source": "linear()", "input_shape": ["B", 4], "output_shape": ["B", 2], "inputs": {"x": "latent"}},
                "d": {"role": "critic", "source": "linear()", "input_shape": ["B", 2], "output_shape": ["B", 1], "inputs": {"x": "candidate"}},
            },
            "losses": [{"type": "adversarial", "critic": "d"}],
            "evaluations": {
                "bad_eval": {
                    "factory": "uninstalled.mod:Eval",
                    "samples": 8,
                    "batch_size": 4,
                    "seed": 7,
                    "data": "train",
                    "inputs": {"generated": "generated", "bad": bad_binding},
                }
            },
        }
        with pytest.raises(ValueError, match="malformed batch binding"):
            resolve_config(lower(model_spec))


def test_reference_data_shuffle_guard_treats_batch_real_like_reference():
    spec_real = _base_snapshot_spec(
        {"generated": "evaluation.generated", "real": "batch.real"},
        data_factory="image_folder",
        data_args={"root": "/images", "height": 4, "width": 4},
    )
    with pytest.raises(ValueError, match="image_folder reference data must set shuffle = false"):
        resolve_config({"metrics": {"custom": {"ev": spec_real}}})

    # Non-real conditioning/metadata batch binding is permitted on shuffled image_folder.
    spec_labels = _base_snapshot_spec(
        {"generated": "evaluation.generated", "labels": "batch.labels"},
        data_factory="image_folder",
        data_args={"root": "/images", "height": 4, "width": 4, "labels": True},
    )
    resolve_config({"metrics": {"custom": {"ev": spec_labels}}})

    folder = object.__new__(ImageFolder)
    folder.shuffle, folder.entries = True, [{}] * 4
    with pytest.raises(ValueError, match="Reference evaluation data must not shuffle"):
        check_evaluation_data(folder, {"sample_count": 2}, {"real": "batch.real"})
    check_evaluation_data(folder, {"sample_count": 2}, {"labels": "batch.labels"})
    with pytest.raises(EvaluationDataExhausted):
        check_evaluation_data(folder, {"sample_count": 5}, {"labels": "batch.labels"})


# ---------------------------------------------------------------------------
# 2. Runtime Execution Tests (Tensors, Typed Non-Tensor Fields, ItemData, SnapshotFunction)
# ---------------------------------------------------------------------------


def test_runtime_custom_evaluator_receives_tensor_and_typed_non_tensor_batch_fields(tmp_path):
    inputs = {
        "generated": "evaluation.generated",
        "reference": "evaluation.reference",
        "row_id": "batch.row_id",
        "weight": "batch.weight",
        "prompt": "batch.prompt",
        "episode_id": "batch.episode_id",
        "records": "batch.records",
        "meta_id": "batch.meta.id",
        "meta_tag": "batch.meta.tag",
        "meta_all": "batch.meta",
        "pair0": "batch.pair.0",
        "named_ids": "batch.named_ref.ids",
        "np_scores": "batch.np_scores",
    }
    spec = _base_snapshot_spec(
        inputs,
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "require_grad_weight": True},
        factory=f"{__name__}:TypedFieldsEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"typed": spec})
    result = _run_eval(path, trainer.config["metrics"]["custom"]["typed"], trainer.artifact_identity)

    # sample_count=7, batch_size=3 -> batches of sizes 3, 3, 1 (row IDs 0..6)
    assert result["values"]["row_id_sum"] == sum(range(7))
    assert result["values"]["prompt_matches"] == 7
    assert result["values"]["meta_id_offset"] == 7000
    # Batch 0: 0.25+1.25+2.25=3.75; Batch 1: 3.75; Batch 2: 0.25 -> 7.75
    assert result["values"]["np_score_sum"] == pytest.approx(7.75)
    assert result["protocol"]["inputs"] == inputs


def test_runtime_batch_fields_work_without_real_key_when_reference_unused(tmp_path):
    spec = _base_snapshot_spec(
        {"generated": "evaluation.generated", "row_id": "batch.row_id", "prompt": "batch.prompt"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "include_real": False},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"no_real": spec})
    result = _run_eval(path, trainer.config["metrics"]["custom"]["no_real"], trainer.artifact_identity)
    assert result["value"] == 7.0

    # If reference IS requested on a dataset omitting 'real', fail clearly.
    spec_with_ref = copy.deepcopy(trainer.config["metrics"]["custom"]["no_real"])
    spec_with_ref["inputs"]["reference"] = "evaluation.reference"
    with pytest.raises(ValueError, match="Evaluation data must return a batched real tensor"):
        _run_eval(path, spec_with_ref, trainer.artifact_identity)


def test_runtime_shared_batch_condition_between_generator_and_evaluator(tmp_path):
    config = resolve_config({})
    config["training"]["device"] = "cpu"
    config["prior"]["args"]["num_particles"] = 16
    config["components"]["generator"] = {
        "factory": f"{__name__}:ConditionalGenerator",
        "args": {},
        "inputs": {"x": "latent", "cond": "batch.condition"},
        "trainable": True,
    }
    config["metrics"]["custom"] = {
        "cond_match": _base_snapshot_spec(
            {"generated": "evaluation.generated", "cond": "batch.condition", "prompt": "batch.prompt"},
            data_factory=f"{__name__}:RichTypedBatchData",
            data_args={"count": 10, "include_real": False},
            factory=f"{__name__}:ConditionalMatchEvaluator",
        )
    }
    trainer = ReferenceTrainer(resolve_config(config_values(config)))
    trainer.artifact_identity = {"run_id": "cond-run", "attempt_id": "attempt-1"}
    bundle = bundle_state(trainer, {"real": torch.zeros(2, 2), "condition": torch.zeros(2, 2)}, include_evaluation_components=True)
    path = tmp_path / "cond_snapshot.pt"
    torch.save(bundle, path)
    result = _run_eval(path, trainer.config["metrics"]["custom"]["cond_match"], trainer.artifact_identity)
    assert result["value"] == pytest.approx(0.0)


def test_item_data_collate_and_snapshot_function_concat_and_stream(tmp_path):
    # Direct collate check with strings, None, ints, nested dicts.
    collated = collate([
        {"real": torch.zeros(2), "row_id": 0, "prompt": "a", "opt": None, "meta": {"tag": "x", "score": 1.0}},
        {"real": torch.ones(2), "row_id": 1, "prompt": "b", "opt": "ok", "meta": {"tag": "y", "score": 2.0}},
    ])
    assert collated["prompt"] == ["a", "b"]
    assert collated["opt"] == [None, "ok"]
    assert collated["meta"]["tag"] == ["x", "y"]
    assert collated["meta"]["score"].tolist() == [1.0, 2.0]

    # End-to-end SnapshotFunction(reduce="concat") over ItemData.
    concat_spec = {
        "factory": "hypergan.plugin_functions:SnapshotFunction",
        "args": {"fn": f"{__name__}:score_concat_typed", "reduce": "concat", "kind": "scalar"},
        "mode": "snapshot",
        "trigger": "manual",
        "inputs": {
            "generated": "evaluation.generated",
            "row_id": "batch.row_id",
            "prompt": "batch.prompt",
            "meta": "batch.meta",
        },
        "evaluation": {
            "device": "cpu",
            "sample_count": 7,
            "batch_size": 3,
            "seed": 11,
            "data": {
                "factory": "hypergan.item_data:ItemData",
                "args": {"dataset": f"{__name__}:RichItemDataset", "args": {"count": 10}, "shuffle": False},
            },
        },
    }
    stream_spec = copy.deepcopy(concat_spec)
    stream_spec["args"] = {"fn": f"{__name__}:score_stream_typed", "reduce": "stream", "kind": "scalar"}
    trainer, path = _make_snapshot(tmp_path, {"fn_concat": concat_spec, "fn_stream": stream_spec})

    concat_result = _run_eval(path, trainer.config["metrics"]["custom"]["fn_concat"], trainer.artifact_identity)
    stream_result = _run_eval(path, trainer.config["metrics"]["custom"]["fn_stream"], trainer.artifact_identity)
    assert concat_result["value"] == 7.0
    assert stream_result["value"] == 7.0

    # Also verify SnapshotFunction concat handles list[dict] per-sample records across batches.
    fn_adapter = SnapshotFunction(f"{__name__}:score_concat_typed", reduce="concat")
    batches = iter([
        {
            "generated": torch.zeros(2, 2),
            "row_id": torch.tensor([0, 1]),
            "prompt": ["p-0", "p-1"],
            "meta": {"tag": ["a", "b"], "score": torch.tensor([1.0, 2.0])},
            "records": [{"id": 0}, {"id": 1}],
        },
        {
            "generated": torch.zeros(1, 2),
            "row_id": torch.tensor([2]),
            "prompt": ["p-2"],
            "meta": {"tag": ["c"], "score": torch.tensor([3.0])},
            "records": [{"id": 2}],
        },
    ])
    assert fn_adapter.evaluate(batches=batches, context={}) == 3.0


@pytest.mark.parametrize("sample_count, batch_size", [(4, 2), (5, 2)])
def test_snapshot_function_concat_struct_of_arrays_and_non_dict_mappings(tmp_path, sample_count, batch_size):
    """Equal-size batches with batch_size == len(field), plain tuples, mixed lists, and non-dict Mappings."""
    spec = {
        "factory": "hypergan.plugin_functions:SnapshotFunction",
        "args": {"fn": f"{__name__}:score_struct_of_arrays", "reduce": "concat", "kind": "scalar"},
        "mode": "snapshot",
        "trigger": "manual",
        "inputs": {
            "generated": "evaluation.generated",
            "pair": "batch.pair",
            "tuple_pair": "batch.tuple_pair",
            "mixed_pair": "batch.mixed_pair",
            "readonly_meta": "batch.readonly_meta",
            "custom_mapping": "batch.custom_mapping",
            "records": "batch.records",
        },
        "evaluation": {
            "device": "cpu",
            "sample_count": sample_count,
            "batch_size": batch_size,
            "seed": 17,
            "data": {
                "factory": f"{__name__}:RichTypedBatchData",
                "args": {"count": 10, "require_grad_weight": True},
            },
        },
    }
    trainer, path = _make_snapshot(tmp_path, {"soa": spec})
    result = _run_eval(path, trainer.config["metrics"]["custom"]["soa"], trainer.artifact_identity)
    assert result["value"] == pytest.approx(2.0 * sum(range(sample_count)))


def test_mapping_consistency_across_detach_move_tensors_and_concat_helpers():
    """Non-dict Mapping subclasses (MappingProxyType, custom Mapping) detach, move, and concat consistently."""
    t_a = torch.tensor([1.0, 2.0], requires_grad=True)
    t_b = torch.tensor([3.0, 4.0], requires_grad=True)
    proxy = MappingProxyType({"x": t_a, "tags": ["a", "b"]})
    custom = CustomReadOnlyMapping({"x": t_b, "tags": ["c", "d"]})

    detached_proxy = detach(proxy)
    detached_custom = detach(custom)
    assert isinstance(detached_proxy, dict) and not detached_proxy["x"].requires_grad
    assert isinstance(detached_custom, dict) and not detached_custom["x"].requires_grad

    moved_proxy = move_tensors(proxy, "cpu")
    moved_custom = move_tensors(custom, "cpu")
    assert isinstance(moved_proxy, dict) and moved_proxy["x"].device.type == "cpu"
    assert isinstance(moved_custom, dict) and moved_custom["x"].device.type == "cpu"

    cpu_proxy = _detach_cpu(proxy)
    cpu_custom = _detach_cpu(custom)
    assert isinstance(cpu_proxy, dict) and not cpu_proxy["x"].requires_grad
    assert isinstance(cpu_custom, dict) and not cpu_custom["x"].requires_grad

    # Direct _concat_parts on raw non-dict Mappings (even without prior _detach_cpu)
    concat_proxy = _concat_parts([proxy, MappingProxyType({"x": t_b.detach(), "tags": ["c", "d"]})], batch_sizes=[2, 2])
    assert concat_proxy["x"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert concat_proxy["tags"] == ["a", "b", "c", "d"]

    # Direct _concat_parts on ragged per-sample lists of tensors and lists of ints still flatten cleanly
    ragged_tensors = _concat_parts(
        [[torch.zeros(3, 1), torch.ones(5, 1)], [torch.zeros(4, 1), torch.ones(6, 1)]],
        batch_sizes=[2, 2],
    )
    assert len(ragged_tensors) == 4 and [t.shape[0] for t in ragged_tensors] == [3, 5, 4, 6]
    ragged_ints = _concat_parts([[[1, 2, 3], [4]], [[5, 6], [7, 8, 9]]], batch_sizes=[2, 2])
    assert ragged_ints == [[1, 2, 3], [4], [5, 6], [7, 8, 9]]

    # Mixed tuple struct-of-arrays (tensor + list[str]) with equal batch sizes == tuple length
    mixed_tuple = _concat_parts(
        [(torch.tensor([[0.0], [1.0]]), ["a", "b"]), (torch.tensor([[2.0], [3.0]]), ["c", "d"])],
        batch_sizes=[2, 2],
    )
    assert isinstance(mixed_tuple, tuple) and len(mixed_tuple) == 2
    assert mixed_tuple[0].shape == (4, 1)
    assert mixed_tuple[1] == ["a", "b", "c", "d"]


# ---------------------------------------------------------------------------
# 3. Missing Batch Key, Malformed Runtime Paths, Finiteness, and Budget Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inputs, match",
    [
        (
            {"generated": "evaluation.generated", "missing": "batch.does_not_exist"},
            r"Evaluation input 'missing' bound to 'batch\.does_not_exist' not found in evaluation batch.*missing key 'does_not_exist'.*available batch keys",
        ),
        (
            {"generated": "evaluation.generated", "missing_nested": "batch.meta.nope"},
            r"Evaluation input 'missing_nested' bound to 'batch\.meta\.nope' failed at segment 'nope' of 'batch\.meta'.*available keys",
        ),
        (
            {"generated": "evaluation.generated", "bad_idx": "batch.pair.9"},
            r"Evaluation input 'bad_idx' bound to 'batch\.pair\.9' index 9 out of range for 'batch\.pair'",
        ),
        (
            {"generated": "evaluation.generated", "non_int": "batch.pair.foo"},
            r"Evaluation input 'non_int' bound to 'batch\.pair\.foo' cannot index list 'batch\.pair' with non-integer segment 'foo'",
        ),
        (
            {"generated": "evaluation.generated", "leaf_trav": "batch.real.foo"},
            r"Evaluation input 'leaf_trav' bound to 'batch\.real\.foo' cannot traverse into Tensor at segment 'foo' of 'batch\.real'",
        ),
        (
            {"generated": "evaluation.generated", "scalar_item": "batch.prompt.0"},
            r"Evaluation batch field 'batch\.prompt\.0' must be a batched tensor, array, mapping, or sequence of length 3, got str",
        ),
    ],
)
def test_runtime_missing_and_invalid_batch_key_errors(tmp_path, inputs, match):
    spec = _base_snapshot_spec(
        inputs,
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"err": spec})
    with pytest.raises(ValueError, match=match):
        _run_eval(path, trainer.config["metrics"]["custom"]["err"], trainer.artifact_identity)


@pytest.mark.parametrize("malformed", ["batch", "batch."])
def test_runtime_direct_evaluate_snapshot_rejects_malformed_batch_binding(tmp_path, malformed):
    spec = _base_snapshot_spec(
        {"generated": "evaluation.generated", "row_id": "batch.row_id"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"err": spec})
    raw_spec = copy.deepcopy(trainer.config["metrics"]["custom"]["err"])
    raw_spec["inputs"]["row_id"] = malformed
    with pytest.raises(ValueError, match="malformed batch binding"):
        _run_eval(path, raw_spec, trainer.artifact_identity)


@pytest.mark.parametrize(
    "bad_field, match",
    [
        ("wrong_tensor_len", r"Evaluation batch field 'batch\.bad' tensor must have batch length 3"),
        ("scalar_tensor", r"Evaluation batch field 'batch\.bad' tensor must have batch length 3"),
        ("bare_str", r"Evaluation batch field 'batch\.bad' must be a batched .* got str"),
        ("wrong_list_len", r"Evaluation batch field 'batch\.bad' sequence must have batch length 3, got length 4"),
        ("empty_dict", r"Evaluation batch field 'batch\.bad' mapping must be non-empty"),
        ("bare_int", r"Evaluation batch field 'batch\.bad' must be a batched .* got int"),
    ],
)
def test_runtime_rejects_unaligned_or_non_batched_batch_fields(tmp_path, bad_field, match):
    spec = _base_snapshot_spec(
        {"generated": "evaluation.generated", "row_id": "batch.row_id", "prompt": "batch.prompt"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "bad_field": bad_field},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"err": spec})
    with pytest.raises(ValueError, match=match):
        _run_eval(path, trainer.config["metrics"]["custom"]["err"], trainer.artifact_identity)


def test_runtime_rejects_nonfinite_bound_batch_tensor_and_float_list(tmp_path):
    spec_nan_tensor = _base_snapshot_spec(
        {"generated": "evaluation.generated", "row_id": "batch.row_id", "prompt": "batch.prompt", "weight": "batch.weight"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "nan_weight": True},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    spec_nan_list = _base_snapshot_spec(
        {"generated": "evaluation.generated", "row_id": "batch.row_id", "prompt": "batch.prompt", "scores": "batch.scores"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "bad_field": "nan_float_list"},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"nan_t": spec_nan_tensor, "nan_l": spec_nan_list})
    with pytest.raises(ValueError, match="Evaluation generated/reference tensors must be finite and bounded"):
        _run_eval(path, trainer.config["metrics"]["custom"]["nan_t"], trainer.artifact_identity)
    with pytest.raises(ValueError, match="Evaluation generated/reference tensors must be finite and bounded"):
        _run_eval(path, trainer.config["metrics"]["custom"]["nan_l"], trainer.artifact_identity)


def test_runtime_enforces_metadata_byte_budget(tmp_path, monkeypatch):
    spec = _base_snapshot_spec(
        {"generated": "evaluation.generated", "row_id": "batch.row_id", "prompt": "batch.prompt"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "huge_prompt_bytes": 256},
        factory=f"{__name__}:NoRealFieldEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"mem": spec})
    monkeypatch.setattr("hypergan.metric_evaluation_worker.MAX_BATCH_METADATA_BYTES", 512)
    with pytest.raises(ValueError, match="Evaluation input batch exceeds metadata byte budget"):
        _run_eval(path, trainer.config["metrics"]["custom"]["mem"], trainer.artifact_identity)


# ---------------------------------------------------------------------------
# 4. Backwards Compatibility & End-to-End Subprocess Worker Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("real_mode", ["row_id", "row_id_float"])
def test_backwards_compatibility_with_real_mode_row_id(tmp_path, real_mode):
    spec = _base_snapshot_spec(
        {"generated": "evaluation.generated", "reference": "evaluation.reference"},
        data_factory=f"{__name__}:RichTypedBatchData",
        data_args={"count": 10, "real_mode": real_mode},
        factory=f"{__name__}:LegacyRowIdEvaluator",
    )
    trainer, path = _make_snapshot(tmp_path, {"legacy": spec})
    result = _run_eval(path, trainer.config["metrics"]["custom"]["legacy"], trainer.artifact_identity)
    assert result["value"] == 7.0
    assert result["protocol"]["inputs"] == {
        "generated": "evaluation.generated",
        "reference": "evaluation.reference",
    }


@pytest.mark.heavy
def test_end_to_end_model_file_train_and_worker_evaluate_with_batch_inputs(tmp_path):
    """Full TOML model -> train -> spawned worker evaluation with ``batch.*`` tensor & non-tensor fields."""
    model_toml = tmp_path / "model.toml"
    model_toml.write_text(
        f"""
format = "hypergan-model/1"
name = "test/eval-batch-inputs"

[data]
builtin = "gaussian_grid"
side = 3
noise = 0.01

[prior]
kind = "particles"
z_dim = 4
num_particles = 16

[networks.generator]
role = "generator"
source = "linear()"
input_shape = ["B", 4]
output_shape = ["B", 2]
inputs = {{ x = "latent" }}

[networks.critic]
role = "critic"
source = "linear()"
input_shape = ["B", 2]
output_shape = ["B", 1]
inputs = {{ x = "candidate" }}

[[losses]]
type = "adversarial"
critic = "critic"

[train]
steps = 1
batch_size = 4
seed = 42
device = "cpu"

[evaluations.typed_ref]
factory = "{__name__}:TypedFieldsEvaluator"
device = "cpu"
samples = 7
batch_size = 3
seed = 19
inputs = {{ generated = "generated", reference = "reference", row_id = "batch.row_id", weight = "batch.weight", prompt = "batch.prompt", episode_id = "batch.episode_id", records = "batch.records", meta_id = "batch.meta.id", meta_tag = "batch.meta.tag", meta_all = "batch.meta", pair0 = "batch.pair.0", named_ids = "batch.named_ref.ids", np_scores = "batch.np_scores" }}
[evaluations.typed_ref.data]
factory = "{__name__}:RichTypedBatchData"
args = {{ count = 10 }}

[evaluations.missing_key]
factory = "{__name__}:NoRealFieldEvaluator"
device = "cpu"
samples = 4
batch_size = 2
seed = 19
on_error = "disable"
inputs = {{ generated = "generated", row_id = "batch.no_such_key" }}
[evaluations.missing_key.data]
factory = "{__name__}:RichTypedBatchData"
args = {{ count = 10 }}
""",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    run = hg.train(model_toml, run_dir)
    assert run.status == "complete"

    receipt = hg.evaluate(run, "typed_ref", devices="cpu")
    assert receipt["status"] == "complete"
    assert receipt["result"]["values"]["row_id_sum"] == sum(range(7))
    assert receipt["result"]["values"]["prompt_matches"] == 7
    assert receipt["result"]["values"]["meta_id_offset"] == 7000
    assert receipt["result"]["protocol"]["inputs"]["prompt"] == "batch.prompt"
    assert receipt["result"]["protocol"]["inputs"]["meta_tag"] == "batch.meta.tag"

    failed_receipt = hg.evaluate(run, "missing_key", devices="cpu")
    assert failed_receipt["status"] == "failed"
    assert "no_such_key" in failed_receipt["result"]["error"]
    assert "available batch keys" in failed_receipt["result"]["error"]
