"""The export, resume and inference interfaces must agree on artifact identity."""
import json
import subprocess
import sys

import pytest

import hypergan as hg
from hypergan.checkpoints import file_sha256, read_checkpoint


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    hg.train(hg.packaged("gaussian-grid"), root, steps=2, devices="cpu", checkpoint_every=1, previews=0)
    return root


def test_select_state_path_without_overwriting_either_checkpoint(run, tmp_path):
    states = [hg.resolve_checkpoint(run, step) / "state.pt" for step in (1, 2)]
    original = [file_sha256(path) for path in states]
    built = hg.build(run, targets=("pt",), checkpoint=states[0])
    assert built.primary_artifact == run / "model.pt"
    assert hg.load_bundle(built)["step"] == 1
    assert hg.load_bundle(hg.build(run, targets=("pt",), output=tmp_path / "latest.pt"))["step"] == 2
    for target in ("pt", "safetensors", "pt2", "onnx", "bundle"):
        with pytest.raises(ValueError, match="training checkpoint"):
            hg.build(run, checkpoint=2, output=states[0], targets=(target,))
    with pytest.raises(ValueError, match="training checkpoint"):
        hg.build(run, output=states[1], targets=("pt",))
    assert [file_sha256(path) for path in states] == original
    for step, path in enumerate(states, 1):
        assert read_checkpoint(run, path.parent)[2]["step"] == step


def test_no_inference_fallback_for_damaged_latest_checkpoint(run, tmp_path):
    hg.build(run, targets=("pt",), checkpoint=1)
    manifest = run / "manifest.json"
    metadata = json.loads(manifest.read_text())
    metadata.pop("bundle_path", None)
    manifest.write_text(json.dumps(metadata))
    assert hg.load_bundle(run)["step"] == 2
    latest = hg.resolve_checkpoint(run, 2)
    manifest = latest / "manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), state_sha256="0" * 64)))
    with pytest.raises(ValueError, match="digest mismatch.*step-00000002"):
        hg.load_bundle(run)
    (latest / "state.pt").unlink()
    with pytest.raises(ValueError, match="state file missing"):
        hg.load_bundle(run)
    (run / "model.sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="Inference artifact hash mismatch"):
        hg.extract_ema_bundle(run / "model.pt")
    standalone = tmp_path / "inference"
    hg.build(run, targets=("pt",), checkpoint=1, output=standalone)
    assert hg.load_bundle(standalone)["step"] == 1
    with pytest.raises(ValueError, match="No checkpoints"):
        hg.load_bundle(standalone, checkpoint=2)


def test_same_stem_exports_and_cli_and_python_verify_sidecars(run, tmp_path):
    pytest.importorskip("safetensors")
    bundle = tmp_path / "gen.pt"
    weights = tmp_path / "gen.safetensors"
    for order in [(bundle, weights), (weights, bundle)]:
        for path in order:
            hg.build(run, output=path, targets=("pt",) if path == bundle else ("safetensors",))
        assert (tmp_path / "gen.sha256").read_text().strip() == file_sha256(bundle)
        assert (tmp_path / "gen.safetensors.sha256").read_text().strip() == file_sha256(weights)
        assert hg.load_bundle(bundle)["step"] == 2
    (tmp_path / "gen.sha256").write_text("0" * 64)
    for load in (hg.load_bundle, hg.load_inference):
        with pytest.raises(ValueError, match="Inference artifact hash mismatch"):
            load(bundle)
    cli = subprocess.run([sys.executable, "-m", "hypergan", "sample", str(bundle)],
                         cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert cli.returncode != 0
    assert "Inference artifact hash mismatch" in cli.stderr + cli.stdout
