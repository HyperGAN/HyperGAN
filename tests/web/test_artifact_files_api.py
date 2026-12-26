import asyncio
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import pytest
from starlette.testclient import TestClient

from hypergan.event_views import Projector
from hypergan.metrics import digest
from hypergan.run_state import atomic_json
from hypergan.web_files import (
    DEFAULT_ARTIFACT_PREVIEW_BYTES,
    MAX_ARTIFACT_PREVIEW_BYTES,
    ArtifactForbiddenError,
    ArtifactPathError,
    list_artifact_files,
    validate_artifact_path,
)
from hypergan.web_server import RUN_ROUTES, create_app, openapi_schema
from hypergan.web_service import ObservationService
from hypergan.web_session import LocalSession


def _fixture_run(root: Path, *, run_id: str = "run-artifacts-1", slug: str | None = None) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    definition = {"kind": "scalar", "source": "g_loss", "label": "Generator loss"}
    definition["definition_hash"] = digest(definition)
    catalog = {"schema_version": 1, "metrics": {"loss/g_total": definition}}
    revision = digest(catalog)
    atomic_json(root / "metrics" / f"catalog-{revision}.json", catalog)
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": "a",
        "steps": 2,
        "status": "running",
        "metrics_catalog": revision,
    }
    if slug is not None:
        manifest["slug"] = slug
        manifest["name"] = slug
    atomic_json(root / "manifest.json", manifest)
    rows = [
        {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": "a",
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": 1,
            "step": 0,
            "event": "start",
            "catalog": revision,
            "parent_attempt_id": None,
            "restored_step": 0,
        },
        {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": "a",
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": 2,
            "step": 1,
            "event": "train",
            "catalog": revision,
            "metrics": {"loss/g_total": 1.0},
        },
    ]
    with (root / "events.jsonl").open("wb") as handle:
        for row in rows:
            handle.write(json.dumps(row).encode("utf-8") + b"\n")
    with Projector(root) as projector:
        projector.project(limit=1000)
    return manifest


def _make_client(root: Path, *, auth: str = "none"):
    session = LocalSession(8123, auth=auth)
    app = create_app(root, session, poll_seconds=0.01)
    return session, app


def test_list_empty_and_missing_artifacts_dir(tmp_path):
    _fixture_run(tmp_path)
    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        # No artifacts/ directory yet -> 200 with empty list
        resp = client.get("/api/v1/runs/run/artifacts/files")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "schema_version": 1,
            "run_id": "run-artifacts-1",
            "max_preview_bytes": DEFAULT_ARTIFACT_PREVIEW_BYTES,
            "truncated_list": False,
            "files": [],
        }

        # Empty artifacts/ directory -> still 200 with empty list
        (tmp_path / "artifacts").mkdir()
        resp2 = client.get("/api/runs/run/artifacts/files")
        assert resp2.status_code == 200
        assert resp2.json()["files"] == []


def test_list_nested_artifacts_sorted_and_metadata(tmp_path):
    # Multi-run workspace layout: runs/<slug>/artifacts/
    run_dir = tmp_path / "runs" / "cifar10-live"
    _fixture_run(run_dir, run_id="run-cifar-001", slug="cifar10-live")
    art = run_dir / "artifacts"
    (art / "eval" / "2026").mkdir(parents=True)

    (art / "best_scorecard_live.json").write_text('{"score": 0.91}\n', encoding="utf-8", newline="\n")
    (art / "best_rules_live.json").write_text('{"rules": [1, 2]}\n', encoding="utf-8", newline="\n")
    (art / "cross_verify_report.md").write_text("# Report\n\nAll good.\n", encoding="utf-8", newline="\n")
    (art / "eval" / "2026" / "SUMMARY.MD").write_text("## Nested\n", encoding="utf-8", newline="\n")
    (art / "eval" / "SCORES.JSON").write_text('{"ok": true}\n', encoding="utf-8", newline="\n")
    (art / "weights.pt").write_bytes(b"\x80\x02PTDATA")
    (art / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (art / "tokenizer.json").write_text('{"vocab_size": 100}\n', encoding="utf-8", newline="\n")
    (art / "metrics_key_summary.json").write_text('{"fid": 12.3}\n', encoding="utf-8", newline="\n")
    (art / "README").write_text("plain text without ext", encoding="utf-8", newline="\n")

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        for run_ref in ("cifar10-live", "run-cifar-001"):
            resp = client.get(f"/api/v1/runs/{run_ref}/artifacts/files")
            assert resp.status_code == 200
            data = resp.json()
            assert data["schema_version"] == 1
            assert data["run_id"] == "run-cifar-001"
            assert data["max_preview_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES
            assert data["truncated_list"] is False

            paths = [item["path"] for item in data["files"]]
            assert paths == sorted(paths)
            assert paths == [
                "README",
                "best_rules_live.json",
                "best_scorecard_live.json",
                "cross_verify_report.md",
                "eval/2026/SUMMARY.MD",
                "eval/SCORES.JSON",
                "metrics_key_summary.json",
                "plot.png",
                "tokenizer.json",
                "weights.pt",
            ]

            by_path = {item["path"]: item for item in data["files"]}
            rules = by_path["best_rules_live.json"]
            assert rules["name"] == "best_rules_live.json"
            assert rules["size_bytes"] == len('{"rules": [1, 2]}\n')
            assert isinstance(rules["mtime"], float)
            assert rules["mtime_iso"].endswith("+00:00")
            assert rules["extension"] == ".json"
            assert rules["kind"] == "json"
            assert rules["media_type"] == "application/json"
            assert rules["previewable"] is True
            assert rules["preview_url"] == f"/api/v1/runs/{run_ref}/artifacts/preview?path=best_rules_live.json"
            assert rules["download_url"] == f"/api/v1/runs/{run_ref}/artifacts/download?path=best_rules_live.json"

            nested_md = by_path["eval/2026/SUMMARY.MD"]
            assert nested_md["name"] == "SUMMARY.MD"
            assert nested_md["extension"] == ".md"
            assert nested_md["kind"] == "markdown"
            assert nested_md["media_type"] == "text/markdown"
            assert nested_md["previewable"] is True
            assert nested_md["preview_url"] == (
                f"/api/v1/runs/{run_ref}/artifacts/preview?path={quote('eval/2026/SUMMARY.MD', safe='')}"
            )

            nested_json = by_path["eval/SCORES.JSON"]
            assert nested_json["extension"] == ".json"
            assert nested_json["kind"] == "json"
            assert nested_json["previewable"] is True

            weights = by_path["weights.pt"]
            assert weights["extension"] == ".pt"
            assert weights["kind"] == "other"
            assert weights["media_type"] == "application/octet-stream"
            assert weights["previewable"] is False
            assert weights["preview_url"] is None
            assert weights["download_url"] == f"/api/v1/runs/{run_ref}/artifacts/download?path=weights.pt"

            readme = by_path["README"]
            assert readme["extension"] == ""
            assert readme["kind"] == "other"
            assert readme["previewable"] is False
            assert readme["preview_url"] is None

        # /api/runs prefix emits matching /api/runs URLs
        alias_resp = client.get("/api/runs/cifar10-live/artifacts/files")
        assert alias_resp.status_code == 200
        first = alias_resp.json()["files"][1]
        assert first["download_url"].startswith("/api/runs/cifar10-live/artifacts/download?path=")


def test_list_truncation_limit(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    art.mkdir()
    for i in range(5):
        (art / f"item_{i}.json").write_text("{}", encoding="utf-8", newline="\n")
    result = list_artifact_files(tmp_path, run_id="run", max_files=2)
    assert result["truncated_list"] is True
    assert [f["path"] for f in result["files"]] == ["item_0.json", "item_1.json"]


def test_existing_indexed_artifacts_routes_remain_intact(tmp_path):
    _fixture_run(tmp_path)
    data = b"bounded sample"
    (tmp_path / "sample.bin").write_bytes(data)
    atomic_json(
        tmp_path / "artifacts" / "index.json",
        {
            "schema_version": 1,
            "artifacts": {
                "sample": {
                    "path": "sample.bin",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            },
        },
    )
    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        idx = client.get("/api/v1/runs/run/artifacts")
        assert idx.status_code == 200
        assert "sample" in idx.json()["artifacts"]

        sample_resp = client.get("/api/v1/runs/run/artifacts/sample")
        assert sample_resp.status_code == 200
        assert sample_resp.content == data

        # Meanwhile /artifacts/files works independently
        files_resp = client.get("/api/v1/runs/run/artifacts/files")
        assert files_resp.status_code == 200
        assert any(item["path"] == "index.json" for item in files_resp.json()["files"])


def test_preview_json_markdown_and_edge_cases(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    (art / "nested").mkdir(parents=True)

    json_text = json.dumps({"best_fid": 4.2, "rules": ["a", "b"]}, indent=2)
    md_text = "# Cross Verify\n\n- Metric: **0.95**\n- Arrow: →\n"
    (art / "best_rules_live.json").write_text(json_text, encoding="utf-8", newline="\n")
    (art / "nested" / "cross_verify_report.MD").write_text(md_text, encoding="utf-8", newline="\n")
    (art / "empty.json").write_text("", encoding="utf-8", newline="\n")
    (art / "partial.json").write_text('{"incomplete": [1, 2', encoding="utf-8", newline="\n")
    (art / "bad_utf8.md").write_bytes(b"# Title\n\xff\xfevalid\n")
    (art / "weights.pt").write_bytes(b"\x00\x01\x02\x03")
    (art / "notes.txt").write_text("plain text", encoding="utf-8", newline="\n")
    (art / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (art / "page.html").write_text("<script>alert(1)</script>", encoding="utf-8", newline="\n")
    (art / "noext").write_text("hello", encoding="utf-8", newline="\n")

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        # JSON preview
        r_json = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "best_rules_live.json"})
        assert r_json.status_code == 200
        p = r_json.json()
        assert p["schema_version"] == 1
        assert p["run_id"] == "run-artifacts-1"
        assert p["path"] == "best_rules_live.json"
        assert p["name"] == "best_rules_live.json"
        assert p["extension"] == ".json"
        assert p["kind"] == "json"
        assert p["media_type"] == "application/json"
        assert p["content"] == json_text
        assert p["size_bytes"] == len(json_text.encode("utf-8"))
        assert p["preview_bytes"] == p["size_bytes"]
        assert p["max_preview_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES
        assert p["truncated"] is False
        assert p["mtime_iso"].endswith("+00:00")
        assert p["download_url"] == "/api/v1/runs/run/artifacts/download?path=best_rules_live.json"

        # Nested uppercase .MD preview (both encoded and unencoded slash)
        for query in ("nested%2Fcross_verify_report.MD", "nested/cross_verify_report.MD"):
            r_md = client.get(f"/api/v1/runs/run/artifacts/preview?path={query}")
            assert r_md.status_code == 200
            md_p = r_md.json()
            assert md_p["path"] == "nested/cross_verify_report.MD"
            assert md_p["extension"] == ".md"
            assert md_p["kind"] == "markdown"
            assert md_p["media_type"] == "text/markdown"
            assert md_p["content"] == md_text
            assert md_p["truncated"] is False

        # Empty file
        r_empty = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "empty.json"})
        assert r_empty.status_code == 200
        assert r_empty.json()["content"] == ""
        assert r_empty.json()["size_bytes"] == 0
        assert r_empty.json()["preview_bytes"] == 0
        assert r_empty.json()["truncated"] is False

        # Partial/invalid JSON returns raw text cleanly (frontend handles fallback)
        r_partial = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "partial.json"})
        assert r_partial.status_code == 200
        assert r_partial.json()["content"] == '{"incomplete": [1, 2'

        # Invalid UTF-8 bytes decode safely with replacement characters (never 500)
        r_bad_utf8 = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "bad_utf8.md"})
        assert r_bad_utf8.status_code == 200
        assert "\ufffd" in r_bad_utf8.json()["content"]
        assert "valid" in r_bad_utf8.json()["content"]

        # Non-.json/.md extensions are strictly refused with 415
        for unsupported in ("weights.pt", "notes.txt", "image.png", "page.html", "noext", "missing.bin"):
            r_unsup = client.get("/api/v1/runs/run/artifacts/preview", params={"path": unsupported})
            assert r_unsup.status_code == 415, unsupported
            assert "error" in r_unsup.json()


def test_preview_truncation_default_cap_and_utf8_boundaries(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    art.mkdir()

    # Exact default cap: not truncated
    exact_bytes = b"a" * DEFAULT_ARTIFACT_PREVIEW_BYTES
    (art / "exact.md").write_bytes(exact_bytes)
    # Default cap + 1: truncated
    over_bytes = b"b" * (DEFAULT_ARTIFACT_PREVIEW_BYTES + 1)
    (art / "over.md").write_bytes(over_bytes)
    # Oversized JSON (~400 KiB)
    big_json = ('{"data": "' + ("x" * (400 * 1024)) + '"}').encode("utf-8")
    (art / "large.json").write_bytes(big_json)
    # Multibyte UTF-8 right across truncation boundary:
    # 2-byte 'é' (\xc3\xa9), 3-byte '—' (\xe2\x80\x94), 4-byte '🎉' (\xf0\x9f\x8e\x89)
    (art / "utf8_2b.md").write_bytes(b"aaa" + "é".encode("utf-8") + b"zzz")  # 3 + 2 + 3 = 8
    (art / "utf8_3b.md").write_bytes(b"aaa" + "—".encode("utf-8") + b"zzz")  # 3 + 3 + 3 = 9
    (art / "utf8_4b.md").write_bytes(b"aaa" + "🎉".encode("utf-8") + b"zzz")  # 3 + 4 + 3 = 10

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        r_exact = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "exact.md"}).json()
        assert r_exact["truncated"] is False
        assert r_exact["size_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES
        assert r_exact["preview_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES

        r_over = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "over.md"}).json()
        assert r_over["truncated"] is True
        assert r_over["size_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES + 1
        assert r_over["preview_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES
        assert len(r_over["content"]) == DEFAULT_ARTIFACT_PREVIEW_BYTES

        r_big = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "large.json"}).json()
        assert r_big["truncated"] is True
        assert r_big["size_bytes"] == len(big_json)
        assert r_big["preview_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES
        assert r_big["max_preview_bytes"] == DEFAULT_ARTIFACT_PREVIEW_BYTES

        # Cut right in the middle of 2-byte, 3-byte, and 4-byte UTF-8 chars -> zero trailing U+FFFD!
        for fname, cut in (("utf8_2b.md", 4), ("utf8_3b.md", 4), ("utf8_3b.md", 5), ("utf8_4b.md", 4), ("utf8_4b.md", 6)):
            r_cut = client.get("/api/v1/runs/run/artifacts/preview", params={"path": fname, "max_bytes": cut})
            assert r_cut.status_code == 200
            body = r_cut.json()
            assert body["truncated"] is True
            assert body["content"] == "aaa"
            assert "\ufffd" not in body["content"]
            assert body["preview_bytes"] == 3
            assert body["max_preview_bytes"] == cut

        # Complete multibyte char right at boundary is preserved intact
        r_full4 = client.get("/api/v1/runs/run/artifacts/preview", params={"path": "utf8_4b.md", "max_bytes": 7}).json()
        assert r_full4["truncated"] is True
        assert r_full4["content"] == "aaa🎉"
        assert r_full4["preview_bytes"] == 7

        # Invalid max_bytes values rejected cleanly with 400
        for bad_max in ("0", "-5", str(MAX_ARTIFACT_PREVIEW_BYTES + 1), "abc"):
            assert client.get(
                "/api/v1/runs/run/artifacts/preview",
                params={"path": "exact.md", "max_bytes": bad_max},
            ).status_code == 400
        assert client.get("/api/v1/runs/run/artifacts/preview?path=exact.md&max_bytes=10&max_bytes=20").status_code == 400


def test_download_headers_content_types_and_large_streaming(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    (art / "sub").mkdir(parents=True)

    json_payload = b'{"ok": true}\n'
    md_payload = b"# Hello\n"
    png_payload = b"\x89PNG\r\n\x1a\nFAKEPNG"
    pt_payload = b"\x80\x02TENSOR"
    html_payload = b"<html><script>alert(1)</script></html>"
    svg_payload = b"<svg onload=alert(1)></svg>"
    unicode_payload = b'{"cafe": 1}'

    (art / "best_rules_live.json").write_bytes(json_payload)
    (art / "sub" / "cross_verify_report.md").write_bytes(md_payload)
    (art / "grid.png").write_bytes(png_payload)
    (art / "model.pt").write_bytes(pt_payload)
    (art / "untrusted.html").write_bytes(html_payload)
    (art / "untrusted.svg").write_bytes(svg_payload)
    (art / "café.json").write_bytes(unicode_payload)
    (art / "empty.txt").write_bytes(b"")

    # Large file above 4 MiB streaming threshold
    large_payload = os.urandom(1024) * (4 * 1024 + 128)  # 4.125 MiB
    (art / "large_ckpt.pt").write_bytes(large_payload)

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        cases = [
            ("best_rules_live.json", json_payload, "application/json", 'attachment; filename="best_rules_live.json"'),
            ("sub/cross_verify_report.md", md_payload, "text/markdown", 'attachment; filename="cross_verify_report.md"'),
            ("grid.png", png_payload, "image/png", 'attachment; filename="grid.png"'),
            ("model.pt", pt_payload, "application/octet-stream", 'attachment; filename="model.pt"'),
            # Active web types MUST be forced to application/octet-stream
            ("untrusted.html", html_payload, "application/octet-stream", 'attachment; filename="untrusted.html"'),
            ("untrusted.svg", svg_payload, "application/octet-stream", 'attachment; filename="untrusted.svg"'),
            ("empty.txt", b"", "text/plain", 'attachment; filename="empty.txt"'),
            ("large_ckpt.pt", large_payload, "application/octet-stream", 'attachment; filename="large_ckpt.pt"'),
        ]
        for relpath, expected_bytes, expected_ct_prefix, expected_cd in cases:
            resp = client.get("/api/v1/runs/run/artifacts/download", params={"path": relpath})
            assert resp.status_code == 200, relpath
            assert resp.content == expected_bytes
            assert resp.headers["content-type"].startswith(expected_ct_prefix), (relpath, resp.headers["content-type"])
            assert resp.headers["content-disposition"] == expected_cd
            assert resp.headers["x-content-type-options"] == "nosniff"
            assert resp.headers.get_list("x-content-type-options") == ["nosniff"]
            assert resp.headers["cache-control"] == "no-store"

        # Non-ASCII filename carries RFC 5987 filename*
        r_uni = client.get("/api/v1/runs/run/artifacts/download", params={"path": "café.json"})
        assert r_uni.status_code == 200
        assert r_uni.content == unicode_payload
        assert r_uni.headers["content-disposition"].startswith('attachment; filename="caf.json"; filename*=UTF-8\'\'')


def test_path_traversal_and_malformed_paths_rejected(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    (art / "sub").mkdir(parents=True)
    (art / "ok.json").write_text("{}", encoding="utf-8", newline="\n")

    traversal_payloads = [
        "",
        "   ",
        ".",
        "..",
        "../manifest.json",
        "../../etc/passwd",
        "sub/../../manifest.json",
        "./ok.json",
        "sub/./ok.json",
        "sub//ok.json",
        "ok.json/",
        "/etc/passwd",
        "/ok.json",
        "..\\manifest.json",
        "sub\\..\\manifest.json",
        "sub\\ok.json",
        "C:ok.json",
        "C:\\ok.json",
        "ok.json\x00.md",
        "ok\n.json",
        "ok\r.json",
        "%2e%2e%2fmanifest.json",
        "..%2fmanifest.json",
        "..%5cmanifest.json",
        "%2fetc%2fpasswd",
        "%252e%252e%252fmanifest.json",
        "%25252e%25252e%25252fmanifest.json",
        "ok.json%00.md",
        "a/b/c/d/e/f/g/h/i/j/too_deep.json",
        "a" * 600 + ".json",
    ]

    # Direct unit test of validate_artifact_path
    for payload in traversal_payloads:
        with pytest.raises(ArtifactPathError):
            validate_artifact_path(payload)

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        for endpoint in ("preview", "download"):
            # Missing path param
            assert client.get(f"/api/v1/runs/run/artifacts/{endpoint}").status_code == 400
            # Duplicate path param (HTTP parameter pollution)
            assert client.get(
                f"/api/v1/runs/run/artifacts/{endpoint}?path=ok.json&path=../manifest.json"
            ).status_code == 400
            for raw_query in (
                "",
                "%20",
                "..",
                "../manifest.json",
                "sub/../../manifest.json",
                "%2e%2e%2fmanifest.json",
                "%252e%252e%252fmanifest.json",
                "%25252e%25252e%25252fmanifest.json",
                "..%5cmanifest.json",
                "sub%5cok.json",
                "%2fetc%2fpasswd",
                "C%3Aok.json",
                "ok.json%00.md",
                "./ok.json",
                "sub//ok.json",
            ):
                resp = client.get(f"/api/v1/runs/run/artifacts/{endpoint}?path={raw_query}")
                assert resp.status_code == 400, (endpoint, raw_query, resp.status_code, resp.text)


def test_dotfiles_and_secrets_hidden_and_forbidden(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    (art / ".git").mkdir(parents=True)
    (art / ".hidden").mkdir(parents=True)
    (art / "sub").mkdir(parents=True)
    (art / "secrets").mkdir(parents=True)

    # Visible legitimate files
    (art / "best_rules_live.json").write_text('{"ok": 1}', encoding="utf-8", newline="\n")
    (art / "sub" / "report.md").write_text("# OK\n", encoding="utf-8", newline="\n")

    # Dotfiles & secret files that MUST NEVER be listed or served
    secret_files = [
        ".mirror_token",
        ".env",
        ".env.local",
        ".git/config",
        ".git/HEAD",
        ".hidden/report.md",
        ".hidden/data.json",
        "sub/.hidden.json",
        "sub/.env",
        "mirror_token",
        "mirror_token.txt",
        "mirror_token.json",
        "api_key.json",
        "my-api-key.md",
        "private.key",
        "cert.pem",
        "server.key.bak",
        "prod.env",
        "credentials.json",
        "gcp_credentials.json",
        "secrets.json",
        "my_secret.md",
        "db_password.txt",
        "session.json",
        "service_account.json",
        "id_rsa",
        "id_ed25519",
        "secrets/report.md",
    ]
    for rel in secret_files:
        p = art / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("TOP_SECRET_VALUE", encoding="utf-8", newline="\n")

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        listing = client.get("/api/v1/runs/run/artifacts/files")
        assert listing.status_code == 200
        listed_paths = [item["path"] for item in listing.json()["files"]]
        assert listed_paths == ["best_rules_live.json", "sub/report.md"]

        # Direct preview & download MUST return 403 for every secret (both existing and nonexistent)
        extra_nonexistent_secrets = [
            ".nonexistent_dotfile.json",
            "nonexistent_api_token.json",
            "sub/.does_not_exist",
        ]
        for rel in secret_files + extra_nonexistent_secrets:
            with pytest.raises(ArtifactForbiddenError):
                validate_artifact_path(rel)
            for endpoint in ("preview", "download"):
                resp = client.get(f"/api/v1/runs/run/artifacts/{endpoint}", params={"path": rel})
                assert resp.status_code == 403, (endpoint, rel, resp.status_code, resp.text)
                assert "TOP_SECRET_VALUE" not in resp.text

        # Encoded and double-encoded dotfiles also return 403
        for encoded in ("%2emirror_token", "%252emirror_token", "sub/%2eenv"):
            for endpoint in ("preview", "download"):
                resp = client.get(f"/api/v1/runs/run/artifacts/{endpoint}?path={encoded}")
                assert resp.status_code == 403, (endpoint, encoded, resp.status_code)


def test_symlink_escape_and_symlink_dir_protection(tmp_path):
    run_dir = tmp_path / "run_root"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "outside_data.json"
    outside_file.write_text('{"leaked": true}', encoding="utf-8", newline="\n")

    _fixture_run(run_dir)
    art = run_dir / "artifacts"
    art.mkdir()
    real_ok = art / "real.json"
    real_ok.write_text('{"safe": true}', encoding="utf-8", newline="\n")

    # 1. File symlink escaping outside artifacts/
    (art / "escape_outside.json").symlink_to(outside_file)
    (art / "escape_manifest.json").symlink_to(run_dir / "manifest.json")
    # 2. Internal symlink inside artifacts/ (still refused)
    (art / "internal_alias.json").symlink_to(real_ok)
    # 3. Dangling symlink
    (art / "dangling.json").symlink_to(outside_dir / "missing.json")
    # 4. Symlinked subdirectory pointing outside artifacts/
    (art / "linked_dir").symlink_to(outside_dir, target_is_directory=True)
    # 5. Symlink to a regular file used as parent directory component
    (art / "file_link").symlink_to(real_ok)

    session, app = _make_client(run_dir)
    with TestClient(app, base_url=session.origin) as client:
        # Listing MUST only include real.json
        listed = [f["path"] for f in client.get("/api/v1/runs/run/artifacts/files").json()["files"]]
        assert listed == ["real.json"]

        # Direct preview & download MUST return 403 for every symlink target
        symlink_paths = [
            "escape_outside.json",
            "escape_manifest.json",
            "internal_alias.json",
            "dangling.json",
            "linked_dir/outside_data.json",
            "file_link/child.json",
        ]
        for rel in symlink_paths:
            for endpoint in ("preview", "download"):
                resp = client.get(f"/api/v1/runs/run/artifacts/{endpoint}", params={"path": rel})
                assert resp.status_code == 403, (endpoint, rel, resp.status_code, resp.text)
                assert "leaked" not in resp.text

    # 6. Symlinked artifacts/ root directory itself
    run_dir2 = tmp_path / "run_symlink_art"
    _fixture_run(run_dir2, run_id="run-symlink-art")
    (run_dir2 / "artifacts").symlink_to(outside_dir, target_is_directory=True)
    session2, app2 = _make_client(run_dir2)
    with TestClient(app2, base_url=session2.origin) as client2:
        assert client2.get("/api/v1/runs/run/artifacts/files").json()["files"] == []
        assert client2.get("/api/v1/runs/run/artifacts/preview", params={"path": "outside_data.json"}).status_code == 403
        assert client2.get("/api/v1/runs/run/artifacts/download", params={"path": "outside_data.json"}).status_code == 403


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO not supported on this platform")
def test_non_regular_fifo_rejected(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    art.mkdir()
    os.mkfifo(art / "pipe.json")

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        assert client.get("/api/v1/runs/run/artifacts/files").json()["files"] == []
        assert client.get("/api/v1/runs/run/artifacts/preview", params={"path": "pipe.json"}).status_code == 400
        assert client.get("/api/v1/runs/run/artifacts/download", params={"path": "pipe.json"}).status_code == 400


def test_missing_runs_missing_files_and_directory_paths(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    (art / "folder").mkdir(parents=True)
    (art / "folder.json").mkdir(parents=True)

    session, app = _make_client(tmp_path)
    with TestClient(app, base_url=session.origin) as client:
        # Missing run -> 404
        assert client.get("/api/v1/runs/no-such-run/artifacts/files").status_code == 404
        assert client.get("/api/v1/runs/no-such-run/artifacts/preview", params={"path": "a.json"}).status_code == 404
        assert client.get("/api/v1/runs/no-such-run/artifacts/download", params={"path": "a.json"}).status_code == 404

        # Missing file -> 404
        assert client.get("/api/v1/runs/run/artifacts/preview", params={"path": "missing.json"}).status_code == 404
        assert client.get("/api/v1/runs/run/artifacts/download", params={"path": "missing.json"}).status_code == 404
        assert client.get("/api/v1/runs/run/artifacts/download", params={"path": "missing/file.pt"}).status_code == 404

        # Directory path -> 404 (not served as file)
        assert client.get("/api/v1/runs/run/artifacts/download", params={"path": "folder"}).status_code == 404
        assert client.get("/api/v1/runs/run/artifacts/preview", params={"path": "folder.json"}).status_code == 404
        assert client.get("/api/v1/runs/run/artifacts/download", params={"path": "folder.json"}).status_code == 404


def test_token_auth_and_openapi_contract(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "best_rules_live.json").write_text('{"a": 1}', encoding="utf-8", newline="\n")

    session, app = _make_client(tmp_path, auth="token")
    session.write_credentials(tmp_path / "session.json")
    token = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))["token"]

    with TestClient(app, base_url=session.origin) as client:
        # Unauthenticated -> 401 across both /api/v1/runs and /api/runs
        for prefix in ("/api/v1/runs/run", "/api/runs/run"):
            assert client.get(f"{prefix}/artifacts/files").status_code == 401
            assert client.get(f"{prefix}/artifacts/preview", params={"path": "best_rules_live.json"}).status_code == 401
            assert client.get(f"{prefix}/artifacts/download", params={"path": "best_rules_live.json"}).status_code == 401

        assert client.post("/api/v1/session", json={"token": token}).status_code == 200
        assert client.get("/api/v1/runs/run/artifacts/files").status_code == 200
        assert client.get("/api/v1/runs/run/artifacts/preview", params={"path": "best_rules_live.json"}).status_code == 200
        assert client.get("/api/v1/runs/run/artifacts/download", params={"path": "best_rules_live.json"}).status_code == 200

        schema = client.get("/api/v1/openapi.json").json()
        assert {"ArtifactFile", "ArtifactFiles", "ArtifactPreview"} <= set(schema["components"]["schemas"])
        for suffix in ("/artifacts/files", "/artifacts/preview", "/artifacts/download"):
            full_path = f"/api/v1/runs/{{run_id}}{suffix}"
            assert full_path in schema["paths"]
            assert schema["paths"][full_path]["get"].get("security")

    assert ("/artifacts/files", "artifact_files", None) in RUN_ROUTES
    assert ("/artifacts/preview", "artifact_preview", None) in RUN_ROUTES
    assert ("/artifacts/download", "artifact_download", None) in RUN_ROUTES
    unauth_schema = openapi_schema(auth_mode="none")
    assert not unauth_schema["paths"]["/api/v1/runs/{run_id}/artifacts/files"]["get"].get("security")


def test_sse_artifacts_event_fires_on_visible_artifact_changes_only(tmp_path):
    _fixture_run(tmp_path)
    art = tmp_path / "artifacts"
    art.mkdir()

    async def scenario():
        service = await ObservationService(tmp_path, poll_seconds=0.05).start()
        queue: asyncio.Queue[bytes] = asyncio.Queue()
        stream = service.events("*", None, frames=False)

        async def pump():
            try:
                async for chunk in stream:
                    await queue.put(chunk)
            except asyncio.CancelledError:
                raise

        pump_task = asyncio.create_task(pump())
        try:
            ready = await asyncio.wait_for(queue.get(), 3.0)
            assert ready.startswith(b"event: ready")

            async def next_artifacts_event(*, timeout: float):
                deadline = asyncio.get_running_loop().time() + timeout
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    chunk = await asyncio.wait_for(queue.get(), remaining)
                    if chunk.startswith(b"event: artifacts"):
                        return json.loads(chunk.split(b"data: ", 1)[1])

            # Adding a dotfile secret MUST NOT emit an artifacts SSE event
            (art / ".mirror_token").write_text("secret-token", encoding="utf-8", newline="\n")
            await service.refresh_artifacts()
            with pytest.raises(asyncio.TimeoutError):
                await next_artifacts_event(timeout=0.15)

            # Adding a visible JSON artifact MUST emit an artifacts SSE event with files_revision
            (art / "best_rules_live.json").write_text('{"v": 1}\n', encoding="utf-8", newline="\n")
            await service.refresh_artifacts()
            payload1 = await next_artifacts_event(timeout=3.0)
            assert "files_revision" in payload1

            # Updating the visible artifact emits a new artifacts event with updated files_revision
            (art / "best_rules_live.json").write_text('{"v": 2, "extra": true}\n', encoding="utf-8", newline="\n")
            await service.refresh_artifacts()
            payload2 = await next_artifacts_event(timeout=3.0)
            assert payload2["files_revision"] != payload1["files_revision"]
        finally:
            pump_task.cancel()
            await asyncio.gather(pump_task, return_exceptions=True)
            await stream.aclose()
            await service.close()

    asyncio.run(scenario())
