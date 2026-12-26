"""Bounded local viewer file access and strict read-only run artifacts access."""

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from urllib.parse import quote, unquote


ARTIFACTS_DIR_NAME = "artifacts"
DEFAULT_ARTIFACT_PREVIEW_BYTES = 256 * 1024  # 256 KiB
MAX_ARTIFACT_PREVIEW_BYTES = 512 * 1024      # 512 KiB
MAX_ARTIFACT_LIST_FILES = 1000
MAX_ARTIFACT_LIST_DEPTH = 8
MAX_ARTIFACT_RELPATH_LEN = 512
ARTIFACT_DOWNLOAD_STREAM_THRESHOLD = 4 * 1024 * 1024  # 4 MiB
ARTIFACT_DOWNLOAD_CHUNK_SIZE = 64 * 1024              # 64 KiB

PREVIEWABLE_ARTIFACT_EXTENSIONS = frozenset({".json", ".md"})

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_WORD_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_SECRET_EXTENSIONS = frozenset({
    ".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx",
    ".env", ".netrc", ".htpasswd", ".pgpass", ".npmrc", ".pypirc",
    ".secret", ".secrets", ".token", ".tokens", ".cred", ".creds", ".credentials",
})

_SECRET_EXACT_NAMES = frozenset({
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "authorized_keys", "known_hosts",
    "passwd", "shadow", "htpasswd", "netrc", "pgpass", "npmrc", "pypirc",
    "session.json", "auth.json", "cookies.json", "cookies.txt",
    "key.json", "keys.json", "private.json", "bearer.txt", "jwt.txt",
    "credentials.json", "client_secrets.json",
    "service_account.json", "service-account.json",
    "secrets.json", "secrets.yaml", "secrets.yml", "secrets.toml",
    "vault.json", "dotenv",
})

_SECRET_WORDS = frozenset({
    "secret", "secrets",
    "password", "passwords", "passwd",
    "credential", "credentials", "creds",
    "token", "tokens",
    "apikey", "apikeys",
    "privatekey", "secretkey", "accesskey",
    "dotenv", "htpasswd", "kubeconfig",
})

_SECRET_WORD_PAIRS = frozenset({
    ("api", "key"), ("api", "keys"),
    ("private", "key"), ("private", "keys"),
    ("secret", "key"), ("secret", "keys"),
    ("access", "key"), ("access", "keys"),
    ("signing", "key"), ("ssh", "key"),
    ("auth", "key"), ("master", "key"), ("encryption", "key"),
    ("service", "account"),
    ("id", "rsa"), ("id", "dsa"), ("id", "ecdsa"), ("id", "ed25519"),
})

# Safe non-executable media types for artifact metadata and downloads.
# Active web types (.html, .svg, .js, etc.) deliberately fall back to
# application/octet-stream.
_ARTIFACT_MEDIA_TYPES = {
    ".json": ("application/json", "application/json; charset=utf-8"),
    ".jsonl": ("application/x-ndjson", "application/x-ndjson; charset=utf-8"),
    ".md": ("text/markdown", "text/markdown; charset=utf-8"),
    ".markdown": ("text/markdown", "text/markdown; charset=utf-8"),
    ".txt": ("text/plain", "text/plain; charset=utf-8"),
    ".log": ("text/plain", "text/plain; charset=utf-8"),
    ".sha256": ("text/plain", "text/plain; charset=utf-8"),
    ".csv": ("text/csv", "text/csv; charset=utf-8"),
    ".tsv": ("text/tab-separated-values", "text/tab-separated-values; charset=utf-8"),
    ".yaml": ("application/yaml", "application/yaml; charset=utf-8"),
    ".yml": ("application/yaml", "application/yaml; charset=utf-8"),
    ".toml": ("application/toml", "application/toml; charset=utf-8"),
    ".png": ("image/png", "image/png"),
    ".jpg": ("image/jpeg", "image/jpeg"),
    ".jpeg": ("image/jpeg", "image/jpeg"),
    ".webp": ("image/webp", "image/webp"),
    ".gif": ("image/gif", "image/gif"),
    ".pdf": ("application/pdf", "application/pdf"),
    ".zip": ("application/zip", "application/zip"),
    ".gz": ("application/gzip", "application/gzip"),
    ".tgz": ("application/gzip", "application/gzip"),
}


class ArtifactPathError(ValueError):
    """Malformed path, path traversal, invalid query parameter, or non-regular file (HTTP 400)."""


class ArtifactForbiddenError(PermissionError):
    """Dotfile, hidden directory, secret filename/extension, or symlink escape (HTTP 403)."""


class ArtifactUnsupportedMediaError(ValueError):
    """Artifact extension does not support text preview (HTTP 415)."""


def _is_reparse_point(info) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & 0x400)


def is_secret_artifact_segment(segment: str) -> bool:
    """Return True if a path segment is hidden (dot-prefixed) or matches secret patterns."""
    if not segment or segment.startswith("."):
        return True
    lower = segment.lower()
    if lower in _SECRET_EXACT_NAMES:
        return True
    suffixes = PurePosixPath(lower).suffixes
    if any(suf in _SECRET_EXTENSIONS for suf in suffixes):
        return True
    stem = PurePosixPath(lower).stem if suffixes else lower
    words = [word for word in _WORD_SPLIT_RE.split(stem) if word]
    if any(word in _SECRET_WORDS for word in words):
        return True
    for idx in range(len(words) - 1):
        if (words[idx], words[idx + 1]) in _SECRET_WORD_PAIRS:
            return True
    return False


def artifact_kind(extension: str) -> str:
    ext = extension.lower()
    if ext == ".json":
        return "json"
    if ext == ".md":
        return "markdown"
    return "other"


def artifact_media_type(extension: str) -> str:
    return _ARTIFACT_MEDIA_TYPES.get(extension.lower(), ("application/octet-stream", "application/octet-stream"))[0]


def artifact_download_content_type(extension: str) -> str:
    return _ARTIFACT_MEDIA_TYPES.get(extension.lower(), ("application/octet-stream", "application/octet-stream"))[1]


def content_disposition_attachment(filename: str) -> str:
    """Build a header-injection-safe Content-Disposition attachment header."""
    clean = re.sub(r'[\x00-\x1f\x7f"\\/;]', "_", filename).strip() or "artifact"
    ascii_fallback = clean.encode("ascii", "ignore").decode("ascii").strip() or "artifact"
    if ascii_fallback == filename:
        return f'attachment; filename="{ascii_fallback}"'
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{quote(clean, safe="")}'


def validate_artifact_path(raw_path: str) -> tuple[str, tuple[str, ...]]:
    """Validate a relative path strictly inside runs/<slug>/artifacts/.

    Raises:
        ArtifactPathError (400): empty, malformed, control/NUL bytes, backslashes,
            absolute paths, colons, path traversal, or encoded traversal.
        ArtifactForbiddenError (403): dot-prefixed segments or secret filenames.
    """
    if not isinstance(raw_path, str) or not raw_path or not raw_path.strip():
        raise ArtifactPathError("Artifact path is required")
    if len(raw_path) > MAX_ARTIFACT_RELPATH_LEN:
        raise ArtifactPathError(f"Artifact path exceeds {MAX_ARTIFACT_RELPATH_LEN} characters")
    if (
        "\x00" in raw_path
        or _CONTROL_CHARS_RE.search(raw_path)
        or "\\" in raw_path
        or ":" in raw_path
        or raw_path.startswith("/")
        or raw_path.endswith("/")
        or "//" in raw_path
    ):
        raise ArtifactPathError("Invalid artifact path")

    # Defense-in-depth against multi-encoded traversal or encoded secrets/nulls.
    decoded = raw_path
    for _ in range(3):
        if "%" not in decoded:
            break
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
        if (
            "\x00" in decoded
            or _CONTROL_CHARS_RE.search(decoded)
            or "\\" in decoded
            or ":" in decoded
            or decoded.startswith("/")
            or decoded.endswith("/")
            or "//" in decoded
        ):
            raise ArtifactPathError("Invalid encoded artifact path")
        decoded_parts = decoded.split("/")
        if any(seg in ("", ".", "..") for seg in decoded_parts):
            raise ArtifactPathError("Path traversal is not allowed")
        if any(is_secret_artifact_segment(seg) for seg in decoded_parts):
            raise ArtifactForbiddenError("Access to hidden or secret artifacts is forbidden")

    parts = PurePosixPath(raw_path).parts
    if not parts or raw_path != "/".join(parts):
        raise ArtifactPathError("Artifact path must be a canonical relative POSIX path")
    if len(parts) > MAX_ARTIFACT_LIST_DEPTH + 1:
        raise ArtifactPathError("Artifact path exceeds maximum directory depth")
    if any(part in ("", ".", "..") for part in parts):
        raise ArtifactPathError("Path traversal is not allowed")
    if any(is_secret_artifact_segment(part) for part in parts):
        raise ArtifactForbiddenError("Access to hidden or secret artifacts is forbidden")
    return raw_path, parts


def _scan_artifact_files(
    run_dir: Path | str,
    *,
    max_files: int = MAX_ARTIFACT_LIST_FILES,
    max_depth: int = MAX_ARTIFACT_LIST_DEPTH,
) -> tuple[list[tuple[str, str, int, float, int, int]], bool] | None:
    """Safely walk runs/<slug>/artifacts/ without following symlinks or exposing secrets.

    Returns ``None`` if ``artifacts/`` does not exist or is not a real directory.
    Otherwise returns ``(entries, truncated_list)`` where each entry is
    ``(relpath, name, size_bytes, mtime, ino, mtime_ns)`` sorted by ``relpath``.
    """
    run_root = Path(run_dir).resolve(strict=True)
    artifacts_dir = run_root / ARTIFACTS_DIR_NAME
    try:
        root_stat = artifacts_dir.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(root_stat.st_mode) or _is_reparse_point(root_stat) or not stat.S_ISDIR(root_stat.st_mode):
        return None
    try:
        artifacts_resolved = artifacts_dir.resolve(strict=True)
    except OSError:
        return None
    if not artifacts_resolved.is_relative_to(run_root):
        return None

    collected: list[tuple[str, str, int, float, int, int]] = []
    scan_limit = max(max_files * 8, max_files + 1)
    hit_scan_limit = False
    stack: list[tuple[Path, tuple[str, ...], int]] = [(artifacts_dir, (), 0)]

    while stack:
        current_dir, rel_parts, depth = stack.pop()
        try:
            with os.scandir(current_dir) as it:
                children = sorted(it, key=lambda entry: entry.name)
        except OSError:
            continue

        subdirs: list[tuple[Path, tuple[str, ...], int]] = []
        for entry in children:
            name = entry.name
            if name in (".", "..") or is_secret_artifact_segment(name):
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
                continue
            child_parts = (*rel_parts, name)
            relpath = "/".join(child_parts)
            if len(relpath) > MAX_ARTIFACT_RELPATH_LEN:
                continue
            if stat.S_ISDIR(st.st_mode):
                if depth < max_depth:
                    try:
                        child_resolved = Path(entry.path).resolve(strict=True)
                    except OSError:
                        continue
                    if child_resolved.is_relative_to(artifacts_resolved):
                        subdirs.append((Path(entry.path), child_parts, depth + 1))
            elif stat.S_ISREG(st.st_mode):
                if len(collected) >= scan_limit:
                    hit_scan_limit = True
                    continue
                collected.append((
                    relpath,
                    name,
                    int(st.st_size),
                    float(st.st_mtime),
                    int(getattr(st, "st_ino", 0)),
                    int(getattr(st, "st_mtime_ns", 0)),
                ))
        for sub in reversed(subdirs):
            stack.append(sub)

    collected.sort(key=lambda item: item[0])
    truncated_list = hit_scan_limit or len(collected) > max_files
    return collected[:max_files], truncated_list


def artifact_files_signature(
    run_dir: Path | str,
    *,
    max_files: int = MAX_ARTIFACT_LIST_FILES,
    max_depth: int = MAX_ARTIFACT_LIST_DEPTH,
) -> tuple[tuple[str, int, int, int], ...] | None:
    """Lightweight deterministic signature of visible files under runs/<slug>/artifacts/."""
    try:
        scanned = _scan_artifact_files(run_dir, max_files=max_files, max_depth=max_depth)
    except OSError:
        return None
    if scanned is None:
        return None
    entries, _ = scanned
    return tuple((relpath, ino, size_bytes, mtime_ns) for relpath, _, size_bytes, _, ino, mtime_ns in entries)


def list_artifact_files(
    run_dir: Path | str,
    *,
    run_id: str,
    url_run_id: str | None = None,
    api_prefix: str = "/api/v1/runs",
    max_files: int = MAX_ARTIFACT_LIST_FILES,
    max_depth: int = MAX_ARTIFACT_LIST_DEPTH,
) -> dict:
    """List visible non-secret regular files under runs/<slug>/artifacts/."""
    scanned = _scan_artifact_files(run_dir, max_files=max_files, max_depth=max_depth)
    encoded_run = quote(str(url_run_id if url_run_id is not None else run_id), safe="")
    files = []
    truncated_list = False
    if scanned is not None:
        entries, truncated_list = scanned
        for relpath, name, size_bytes, mtime, _, _ in entries:
            ext = PurePosixPath(name).suffix.lower()
            previewable = ext in PREVIEWABLE_ARTIFACT_EXTENSIONS
            encoded_path = quote(relpath, safe="")
            download_url = f"{api_prefix}/{encoded_run}/artifacts/download?path={encoded_path}"
            preview_url = (
                f"{api_prefix}/{encoded_run}/artifacts/preview?path={encoded_path}"
                if previewable
                else None
            )
            files.append({
                "path": relpath,
                "name": name,
                "size_bytes": size_bytes,
                "mtime": round(mtime, 6),
                "mtime_iso": datetime.fromtimestamp(mtime, timezone.utc).isoformat(),
                "extension": ext,
                "kind": artifact_kind(ext),
                "media_type": artifact_media_type(ext),
                "previewable": previewable,
                "preview_url": preview_url,
                "download_url": download_url,
            })
    return {
        "schema_version": 1,
        "run_id": str(run_id),
        "max_preview_bytes": DEFAULT_ARTIFACT_PREVIEW_BYTES,
        "truncated_list": truncated_list,
        "files": files,
    }


def _open_artifact_fd(run_dir: Path | str, parts: tuple[str, ...]) -> tuple[int, os.stat_result]:
    """Open a regular file strictly inside runs/<slug>/artifacts/ rejecting symlinks at every step."""
    run_root = Path(run_dir).resolve(strict=True)
    artifacts_dir = run_root / ARTIFACTS_DIR_NAME
    try:
        art_lstat = artifacts_dir.lstat()
    except FileNotFoundError as exc:
        raise FileNotFoundError("Artifact not found") from exc
    except OSError as exc:
        raise ArtifactForbiddenError("Artifacts directory is unavailable") from exc
    if stat.S_ISLNK(art_lstat.st_mode) or _is_reparse_point(art_lstat):
        raise ArtifactForbiddenError("Symlink artifacts directory is forbidden")
    if not stat.S_ISDIR(art_lstat.st_mode):
        raise FileNotFoundError("Artifact not found")

    artifacts_resolved = artifacts_dir.resolve(strict=True)
    if not artifacts_resolved.is_relative_to(run_root):
        raise ArtifactForbiddenError("Artifacts directory escapes run root")

    descriptors: list[int] = []
    file_fd: int | None = None
    try:
        if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
            run_fd = os.open(run_root, os.O_RDONLY | os.O_DIRECTORY)
            descriptors.append(run_fd)

            def _open_dir_step(name: str, parent_fd: int) -> int:
                try:
                    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
                except OSError as err:
                    if err.errno == errno.ELOOP:
                        raise ArtifactForbiddenError("Symlink traversal in artifacts is forbidden") from err
                    if err.errno == errno.ENOTDIR:
                        try:
                            info = os.lstat(name, dir_fd=parent_fd)
                        except OSError:
                            info = None
                        if info is not None and stat.S_ISLNK(info.st_mode):
                            raise ArtifactForbiddenError("Symlink traversal in artifacts is forbidden") from err
                        raise FileNotFoundError("Artifact not found") from err
                    if err.errno == errno.ENOENT:
                        raise FileNotFoundError("Artifact not found") from err
                    if err.errno in (errno.EACCES, errno.EPERM):
                        raise ArtifactForbiddenError("Artifact is not accessible") from err
                    raise ArtifactPathError(f"Artifact unavailable: {err.strerror}") from err

            parent = _open_dir_step(ARTIFACTS_DIR_NAME, run_fd)
            descriptors.append(parent)
            for part in parts[:-1]:
                parent = _open_dir_step(part, parent)
                descriptors.append(parent)

            leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            try:
                file_fd = os.open(parts[-1], leaf_flags, dir_fd=parent)
            except OSError as err:
                if err.errno == errno.ELOOP:
                    raise ArtifactForbiddenError("Symlink artifacts are forbidden") from err
                if err.errno in (errno.ENOENT, errno.EISDIR, errno.ENOTDIR):
                    raise FileNotFoundError("Artifact not found") from err
                if err.errno in (errno.EACCES, errno.EPERM):
                    raise ArtifactForbiddenError("Artifact is not accessible") from err
                raise ArtifactPathError(f"Artifact unavailable: {err.strerror}") from err
        else:
            cursor = artifacts_dir
            for part in parts:
                cursor = cursor / part
                try:
                    info = cursor.lstat()
                except (FileNotFoundError, NotADirectoryError) as exc:
                    raise FileNotFoundError("Artifact not found") from exc
                if stat.S_ISLNK(info.st_mode) or _is_reparse_point(info):
                    raise ArtifactForbiddenError("Symlink artifacts are forbidden")
            if stat.S_ISDIR(info.st_mode):
                raise FileNotFoundError("Artifact path is a directory")
            if not stat.S_ISREG(info.st_mode):
                raise ArtifactPathError("Artifact must be a regular file")
            try:
                file_fd = os.open(cursor, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            except FileNotFoundError as exc:
                raise FileNotFoundError("Artifact not found") from exc
            except PermissionError as exc:
                raise ArtifactForbiddenError("Artifact is not accessible") from exc

        st = os.fstat(file_fd)
        if stat.S_ISDIR(st.st_mode):
            raise FileNotFoundError("Artifact path is a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactPathError("Artifact must be a regular file")

        try:
            target_resolved = (artifacts_resolved / Path(*parts)).resolve(strict=True)
        except OSError as exc:
            raise FileNotFoundError("Artifact not found") from exc
        if not target_resolved.is_relative_to(artifacts_resolved):
            raise ArtifactForbiddenError("Resolved artifact path escapes artifacts directory")

        result_fd = file_fd
        file_fd = None
        return result_fd, st
    finally:
        if file_fd is not None:
            os.close(file_fd)
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _trim_incomplete_utf8(data: bytes) -> bytes:
    """Strip an incomplete trailing UTF-8 multibyte sequence when truncating."""
    if not data or data[-1] < 0x80:
        return data
    end = len(data)
    scan = max(0, end - 4)
    idx = end - 1
    while idx >= scan and (data[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < scan:
        return data
    lead = data[idx]
    if 0xC2 <= lead <= 0xDF:
        expected = 2
    elif 0xE0 <= lead <= 0xEF:
        expected = 3
    elif 0xF0 <= lead <= 0xF4:
        expected = 4
    else:
        return data
    if end - idx < expected:
        return data[:idx]
    return data


def read_artifact_preview(
    run_dir: Path | str,
    raw_path: str,
    *,
    run_id: str,
    url_run_id: str | None = None,
    api_prefix: str = "/api/v1/runs",
    max_bytes: int = DEFAULT_ARTIFACT_PREVIEW_BYTES,
) -> dict:
    """Read a size-capped UTF-8 text preview for a .json or .md artifact."""
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_ARTIFACT_PREVIEW_BYTES:
        raise ArtifactPathError(f"max_bytes must be an integer in 1..{MAX_ARTIFACT_PREVIEW_BYTES}")
    canonical_path, parts = validate_artifact_path(raw_path)
    name = parts[-1]
    ext = PurePosixPath(name).suffix.lower()
    if ext not in PREVIEWABLE_ARTIFACT_EXTENSIONS:
        raise ArtifactUnsupportedMediaError(
            f"Preview is only supported for .json and .md artifacts (got {ext or 'no extension'})"
        )

    fd, st = _open_artifact_fd(run_dir, parts)
    try:
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw) > max_bytes:
        truncated = True
        size_bytes = max(int(st.st_size), len(raw))
        chunk = _trim_incomplete_utf8(raw[:max_bytes])
    else:
        truncated = False
        size_bytes = len(raw)
        chunk = raw

    content = chunk.decode("utf-8", errors="replace")
    mtime = float(st.st_mtime)
    encoded_run = quote(str(url_run_id if url_run_id is not None else run_id), safe="")
    encoded_path = quote(canonical_path, safe="")
    return {
        "schema_version": 1,
        "run_id": str(run_id),
        "path": canonical_path,
        "name": name,
        "extension": ext,
        "kind": artifact_kind(ext),
        "media_type": artifact_media_type(ext),
        "content": content,
        "size_bytes": size_bytes,
        "preview_bytes": len(chunk),
        "max_preview_bytes": max_bytes,
        "truncated": truncated,
        "mtime": round(mtime, 6),
        "mtime_iso": datetime.fromtimestamp(mtime, timezone.utc).isoformat(),
        "download_url": f"{api_prefix}/{encoded_run}/artifacts/download?path={encoded_path}",
    }


def open_artifact_download(run_dir: Path | str, raw_path: str) -> tuple[int, os.stat_result, str, str, str]:
    """Validate and open a non-secret artifact file for safe read-only download.

    Returns ``(fd, stat_result, canonical_path, basename, content_type)``.
    The caller owns closing ``fd``.
    """
    canonical_path, parts = validate_artifact_path(raw_path)
    name = parts[-1]
    ext = PurePosixPath(name).suffix.lower()
    fd, st = _open_artifact_fd(run_dir, parts)
    return fd, st, canonical_path, name, artifact_download_content_type(ext)


def prepare_artifact_download(
    run_dir: Path | str,
    raw_path: str,
    *,
    stream_threshold: int = ARTIFACT_DOWNLOAD_STREAM_THRESHOLD,
) -> tuple[bytes | None, int | None, str, str]:
    """Safely open an artifact for download; reads small files inline and returns an fd for large files.

    Returns ``(data, fd, basename, content_type)``. Exactly one of ``data`` or ``fd`` is non-None.
    When ``fd`` is non-None, the caller owns closing it.
    """
    fd, st, _, basename, content_type = open_artifact_download(run_dir, raw_path)
    if st.st_size <= stream_threshold:
        try:
            with os.fdopen(fd, "rb") as stream:
                fd = -1
                data = stream.read()
        finally:
            if fd >= 0:
                os.close(fd)
        return data, None, basename, content_type
    return None, fd, basename, content_type


@contextmanager
def _open(root, relative):
    root = Path(root).resolve(strict=True)
    if not isinstance(relative, str):
        raise ValueError("Indexed path must be a relative path inside the run")
    parts = PurePosixPath(relative).parts
    if (not isinstance(relative, str) or not parts or relative != "/".join(parts)
            or any(p in (".", "..") or "\\" in p or ":" in p for p in parts)
            or relative.startswith("/")):
        raise ValueError("Indexed path must be a relative path inside the run")
    descriptors = []
    try:
        if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
            parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            descriptors.append(parent)
            for part in parts[:-1]:
                parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                descriptors.append(parent)
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        else:
            # Windows has no dir_fd traversal. Refuse every symlink/reparse path
            # before opening; the selected run remains owner-controlled local data.
            path = root
            for part in parts:
                path /= part
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    raise ValueError("Indexed paths must not traverse links")
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        descriptors.append(descriptor)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Indexed artifact must be a regular file")
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            yield stream
    except OSError as error:
        raise ValueError(f"Indexed file is unavailable: {error.strerror}") from error
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def read_bytes(root, relative, *, max_bytes=1048576):
    if type(max_bytes) is not int or not 1 <= max_bytes <= 16 * 1048576:
        raise ValueError("File byte budget must be in 1..16777216")
    with _open(root, relative) as stream:
        if os.fstat(stream.fileno()).st_size > max_bytes:
            raise ValueError("Indexed file exceeds byte budget")
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Indexed file exceeds byte budget")
    return data


def read_json(root, relative, *, max_bytes=1048576):
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    value = json.loads(read_bytes(root, relative, max_bytes=max_bytes), parse_constant=reject)
    json.dumps(value, allow_nan=False)  # Exponents such as 1e999 also fail.
    return value


def read_artifact(root, record):
    """Read a selected immutable index entry, checking its size and digest."""
    size = record.get("bytes")
    digest = record.get("sha256")
    if type(size) is not int or not 0 <= size <= 16 * 1048576:
        raise ValueError("Invalid indexed artifact size")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Invalid indexed artifact digest")
    data = read_bytes(root, record["path"], max_bytes=max(1, size))
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Indexed artifact content changed")
    return data
