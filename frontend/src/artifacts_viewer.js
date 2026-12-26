// Read-only Run Artifacts viewer & download panel for runs/<slug>/artifacts/.
// Consumes the Observatory artifact files contract:
//   GET /api/v1/runs/{run_id}/artifacts/files
//   GET /api/v1/runs/{run_id}/artifacts/preview?path=<relpath>[&max_bytes=...]
//   GET /api/v1/runs/{run_id}/artifacts/download?path=<relpath>
//
// Security invariants:
// - Never uses innerHTML; all text reaches textContent and Markdown renders via
//   strictly escaped AST -> DOM creation with http/https/mailto-only link URLs.
// - Never calls /artifacts/preview for non-previewable files (e.g. .pt, .png).
// - Download URLs are always constructed deterministically from run_id + path.

import {
  artifactBadgeLabel,
  formatBytes,
  formatExactBytes,
  formatJsonPreview,
  formatTimestamp,
  formatTruncationMessage,
  inferArtifactKind,
  isPreviewableArtifact,
  renderMarkdownToFragment,
} from "./artifact_render.js";

export function buildArtifactListPath(runId) {
  return `/runs/${encodeURIComponent(String(runId))}/artifacts/files`;
}

export function buildArtifactPreviewPath(runId, relPath, { maxBytes = null } = {}) {
  const encodedRun = encodeURIComponent(String(runId));
  const encodedPath = encodeURIComponent(String(relPath));
  const suffix =
    Number.isSafeInteger(maxBytes) && maxBytes > 0 ? `&max_bytes=${maxBytes}` : "";
  return `/runs/${encodedRun}/artifacts/preview?path=${encodedPath}${suffix}`;
}

export function buildArtifactDownloadUrl(runId, relPath, { apiPrefix = "/api/v1" } = {}) {
  const prefix = String(apiPrefix || "").replace(/\/+$/, "");
  const encodedRun = encodeURIComponent(String(runId));
  const encodedPath = encodeURIComponent(String(relPath));
  return `${prefix}/runs/${encodedRun}/artifacts/download?path=${encodedPath}`;
}

export function splitArtifactPath(relPath) {
  const normalized = String(relPath ?? "");
  const slash = normalized.lastIndexOf("/");
  if (slash === -1) return { dir: "", name: normalized };
  return { dir: normalized.slice(0, slash + 1), name: normalized.slice(slash + 1) };
}

/**
 * Normalize a list response from GET /runs/{run_id}/artifacts/files into a
 * stable, UI-ready list sorted deterministically by relative path ascending.
 */
export function normalizeArtifactList(payload, runId, { apiPrefix = "/api/v1" } = {}) {
  const rawFiles = Array.isArray(payload?.files) ? payload.files : [];
  const effectiveRunId =
    typeof payload?.run_id === "string" && payload.run_id ? payload.run_id : String(runId || "");
  const files = [];

  for (const item of rawFiles) {
    if (!item || typeof item !== "object") continue;
    const relPath = typeof item.path === "string" ? item.path : "";
    if (!relPath) continue;
    const { dir, name: pathName } = splitArtifactPath(relPath);
    const name = typeof item.name === "string" && item.name ? item.name : pathName;
    const sizeBytes =
      typeof item.size_bytes === "number" && Number.isFinite(item.size_bytes) && item.size_bytes >= 0
        ? item.size_bytes
        : null;
    const mtime =
      typeof item.mtime === "number" && Number.isFinite(item.mtime) ? item.mtime : null;
    const mtimeIso = typeof item.mtime_iso === "string" ? item.mtime_iso : "";
    const kind = inferArtifactKind(item);
    const previewable = isPreviewableArtifact(item) && (kind === "json" || kind === "markdown");
    const extension =
      typeof item.extension === "string"
        ? item.extension.toLowerCase()
        : name.includes(".")
          ? name.slice(name.lastIndexOf(".")).toLowerCase()
          : "";

    files.push({
      path: relPath,
      dir,
      name,
      sizeBytes,
      mtime,
      mtimeIso,
      extension,
      kind,
      mediaType: typeof item.media_type === "string" ? item.media_type : "",
      previewable,
      badge: artifactBadgeLabel({ kind, extension, name, path: relPath }),
      downloadUrl: effectiveRunId
        ? buildArtifactDownloadUrl(effectiveRunId, relPath, { apiPrefix })
        : "",
    });
  }

  files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));

  return {
    runId: effectiveRunId,
    files,
    maxPreviewBytes:
      typeof payload?.max_preview_bytes === "number" && Number.isFinite(payload.max_preview_bytes)
        ? payload.max_preview_bytes
        : null,
    truncatedList: Boolean(payload?.truncated_list),
  };
}

export function fileVersionSignature(file) {
  if (!file) return "";
  return JSON.stringify([file.path, file.sizeBytes, file.mtime, file.mtimeIso]);
}

/**
 * Reconcile current selection after a live file-list refresh.
 * - Preserves selection if the selected file still exists.
 * - Flags `shouldReloadPreview` if a previewable selected file's size or mtime changed.
 * - Clears selection cleanly if the selected file disappeared.
 */
export function reconcileArtifactSelection(currentSelectedPath, previousSignature, nextFiles) {
  if (!currentSelectedPath) {
    return {
      selectedPath: null,
      selectedFile: null,
      selectedSignature: "",
      shouldReloadPreview: false,
    };
  }
  const match = nextFiles.find((file) => file.path === currentSelectedPath) || null;
  if (!match) {
    return {
      selectedPath: null,
      selectedFile: null,
      selectedSignature: "",
      shouldReloadPreview: false,
    };
  }
  const nextSignature = fileVersionSignature(match);
  const changed = Boolean(previousSignature) && nextSignature !== previousSignature;
  return {
    selectedPath: match.path,
    selectedFile: match,
    selectedSignature: nextSignature,
    shouldReloadPreview: Boolean(match.previewable && changed),
  };
}

async function defaultCopyText(text, fallbackEl, doc) {
  try {
    if (!globalThis.navigator?.clipboard?.writeText) throw new Error("no clipboard");
    await globalThis.navigator.clipboard.writeText(text);
    return "Copied";
  } catch {
    if (fallbackEl && globalThis.window?.getSelection && doc?.createRange) {
      try {
        const selection = globalThis.window.getSelection();
        const range = doc.createRange();
        range.selectNodeContents(fallbackEl);
        selection.removeAllRanges();
        selection.addRange(range);
        return "Selected — press Ctrl+C";
      } catch {}
    }
    return "Copy failed";
  }
}

export function artifactsViewerPanel(
  api,
  getRunId,
  { doc = document, apiPrefix = "/api/v1", copyText = defaultCopyText } = {},
) {
  const byId = (id) => doc.getElementById(id);
  const el = (tag, text, className) => {
    const node = doc.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = text;
    if (className) node.className = className;
    return node;
  };

  let activeRunId = null;
  let listRequest = 0;
  let previewRequest = 0;
  let listLoading = false;
  let listLoaded = false;
  let listError = null;
  let listSignature = "";
  let files = [];
  let truncatedList = false;
  let maxPreviewBytes = null;
  let filterQuery = "";

  let selectedPath = null;
  let selectedSignature = "";
  let previewState = null; // null | { path, status: "loading"|"ready"|"error", data, error, mode }
  let copyTimer = null;

  function setStatus(text, tone = "") {
    const node = byId("artifact-files-status");
    if (!node) return;
    node.textContent = text || "";
    node.hidden = !text;
    node.className = tone ? `artifact-files-status is-${tone}` : "artifact-files-status";
  }

  function updateCountBadge() {
    const badge = byId("artifact-files-count");
    if (!badge) return;
    if (!listLoaded && !files.length) {
      badge.hidden = true;
      return;
    }
    badge.hidden = false;
    badge.textContent = `${files.length} ${files.length === 1 ? "file" : "files"}`;
  }

  function setRefreshBusy(busy) {
    const btn = byId("artifact-files-refresh");
    if (!btn) return;
    btn.disabled = busy;
    btn.textContent = busy ? "Refreshing…" : "Refresh";
  }

  function selectedFile() {
    if (!selectedPath) return null;
    return files.find((f) => f.path === selectedPath) || null;
  }

  function filteredFiles() {
    const q = filterQuery.trim().toLowerCase();
    if (!q) return files;
    return files.filter((f) => f.path.toLowerCase().includes(q));
  }

  function clearCopyTimer() {
    if (copyTimer) {
      clearTimeout(copyTimer);
      copyTimer = null;
    }
  }

  function reset() {
    activeRunId = null;
    listRequest++;
    previewRequest++;
    listLoading = false;
    listLoaded = false;
    listError = null;
    listSignature = "";
    files = [];
    truncatedList = false;
    maxPreviewBytes = null;
    filterQuery = "";
    selectedPath = null;
    selectedSignature = "";
    previewState = null;
    clearCopyTimer();
    const filterInput = byId("artifact-files-filter");
    if (filterInput) filterInput.value = "";
    setRefreshBusy(false);
    setStatus("");
    updateCountBadge();
    render();
  }

  async function loadPreview(file, { force = false } = {}) {
    const runId = getRunId();
    if (!runId || !file || !file.previewable) return;
    if (
      !force &&
      previewState &&
      previewState.path === file.path &&
      previewState.status === "loading"
    ) {
      return;
    }

    const reqId = ++previewRequest;
    const prevMode =
      previewState && previewState.path === file.path ? previewState.mode : null;
    const defaultMode = file.kind === "markdown" ? "rendered" : "pretty";
    previewState = {
      path: file.path,
      status: "loading",
      data: null,
      error: null,
      mode: prevMode || defaultMode,
    };
    renderPreviewPane();

    try {
      const { data } = await api(buildArtifactPreviewPath(runId, file.path));
      if (reqId !== previewRequest || getRunId() !== runId || selectedPath !== file.path) {
        return;
      }
      const kind = inferArtifactKind({ ...file, ...data });
      const truncated = Boolean(data?.truncated);
      const mode =
        prevMode &&
        ((kind === "markdown" && (prevMode === "rendered" || prevMode === "raw")) ||
          (kind === "json" && !truncated && (prevMode === "pretty" || prevMode === "raw")))
          ? prevMode
          : kind === "markdown"
            ? "rendered"
            : "pretty";
      previewState = {
        path: file.path,
        status: "ready",
        data: {
          ...data,
          kind,
          truncated,
          content: typeof data?.content === "string" ? data.content : "",
          size_bytes:
            typeof data?.size_bytes === "number" && Number.isFinite(data.size_bytes)
              ? data.size_bytes
              : file.sizeBytes,
          preview_bytes:
            typeof data?.preview_bytes === "number" && Number.isFinite(data.preview_bytes)
              ? data.preview_bytes
              : null,
          downloadUrl: buildArtifactDownloadUrl(runId, file.path, { apiPrefix }),
        },
        error: null,
        mode,
      };
      renderPreviewPane();
    } catch (err) {
      if (reqId !== previewRequest || getRunId() !== runId || selectedPath !== file.path) {
        return;
      }
      previewState = {
        path: file.path,
        status: "error",
        data: null,
        error: err instanceof Error ? err.message : "Failed to load preview.",
        mode: defaultMode,
      };
      renderPreviewPane();
    }
  }

  function selectFile(file) {
    if (!file) return;
    const sameFile = selectedPath === file.path;
    selectedPath = file.path;
    selectedSignature = fileVersionSignature(file);
    renderFileList();
    if (!file.previewable) {
      // Never request /artifacts/preview for binary or non-.json/.md artifacts.
      previewRequest++;
      previewState = null;
      renderPreviewPane();
      return;
    }
    if (!sameFile || !previewState || previewState.path !== file.path || previewState.status === "error") {
      loadPreview(file, { force: true });
    } else {
      renderPreviewPane();
    }
  }

  async function refresh({ force = false } = {}) {
    bindControls();
    const runId = getRunId();
    if (!runId) return;
    if (activeRunId && activeRunId !== runId) {
      selectedPath = null;
      selectedSignature = "";
      previewState = null;
      listSignature = "";
      files = [];
      listLoaded = false;
      listError = null;
    }
    activeRunId = runId;

    const reqId = ++listRequest;
    const firstLoad = !listLoaded;
    listLoading = true;
    setRefreshBusy(true);
    if (firstLoad) {
      setStatus("Loading artifacts…");
      render();
    }

    try {
      const { data } = await api(buildArtifactListPath(runId));
      if (reqId !== listRequest || getRunId() !== runId) return;

      const normalized = normalizeArtifactList(data, runId, { apiPrefix });
      const nextSignature = JSON.stringify([
        normalized.runId,
        normalized.truncatedList,
        normalized.maxPreviewBytes,
        normalized.files.map((f) => [f.path, f.sizeBytes, f.mtime, f.mtimeIso, f.previewable]),
      ]);

      listLoaded = true;
      listError = null;
      truncatedList = normalized.truncatedList;
      maxPreviewBytes = normalized.maxPreviewBytes;
      const changed = force || nextSignature !== listSignature;
      listSignature = nextSignature;
      files = normalized.files;

      const reconciled = reconcileArtifactSelection(selectedPath, selectedSignature, files);
      selectedPath = reconciled.selectedPath;
      selectedSignature = reconciled.selectedSignature;
      if (!selectedPath) previewState = null;

      setStatus(
        truncatedList
          ? "Showing the first batch of files in runs/<slug>/artifacts/; additional files exist on disk."
          : "",
      );
      updateCountBadge();
      if (changed || firstLoad) render();

      if ((reconciled.shouldReloadPreview || force) && reconciled.selectedFile?.previewable) {
        loadPreview(reconciled.selectedFile, { force: true });
      }
    } catch (err) {
      if (reqId !== listRequest || getRunId() !== runId) return;
      // Treat 404 from legacy or mock backends without /artifacts/files as empty state.
      if (err?.status === 404) {
        listLoaded = true;
        listError = null;
        files = [];
        selectedPath = null;
        selectedSignature = "";
        previewState = null;
        setStatus("");
        updateCountBadge();
        render();
        return;
      }
      listError = err instanceof Error ? err.message : "Unable to load artifacts.";
      setStatus("");
      updateCountBadge();
      render();
    } finally {
      if (reqId === listRequest) {
        listLoading = false;
        setRefreshBusy(false);
      }
    }
  }

  function renderFileList() {
    const listEl = byId("artifact-files-list");
    if (!listEl) return;
    listEl.replaceChildren();

    const visible = filteredFiles();
    if (!visible.length) {
      const emptyLi = el("li", "No artifacts match this filter.", "artifact-file-filter-empty");
      listEl.appendChild(emptyLi);
      return;
    }

    for (const file of visible) {
      const li = el("li", undefined, "artifact-file-row");
      li.dataset.path = file.path;
      li.dataset.kind = file.kind;
      li.dataset.previewable = String(file.previewable);
      if (file.path === selectedPath) li.classList.add("is-selected");

      const selectBtn = el("button", undefined, "artifact-file-select");
      selectBtn.type = "button";
      if (file.path === selectedPath) selectBtn.setAttribute("aria-current", "true");
      selectBtn.addEventListener("click", () => selectFile(file));

      const topLine = el("span", undefined, "artifact-file-top");
      const badge = el("span", file.badge, `artifact-kind-badge kind-${file.kind}`);
      const pathSpan = el("span", undefined, "artifact-file-path");
      if (file.dir) {
        pathSpan.appendChild(el("span", file.dir, "artifact-file-dir"));
      }
      pathSpan.appendChild(el("span", file.name, "artifact-file-name"));
      topLine.appendChild(badge);
      topLine.appendChild(pathSpan);

      const ts = formatTimestamp(file.mtimeIso || file.mtime);
      const metaParts = [
        formatBytes(file.sizeBytes),
        ts.display !== "—" ? ts.display : null,
        file.previewable ? null : "Download only",
      ].filter(Boolean);
      const metaLine = el("span", metaParts.join(" · "), "artifact-file-meta");
      if (ts.title) metaLine.title = `Updated ${ts.title}`;

      selectBtn.appendChild(topLine);
      selectBtn.appendChild(metaLine);

      const safeDownloadName = file.name.replace(/[/\\]/g, "_");
      const dlLink = el("a", "Download", "text-link artifact-file-download");
      dlLink.href = file.downloadUrl;
      dlLink.download = safeDownloadName;
      dlLink.setAttribute("aria-label", `Download ${file.path}`);

      li.appendChild(selectBtn);
      li.appendChild(dlLink);
      listEl.appendChild(li);
    }
  }

  function renderPreviewPane() {
    const pane = byId("artifact-preview-pane");
    if (!pane) return;
    pane.replaceChildren();

    const file = selectedFile();
    if (!file) {
      const placeholder = el("div", undefined, "artifact-preview-empty");
      placeholder.appendChild(el("h3", "Select an artifact to inspect"));
      const previewableCount = files.filter((f) => f.previewable).length;
      const desc = previewableCount
        ? "Choose a .json or .md file from the list to view a live read-only preview, or click Download on any file."
        : "No .json or .md previewable files in this run yet. Click Download on any listed artifact to save it.";
      placeholder.appendChild(el("p", desc));
      pane.appendChild(placeholder);
      return;
    }

    const ts = formatTimestamp(file.mtimeIso || file.mtime);

    // Non-previewable file card (never fetches /artifacts/preview)
    if (!file.previewable) {
      const header = el("div", undefined, "artifact-preview-header");
      const titleBlock = el("div", undefined, "artifact-preview-title-block");
      const titleRow = el("div", undefined, "artifact-preview-title-row");
      titleRow.appendChild(el("span", file.badge, `artifact-kind-badge kind-${file.kind}`));
      titleRow.appendChild(el("code", file.path, "artifact-preview-path"));
      titleBlock.appendChild(titleRow);
      const meta = el(
        "p",
        [
          formatBytes(file.sizeBytes),
          file.sizeBytes !== null ? `(${formatExactBytes(file.sizeBytes)})` : null,
          ts.display !== "—" ? `Updated ${ts.display}` : null,
        ]
          .filter(Boolean)
          .join(" · "),
        "artifact-preview-meta",
      );
      if (ts.title) meta.title = ts.title;
      titleBlock.appendChild(meta);

      const safeDownloadName = file.name.replace(/[/\\]/g, "_");
      const actions = el("div", undefined, "artifact-preview-actions");
      const dl = el("a", "Download", "secondary small-button artifact-preview-download");
      dl.href = file.downloadUrl;
      dl.download = safeDownloadName;
      actions.appendChild(dl);
      header.appendChild(titleBlock);
      header.appendChild(actions);

      const body = el("div", undefined, "artifact-preview-nonpreviewable");
      body.appendChild(el("h3", "Binary or non-text artifact"));
      body.appendChild(
        el(
          "p",
          "Inline text preview is restricted to .json and .md files. Download this artifact to inspect it locally.",
        ),
      );
      const bigDl = el("a", `Download ${file.name}`, "secondary artifact-preview-download");
      bigDl.href = file.downloadUrl;
      bigDl.download = safeDownloadName;
      body.appendChild(bigDl);

      pane.appendChild(header);
      pane.appendChild(body);
      return;
    }

    // Loading state for previewable file
    if (!previewState || previewState.path !== file.path || previewState.status === "loading") {
      const loading = el("div", undefined, "artifact-preview-loading");
      loading.setAttribute("role", "status");
      loading.appendChild(el("p", `Loading preview for ${file.path}…`));
      pane.appendChild(loading);
      return;
    }

    // Error state for previewable file
    if (previewState.status === "error") {
      const errBox = el("div", undefined, "artifact-preview-error");
      errBox.setAttribute("role", "alert");
      errBox.appendChild(el("h3", `Could not preview ${file.path}`));
      errBox.appendChild(el("p", previewState.error || "Unknown error"));
      const actions = el("div", undefined, "artifact-preview-actions");
      const retryBtn = el("button", "Retry preview", "secondary small-button");
      retryBtn.type = "button";
      retryBtn.addEventListener("click", () => loadPreview(file, { force: true }));
      const dl = el("a", "Download", "secondary small-button artifact-preview-download");
      dl.href = file.downloadUrl;
      dl.download = file.name;
      actions.appendChild(retryBtn);
      actions.appendChild(dl);
      errBox.appendChild(actions);
      pane.appendChild(errBox);
      return;
    }

    // Loaded preview
    const data = previewState.data;
    const kind = data.kind;
    const truncated = Boolean(data.truncated);
    const downloadUrl = data.downloadUrl || file.downloadUrl;
    const previewTs = formatTimestamp(data.mtime_iso || data.mtime || file.mtimeIso || file.mtime);
    const jsonFormatted =
      kind === "json" ? formatJsonPreview(data.content, { truncated }) : null;

    const header = el("div", undefined, "artifact-preview-header");
    const titleBlock = el("div", undefined, "artifact-preview-title-block");
    const titleRow = el("div", undefined, "artifact-preview-title-row");
    titleRow.appendChild(el("span", file.badge, `artifact-kind-badge kind-${kind}`));
    titleRow.appendChild(el("code", file.path, "artifact-preview-path"));
    if (truncated) {
      titleRow.appendChild(el("span", "Truncated", "artifact-truncated-badge"));
    }
    titleBlock.appendChild(titleRow);

    const modeNote =
      kind === "json"
        ? jsonFormatted.pretty && previewState.mode === "pretty"
          ? "Pretty-printed JSON"
          : truncated
            ? "Raw text (truncated)"
            : jsonFormatted.parseError
              ? "Raw text (invalid JSON)"
              : "Raw JSON"
        : previewState.mode === "rendered"
          ? "Rendered Markdown"
          : "Raw Markdown";

    const metaParts = [
      formatBytes(data.size_bytes),
      previewTs.display !== "—" ? `Updated ${previewTs.display}` : null,
      modeNote,
    ].filter(Boolean);
    const metaEl = el("p", metaParts.join(" · "), "artifact-preview-meta");
    if (previewTs.title) metaEl.title = previewTs.title;
    titleBlock.appendChild(metaEl);

    const actions = el("div", undefined, "artifact-preview-actions");

    // Mode toggle: Rendered/Raw for Markdown, Pretty/Raw for valid non-truncated JSON
    if (kind === "markdown" || (kind === "json" && jsonFormatted.pretty)) {
      const seg = el("div", undefined, "artifact-mode-seg");
      seg.setAttribute("role", "group");
      seg.setAttribute("aria-label", "Preview format");
      const modes =
        kind === "markdown"
          ? [
              ["rendered", "Rendered"],
              ["raw", "Raw"],
            ]
          : [
              ["pretty", "Pretty"],
              ["raw", "Raw"],
            ];
      for (const [modeId, label] of modes) {
        const btn = el(
          "button",
          label,
          `artifact-mode-btn${previewState.mode === modeId ? " is-active" : ""}`,
        );
        btn.type = "button";
        btn.dataset.mode = modeId;
        btn.setAttribute("aria-pressed", String(previewState.mode === modeId));
        btn.addEventListener("click", () => {
          if (previewState.mode === modeId) return;
          previewState.mode = modeId;
          renderPreviewPane();
        });
        seg.appendChild(btn);
      }
      actions.appendChild(seg);
    }

    const copyBtn = el("button", "Copy", "secondary small-button artifact-copy-btn");
    copyBtn.type = "button";
    const copyStatus = el("span", "", "sr-only");
    copyStatus.setAttribute("role", "status");

    const safeDownloadName = file.name.replace(/[/\\]/g, "_");
    const dlBtn = el("a", "Download", "secondary small-button artifact-preview-download");
    dlBtn.href = downloadUrl;
    dlBtn.download = safeDownloadName;

    actions.appendChild(copyBtn);
    actions.appendChild(copyStatus);
    actions.appendChild(dlBtn);
    header.appendChild(titleBlock);
    header.appendChild(actions);
    pane.appendChild(header);

    // Clear truncation banner showing previewed bytes vs total size + Download CTA
    if (truncated) {
      const banner = el("div", undefined, "artifact-truncation-banner");
      banner.setAttribute("role", "status");
      const msg = el(
        "span",
        formatTruncationMessage({
          previewBytes: data.preview_bytes,
          sizeBytes: data.size_bytes,
        }),
      );
      const bannerDl = el("a", "Download full file", "artifact-truncation-download");
      bannerDl.href = downloadUrl;
      bannerDl.download = safeDownloadName;
      banner.appendChild(msg);
      banner.appendChild(bannerDl);
      pane.appendChild(banner);
    }

    // Non-fatal parse notice when invalid JSON falls back to raw text
    if (kind === "json" && !truncated && jsonFormatted.parseError) {
      const note = el(
        "p",
        `Showing raw text because JSON parsing failed (${jsonFormatted.parseError}).`,
        "artifact-parse-note",
      );
      pane.appendChild(note);
    }

    // Preview content body
    const bodyWrap = el("div", undefined, "artifact-preview-body");
    bodyWrap.tabIndex = 0;

    let textToCopy = data.content;
    let fallbackSelectEl = null;

    if (!data.content.length) {
      bodyWrap.appendChild(el("p", "(Empty file)", "artifact-empty-file"));
    } else if (kind === "markdown" && previewState.mode === "rendered") {
      const mdPane = el("div", undefined, "artifact-md-pane");
      mdPane.appendChild(renderMarkdownToFragment(data.content, doc));
      bodyWrap.appendChild(mdPane);
      fallbackSelectEl = mdPane;
    } else {
      const displayed =
        kind === "json" && jsonFormatted.pretty && previewState.mode === "pretty"
          ? jsonFormatted.text
          : data.content;
      textToCopy = displayed;
      const pre = el("pre", undefined, "artifact-code-pane");
      const code = el("code", displayed);
      pre.appendChild(code);
      bodyWrap.appendChild(pre);
      fallbackSelectEl = code;
    }

    copyBtn.addEventListener("click", async () => {
      const statusText = await copyText(textToCopy, fallbackSelectEl, doc);
      copyBtn.textContent = statusText === "Copied" ? "Copied" : statusText;
      copyStatus.textContent = statusText;
      clearCopyTimer();
      copyTimer = setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 2000);
    });

    pane.appendChild(bodyWrap);
  }

  function render() {
    const root = byId("artifact-files-root");
    if (!root) return;

    if (listLoading && !listLoaded) {
      root.replaceChildren();
      const loading = el("div", undefined, "artifact-files-empty");
      loading.setAttribute("role", "status");
      loading.appendChild(el("p", "Loading artifacts…"));
      root.appendChild(loading);
      return;
    }

    if (listError) {
      root.replaceChildren();
      const errBox = el("div", undefined, "artifact-files-error");
      errBox.setAttribute("role", "alert");
      errBox.appendChild(el("h3", "Unable to load artifacts"));
      errBox.appendChild(el("p", listError));
      const retry = el("button", "Retry", "secondary small-button");
      retry.type = "button";
      retry.addEventListener("click", () => refresh({ force: true }));
      errBox.appendChild(retry);
      root.appendChild(errBox);
      return;
    }

    if (!files.length) {
      root.replaceChildren();
      const empty = el("div", undefined, "artifact-files-empty");
      empty.appendChild(el("h3", "No artifacts yet"));
      empty.appendChild(
        el(
          "p",
          "JSON checkpoints, Markdown reports, and downloadable files synced into runs/<slug>/artifacts/ will appear here.",
        ),
      );
      root.appendChild(empty);
      return;
    }

    // Preserve existing workbench DOM (including filter input focus) across live refreshes.
    const existingList = byId("artifact-files-list");
    const existingPane = byId("artifact-preview-pane");
    const existingFilter = byId("artifact-files-filter");
    const wantsFilter = files.length > 5 || Boolean(filterQuery);
    if (existingList && existingPane && Boolean(existingFilter) === wantsFilter) {
      renderFileList();
      renderPreviewPane();
      return;
    }

    root.replaceChildren();
    const workbench = el("div", undefined, "artifact-files-workbench");

    const sidebar = el("div", undefined, "artifact-files-sidebar");
    if (wantsFilter) {
      const filterWrap = el("label", undefined, "artifact-files-filter-wrap");
      filterWrap.appendChild(el("span", "Filter artifacts", "sr-only"));
      const filterInput = doc.createElement("input");
      filterInput.id = "artifact-files-filter";
      filterInput.type = "search";
      filterInput.placeholder = "Filter artifacts…";
      filterInput.autocomplete = "off";
      filterInput.value = filterQuery;
      filterInput.addEventListener("input", () => {
        filterQuery = filterInput.value;
        renderFileList();
      });
      filterWrap.appendChild(filterInput);
      sidebar.appendChild(filterWrap);
    }
    const listEl = el("ul", undefined, "artifact-files-list");
    listEl.id = "artifact-files-list";
    listEl.setAttribute("aria-label", "Run artifact files");
    sidebar.appendChild(listEl);

    const previewPane = el("div", undefined, "artifact-preview-pane");
    previewPane.id = "artifact-preview-pane";
    previewPane.setAttribute("aria-label", "Artifact preview");

    workbench.appendChild(sidebar);
    workbench.appendChild(previewPane);
    root.appendChild(workbench);

    renderFileList();
    renderPreviewPane();
  }

  function bindControls() {
    const refreshBtn = byId("artifact-files-refresh");
    if (refreshBtn && !refreshBtn.dataset.bound) {
      refreshBtn.dataset.bound = "true";
      refreshBtn.addEventListener("click", () => {
        refresh({ force: true }).catch(() => {});
      });
    }
  }

  bindControls();

  return {
    refresh,
    reset,
    selectFile,
    getState: () => ({
      runId: activeRunId,
      files: [...files],
      selectedPath,
      previewState,
      listLoaded,
      listError,
      maxPreviewBytes,
      truncatedList,
    }),
  };
}
