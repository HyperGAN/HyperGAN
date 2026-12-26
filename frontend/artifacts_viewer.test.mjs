import assert from "node:assert/strict";
import { test } from "node:test";
import {
  artifactBadgeLabel,
  escapeHtml,
  formatBytes,
  formatExactBytes,
  formatJsonPreview,
  formatTimestamp,
  formatTruncationMessage,
  renderMarkdownToFragment,
  renderMarkdownToSafeHtml,
  sanitizeUrl,
} from "./src/artifact_render.js";
import {
  artifactsViewerPanel,
  buildArtifactDownloadUrl,
  buildArtifactListPath,
  buildArtifactPreviewPath,
  fileVersionSignature,
  normalizeArtifactList,
  reconcileArtifactSelection,
} from "./src/artifacts_viewer.js";

// ---------------------------------------------------------------------------
// Minimal strict mock DOM for Node testing (explicitly forbids innerHTML!)
// ---------------------------------------------------------------------------

class MockTextNode {
  constructor(text) {
    this.nodeType = 3;
    this._text = String(text ?? "");
  }
  get textContent() {
    return this._text;
  }
  set textContent(v) {
    this._text = String(v ?? "");
  }
}

class MockNode {
  constructor(tagName) {
    this.nodeType = tagName === "#fragment" ? 11 : 1;
    this.tagName = tagName.toUpperCase();
    this.children = [];
    this.attributes = new Map();
    this.listeners = new Map();
    this.dataset = {};
    this.className = "";
    this.id = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.title = "";
    this.href = "";
    this.target = "";
    this.rel = "";
    this.download = "";
    this.type = "";
    this.tabIndex = -1;
    this.classList = {
      add: (cls) => {
        const parts = new Set(this.className.split(/\s+/).filter(Boolean));
        parts.add(cls);
        this.className = [...parts].join(" ");
      },
      contains: (cls) => this.className.split(/\s+/).includes(cls),
    };
  }
  set innerHTML(_val) {
    throw new Error("XSS guard: innerHTML must never be used in Artifacts viewer");
  }
  get textContent() {
    return this.children.map((c) => c.textContent).join("");
  }
  set textContent(value) {
    this.children = value === "" || value === null || value === undefined ? [] : [new MockTextNode(value)];
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === "id") this.id = String(value);
    if (name === "class") this.className = String(value);
  }
  getAttribute(name) {
    if (name === "href" && this.href) return this.href;
    if (name === "target" && this.target) return this.target;
    if (name === "rel" && this.rel) return this.rel;
    if (name === "download" && this.download) return this.download;
    return this.attributes.get(name) ?? null;
  }
  appendChild(child) {
    if (child.nodeType === 11) {
      for (const c of child.children) this.children.push(c);
      child.children = [];
      return child;
    }
    this.children.push(child);
    return child;
  }
  replaceChildren(...nodes) {
    this.children = [];
    for (const n of nodes) this.appendChild(n);
  }
  addEventListener(event, fn) {
    if (!this.listeners.has(event)) this.listeners.set(event, []);
    this.listeners.get(event).push(fn);
  }
  click() {
    for (const fn of this.listeners.get("click") || []) fn({ target: this });
  }
  findAll(predicate, out = []) {
    if (predicate(this)) out.push(this);
    for (const child of this.children) {
      if (child instanceof MockNode) child.findAll(predicate, out);
    }
    return out;
  }
}

function createMockDocument() {
  const root = new MockNode("div");
  const doc = {
    root,
    createElement: (tag) => new MockNode(tag),
    createTextNode: (text) => new MockTextNode(text),
    createDocumentFragment: () => new MockNode("#fragment"),
    getElementById: (id) => root.findAll((n) => n.id === id)[0] || null,
  };
  for (const [tag, id] of [
    ["span", "artifact-files-count"],
    ["button", "artifact-files-refresh"],
    ["p", "artifact-files-status"],
    ["div", "artifact-files-root"],
  ]) {
    const el = doc.createElement(tag);
    el.id = id;
    root.appendChild(el);
  }
  return doc;
}

// ---------------------------------------------------------------------------
// 1. URL construction & encoding
// ---------------------------------------------------------------------------

test("artifact list, preview, and download URLs encode run_id and nested relative paths", () => {
  assert.equal(
    buildArtifactListPath("run-2026/alpha"),
    "/runs/run-2026%2Falpha/artifacts/files",
  );
  assert.equal(
    buildArtifactPreviewPath("cifar10-v1", "reports/cross_verify_report.md"),
    "/runs/cifar10-v1/artifacts/preview?path=reports%2Fcross_verify_report.md",
  );
  assert.equal(
    buildArtifactPreviewPath("cifar10-v1", "reports/my report.md"),
    "/runs/cifar10-v1/artifacts/preview?path=reports%2Fmy%20report.md",
  );
  assert.equal(
    buildArtifactPreviewPath("cifar10-v1", "best_rules_live.json", { maxBytes: 131072 }),
    "/runs/cifar10-v1/artifacts/preview?path=best_rules_live.json&max_bytes=131072",
  );
  assert.equal(
    buildArtifactDownloadUrl("cifar10-v1", "sub/my report 100%.md"),
    "/api/v1/runs/cifar10-v1/artifacts/download?path=sub%2Fmy%20report%20100%25.md",
  );
  assert.equal(
    buildArtifactDownloadUrl("run with spaces", "weights/ckpt.pt", { apiPrefix: "/api" }),
    "/api/runs/run%20with%20spaces/artifacts/download?path=weights%2Fckpt.pt",
  );
});

// ---------------------------------------------------------------------------
// 2. Formatting, normalization, and live-refresh state reconciliation
// ---------------------------------------------------------------------------

test("normalizeArtifactList sorts deterministically, classifies kinds, and constructs download URLs", () => {
  const normalized = normalizeArtifactList(
    {
      schema_version: 1,
      run_id: "demo-run",
      max_preview_bytes: 262144,
      truncated_list: false,
      files: [
        {
          path: "weights/latest.pt",
          name: "latest.pt",
          size_bytes: 4194304,
          mtime: 1798312355,
          mtime_iso: "2026-12-26T12:35:55+00:00",
          extension: ".pt",
          kind: "other",
          previewable: false,
        },
        {
          path: "best_rules_live.json",
          name: "best_rules_live.json",
          size_bytes: 2048,
          mtime: 1798312345,
          mtime_iso: "2026-12-26T12:34:56+00:00",
          extension: ".json",
          kind: "json",
          previewable: true,
        },
        {
          path: "reports/cross_verify_report.md",
          name: "cross_verify_report.md",
          size_bytes: 8192,
          mtime: 1798312350,
          mtime_iso: "2026-12-26T12:35:00+00:00",
          extension: ".md",
          kind: "markdown",
          previewable: true,
        },
      ],
    },
    "demo-run",
  );

  assert.equal(normalized.maxPreviewBytes, 262144);
  assert.equal(normalized.truncatedList, false);
  assert.deepEqual(
    normalized.files.map((f) => f.path),
    ["best_rules_live.json", "reports/cross_verify_report.md", "weights/latest.pt"],
  );
  assert.equal(normalized.files[0].previewable, true);
  assert.equal(normalized.files[0].badge, "JSON");
  assert.equal(normalized.files[1].dir, "reports/");
  assert.equal(normalized.files[1].name, "cross_verify_report.md");
  assert.equal(normalized.files[1].badge, "MD");
  assert.equal(
    normalized.files[1].downloadUrl,
    "/api/v1/runs/demo-run/artifacts/download?path=reports%2Fcross_verify_report.md",
  );
  assert.equal(normalized.files[2].previewable, false);
  assert.equal(normalized.files[2].badge, "PT");
  assert.equal(artifactBadgeLabel({ name: "sample.png", extension: ".png" }), "PNG");
});

test("reconcileArtifactSelection keeps selection, triggers reload on live update, and clears on delete", () => {
  const f1 = { path: "best_rules_live.json", sizeBytes: 100, mtime: 10, mtimeIso: "2026-12-26T00:00:10Z", previewable: true };
  const f1Updated = { ...f1, sizeBytes: 140, mtime: 20, mtimeIso: "2026-12-26T00:00:20Z" };
  const bin = { path: "ckpt.pt", sizeBytes: 1000, mtime: 10, mtimeIso: "2026-12-26T00:00:10Z", previewable: false };
  const binUpdated = { ...bin, sizeBytes: 2000, mtime: 30, mtimeIso: "2026-12-26T00:00:30Z" };

  // Unchanged previewable file does not trigger reload
  const unchanged = reconcileArtifactSelection(f1.path, fileVersionSignature(f1), [f1, bin]);
  assert.equal(unchanged.selectedPath, f1.path);
  assert.equal(unchanged.shouldReloadPreview, false);

  // Updated previewable file triggers reload
  const updated = reconcileArtifactSelection(f1.path, fileVersionSignature(f1), [f1Updated, bin]);
  assert.equal(updated.selectedPath, f1.path);
  assert.equal(updated.shouldReloadPreview, true);

  // Updated non-previewable file never triggers preview reload
  const binRes = reconcileArtifactSelection(bin.path, fileVersionSignature(bin), [f1Updated, binUpdated]);
  assert.equal(binRes.selectedPath, bin.path);
  assert.equal(binRes.shouldReloadPreview, false);

  // Deleted file clears selection cleanly
  const deleted = reconcileArtifactSelection(f1.path, fileVersionSignature(f1), [bin]);
  assert.equal(deleted.selectedPath, null);
  assert.equal(deleted.shouldReloadPreview, false);
});

test("formatBytes, formatExactBytes, formatTimestamp, and formatTruncationMessage format cleanly", () => {
  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(2048), "2.0 KB");
  assert.equal(formatBytes(262144), "256.0 KB");
  assert.equal(formatBytes(1572864), "1.50 MB");
  assert.equal(formatExactBytes(262144), "262,144 B");

  const ts = formatTimestamp("2026-12-26T12:34:56.000Z");
  assert.equal(ts.display, "2026-12-26 12:34:56 UTC");
  assert.equal(formatTimestamp(null).display, "—");

  const msg = formatTruncationMessage({ previewBytes: 262144, sizeBytes: 1048576 });
  assert.match(msg, /256\.0 KB/);
  assert.match(msg, /262,144 B/);
  assert.match(msg, /1\.00 MB/);
  assert.match(msg, /1,048,576 B/);
  assert.match(msg, /Download/);
});

// ---------------------------------------------------------------------------
// 3. JSON pretty-print + truncated / invalid fallback
// ---------------------------------------------------------------------------

test("formatJsonPreview pretty-prints valid JSON and falls back cleanly when truncated or invalid", () => {
  const valid = formatJsonPreview('{"score":0.95,"rules":["a","b"]}', { truncated: false });
  assert.equal(valid.pretty, true);
  assert.equal(valid.truncated, false);
  assert.equal(valid.parseError, null);
  assert.equal(valid.text, '{\n  "score": 0.95,\n  "rules": [\n    "a",\n    "b"\n  ]\n}');

  // Truncated JSON always stays raw (even if prefix looks cut off or accidentally parseable)
  const truncatedBroken = formatJsonPreview('{"score": 0.95, "items": [1, 2,', { truncated: true });
  assert.equal(truncatedBroken.pretty, false);
  assert.equal(truncatedBroken.truncated, true);
  assert.equal(truncatedBroken.parseError, null);
  assert.equal(truncatedBroken.text, '{"score": 0.95, "items": [1, 2,');

  const truncatedValidPrefix = formatJsonPreview('{"partial":true}', { truncated: true });
  assert.equal(truncatedValidPrefix.pretty, false);
  assert.equal(truncatedValidPrefix.text, '{"partial":true}');

  // Invalid non-truncated JSON falls back to raw with parseError
  const invalid = formatJsonPreview('{"score": NaN}', { truncated: false });
  assert.equal(invalid.pretty, false);
  assert.equal(invalid.truncated, false);
  assert.ok(invalid.parseError);
  assert.equal(invalid.text, '{"score": NaN}');

  // Empty file
  const empty = formatJsonPreview("", { truncated: false });
  assert.equal(empty.empty, true);
  assert.equal(empty.text, "");
});

// ---------------------------------------------------------------------------
// 4. Safe Markdown rendering & adversarial XSS escaping
// ---------------------------------------------------------------------------

test("sanitizeUrl strictly allows only http, https, and mailto schemes", () => {
  assert.equal(sanitizeUrl("https://example.com/docs?a=1&b=2"), "https://example.com/docs?a=1&b=2");
  assert.equal(sanitizeUrl("http://localhost:8080/run"), "http://localhost:8080/run");
  assert.equal(sanitizeUrl("mailto:ops@example.com"), "mailto:ops@example.com");

  const forbidden = [
    "",
    "   ",
    "javascript:alert(1)",
    "JAVASCRIPT:alert(1)",
    "JaVaScRiPt:alert(1)",
    "  javascript:alert(1)",
    "java\tscript:alert(1)",
    "java\nscript:alert(1)",
    "java\rscript:alert(1)",
    "\u0000javascript:alert(1)",
    "&#106;avascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
    "vbscript:msgbox(1)",
    "file:///etc/passwd",
    "blob:https://example.com/123",
    "//evil.com/steal",
    "/relative/path",
    "../traversal",
  ];
  for (const bad of forbidden) {
    assert.equal(sanitizeUrl(bad), null, `Expected URL to be rejected: ${JSON.stringify(bad)}`);
  }
});

test("Markdown renders headings, formatting, snake_case safely, tables, lists, code, and safe links", () => {
  const md = [
    "# Cross-Verify Report",
    "",
    "File `best_rules_live.json` and identifier best_rules_live.json stay **clean** with _real italics_ and ~~old~~.",
    "",
    "| Metric | Score | Notes |",
    "| :--- | ---: | :---: |",
    "| FID | 12.4 | [Docs](https://example.com/fid_(50k)) |",
    "| Contact | ok | <mailto:qa@example.com> |",
    "",
    "> Summary quote",
    "",
    "- Item one",
    "- Item two",
    "",
    "1. First step",
    "2. Second step",
    "",
    "```json",
    '{"ok": true}',
    "```",
  ].join("\n");

  const html = renderMarkdownToSafeHtml(md);
  assert.match(html, /<h1>Cross-Verify Report<\/h1>/);
  assert.match(html, /<code>best_rules_live\.json<\/code>/);
  // Underscores inside identifiers must NOT become <em>
  assert.match(html, /identifier best_rules_live\.json stay <strong>clean<\/strong> with <em>real italics<\/em>/);
  assert.match(html, /<del>old<\/del>/);
  assert.match(html, /<table class="md-table">/);
  assert.match(html, /<th scope="col" class="md-align-right">Score<\/th>/);
  assert.match(
    html,
    /<a href="https:\/\/example\.com\/fid_\(50k\)" target="_blank" rel="noopener noreferrer">Docs<\/a>/,
  );
  assert.match(
    html,
    /<a href="mailto:qa@example\.com" target="_blank" rel="noopener noreferrer">mailto:qa@example\.com<\/a>/,
  );
  assert.match(html, /<blockquote><p>Summary quote<\/p><\/blockquote>/);
  assert.match(html, /<ul><li>Item one<\/li><li>Item two<\/li><\/ul>/);
  assert.match(html, /<ol><li>First step<\/li><li>Second step<\/li><\/ol>/);
  assert.match(html, /<pre class="md-code-block"><code data-lang="json">\{&quot;ok&quot;: true\}<\/code><\/pre>/);
});

test("Markdown strictly escapes XSS HTML payloads and neutralizes unsafe link schemes", () => {
  const payloads = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "<svg/onload=alert(1)>",
    '<iframe src="javascript:alert(1)"></iframe>',
    '<a href="javascript:alert(1)">raw anchor</a>',
    "<details open ontoggle=alert(1)>x</details>",
    "[click js](javascript:alert(1))",
    "[click mixed](JaVaScRiPt:alert(1))",
    "[click tab](java\tscript:alert(1))",
    "[click data](data:text/html,<script>alert(1)</script>)",
    "[click vbs](vbscript:msgbox(1))",
    "[click file](file:///etc/passwd)",
    "[click proto-rel](//evil.com/phish)",
    "[click entity](&#106;avascript:alert(1))",
    "<javascript:alert(1)>",
    "![<img src=x onerror=alert(1)>](javascript:alert(1))",
    '[<script>alert(2)</script>](https://example.com/?q="><script>alert(3)</script>)',
    "### <script>alert(4)</script>",
    "| Col | Val |\n| --- | --- |\n| <img src=x onerror=alert(5)> | [x](javascript:alert(6)) |",
  ];

  const allowedTags = new Set([
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "br", "hr",
    "strong", "em", "del", "code", "pre", "blockquote",
    "ul", "ol", "li", "div", "table", "thead", "tbody", "tr", "th", "td",
    "a", "span",
  ]);
  const doc = createMockDocument();
  for (const payload of payloads) {
    const html = renderMarkdownToSafeHtml(payload);
    // Inspect every emitted HTML tag strictly against the allowlist and attribute rules.
    const tags = html.match(/<\/?[a-zA-Z][^>]*>/g) || [];
    for (const tag of tags) {
      const nameMatch = /^<\/?([a-zA-Z0-9]+)/.exec(tag);
      assert.ok(nameMatch, `Malformed tag: ${tag}`);
      const tagName = nameMatch[1].toLowerCase();
      assert.ok(allowedTags.has(tagName), `Disallowed tag <${tagName}> in: ${html}`);
      assert.ok(!/\bon[a-z]+\s*=/i.test(tag), `Inline event handler attribute in tag: ${tag}`);
      assert.ok(!/\bstyle\s*=/i.test(tag), `Inline style attribute in tag: ${tag}`);
      const hrefMatch = /\bhref="([^"]*)"/i.exec(tag);
      if (hrefMatch) {
        assert.match(hrefMatch[1], /^(?:https?:\/\/|mailto:)/i, `Unsafe href in tag: ${tag}`);
      }
    }

    // Verify DOM fragment rendering also uses zero innerHTML and creates zero dangerous elements
    const frag = renderMarkdownToFragment(payload, doc);
    const dangerousEls = frag.findAll((n) =>
      ["SCRIPT", "IMG", "SVG", "IFRAME", "DETAILS", "STYLE", "OBJECT", "EMBED"].includes(n.tagName),
    );
    assert.equal(dangerousEls.length, 0, `Dangerous DOM element created for payload: ${payload}`);

    const anchors = frag.findAll((n) => n.tagName === "A");
    for (const a of anchors) {
      assert.ok(
        a.href.startsWith("https://") || a.href.startsWith("http://") || a.href.startsWith("mailto:"),
        `Unsafe anchor href in DOM: ${a.href}`,
      );
    }
  }

  // Verify escapeHtml itself covers all 5 critical characters
  assert.equal(escapeHtml(`<a href="x" title='y'>&`), "&lt;a href=&quot;x&quot; title=&#39;y&#39;&gt;&amp;");
});

test("Markdown handles truncated unclosed code fences and pathological inputs in linear time", () => {
  const truncatedMd = "# Report\n\n```python\ndef partial():\n    return 1";
  const html = renderMarkdownToSafeHtml(truncatedMd);
  assert.match(html, /<h1>Report<\/h1>/);
  assert.match(html, /<pre class="md-code-block"><code data-lang="python">def partial\(\):\n    return 1<\/code><\/pre>/);

  // Unclosed outer bracket does not block a valid inner link
  assert.match(
    renderMarkdownToSafeHtml("[unclosed [real link](https://example.com)"),
    /\[unclosed <a href="https:\/\/example\.com\/" target="_blank" rel="noopener noreferrer">real link<\/a>/,
  );
  // Nested link inside a link does not emit nested <a> elements
  const nestedHtml = renderMarkdownToSafeHtml("[outer [inner](https://inner.example)](https://outer.example)");
  assert.equal((nestedHtml.match(/<a /g) || []).length, 1);
  assert.match(nestedHtml, /href="https:\/\/outer\.example\/"/);

  // Pathological unmatched delimiters must not trigger exponential/quadratic backtracking
  const adversarial = "*".repeat(15000) + " " + "_".repeat(15000) + " " + "[".repeat(5000);
  const start = performance.now();
  const out = renderMarkdownToSafeHtml(adversarial);
  const elapsedMs = performance.now() - start;
  assert.ok(out.length > 0);
  assert.ok(elapsedMs < 500, `Markdown parser took too long (${elapsedMs.toFixed(1)}ms)`);
});

// ---------------------------------------------------------------------------
// 5. Full artifactsViewerPanel state, DOM, preview, truncation & live refresh
// ---------------------------------------------------------------------------

test("artifactsViewerPanel renders empty state on empty list and 404, and alert on 500", async () => {
  const doc = createMockDocument();
  let mode = "empty";
  const api = async () => {
    if (mode === "empty") {
      return { status: 200, data: { schema_version: 1, run_id: "r1", files: [] } };
    }
    if (mode === "404") {
      const err = new Error("Not found");
      err.status = 404;
      throw err;
    }
    const err = new Error("Internal server error");
    err.status = 500;
    throw err;
  };

  const panel = artifactsViewerPanel(api, () => "r1", { doc });
  await panel.refresh();
  assert.match(doc.getElementById("artifact-files-root").textContent, /No artifacts yet/);

  mode = "404";
  await panel.refresh({ force: true });
  assert.match(doc.getElementById("artifact-files-root").textContent, /No artifacts yet/);

  mode = "500";
  await panel.refresh({ force: true });
  const alertEl = doc.root.findAll((n) => n.getAttribute("role") === "alert")[0];
  assert.ok(alertEl);
  assert.match(alertEl.textContent, /Internal server error/);
});

test("artifactsViewerPanel previews JSON (pretty + truncated), safe Markdown, skips binary preview, and auto-reloads live updates", async () => {
  const doc = createMockDocument();
  const calls = [];
  let copiedValue = null;
  let liveVersion = 1;

  const api = async (path) => {
    calls.push(path);
    if (path === "/runs/run-1/artifacts/files") {
      return {
        status: 200,
        data: {
          schema_version: 1,
          run_id: "run-1",
          max_preview_bytes: 262144,
          truncated_list: false,
          files: [
            {
              path: "best_rules_live.json",
              name: "best_rules_live.json",
              size_bytes: liveVersion === 1 ? 42 : 64,
              mtime: liveVersion === 1 ? 1000 : 2000,
              mtime_iso: liveVersion === 1 ? "2026-12-26T12:00:00Z" : "2026-12-26T12:05:00Z",
              extension: ".json",
              kind: "json",
              previewable: true,
            },
            {
              path: "large_scorecard.json",
              name: "large_scorecard.json",
              size_bytes: 524288,
              mtime: 1001,
              mtime_iso: "2026-12-26T12:00:01Z",
              extension: ".json",
              kind: "json",
              previewable: true,
            },
            {
              path: "reports/cross_verify_report.md",
              name: "cross_verify_report.md",
              size_bytes: 320,
              mtime: 1002,
              mtime_iso: "2026-12-26T12:00:02Z",
              extension: ".md",
              kind: "markdown",
              previewable: true,
            },
            {
              path: "weights/model.pt",
              name: "model.pt",
              size_bytes: 10485760,
              mtime: 1003,
              mtime_iso: "2026-12-26T12:00:03Z",
              extension: ".pt",
              kind: "other",
              previewable: false,
            },
          ],
        },
      };
    }
    if (path === "/runs/run-1/artifacts/preview?path=best_rules_live.json") {
      return {
        status: 200,
        data: {
          schema_version: 1,
          run_id: "run-1",
          path: "best_rules_live.json",
          name: "best_rules_live.json",
          extension: ".json",
          kind: "json",
          content: liveVersion === 1 ? '{"step":10,"score":0.8}' : '{"step":20,"score":0.95}',
          size_bytes: liveVersion === 1 ? 42 : 64,
          preview_bytes: liveVersion === 1 ? 42 : 64,
          truncated: false,
          mtime_iso: liveVersion === 1 ? "2026-12-26T12:00:00Z" : "2026-12-26T12:05:00Z",
        },
      };
    }
    if (path === "/runs/run-1/artifacts/preview?path=large_scorecard.json") {
      return {
        status: 200,
        data: {
          schema_version: 1,
          run_id: "run-1",
          path: "large_scorecard.json",
          name: "large_scorecard.json",
          extension: ".json",
          kind: "json",
          content: '{"entries":[{"id":1},{"id":2',
          size_bytes: 524288,
          preview_bytes: 262144,
          truncated: true,
          mtime_iso: "2026-12-26T12:00:01Z",
        },
      };
    }
    if (path === "/runs/run-1/artifacts/preview?path=reports%2Fcross_verify_report.md") {
      return {
        status: 200,
        data: {
          schema_version: 1,
          run_id: "run-1",
          path: "reports/cross_verify_report.md",
          name: "cross_verify_report.md",
          extension: ".md",
          kind: "markdown",
          content:
            "# Verify\n\n<script>alert(1)</script> [bad](javascript:alert(1)) [ok](https://example.com)",
          size_bytes: 320,
          preview_bytes: 320,
          truncated: false,
          mtime_iso: "2026-12-26T12:00:02Z",
        },
      };
    }
    throw new Error(`Unexpected API request: ${path}`);
  };

  const panel = artifactsViewerPanel(api, () => "run-1", {
    doc,
    copyText: async (text) => {
      copiedValue = text;
      return "Copied";
    },
  });

  await panel.refresh();
  assert.equal(doc.getElementById("artifact-files-count").textContent, "4 files");
  assert.equal(calls.length, 1);

  // 1. Click non-previewable .pt file: must NEVER call /artifacts/preview, must offer download
  const ptRow = doc.root.findAll((n) => n.dataset?.path === "weights/model.pt")[0];
  ptRow.findAll((n) => n.classList.contains("artifact-file-select"))[0].click();
  assert.equal(calls.length, 1, "Binary artifact must not trigger preview API call");
  const ptPane = doc.getElementById("artifact-preview-pane");
  assert.match(ptPane.textContent, /Inline text preview is restricted to \.json and \.md/);
  const ptDownload = ptPane.findAll((n) => n.tagName === "A")[0];
  assert.equal(
    ptDownload.href,
    "/api/v1/runs/run-1/artifacts/download?path=weights%2Fmodel.pt",
  );

  // 2. Click valid .json file: loads preview, pretty-prints, copies pretty text
  const jsonRow = doc.root.findAll((n) => n.dataset?.path === "best_rules_live.json")[0];
  jsonRow.findAll((n) => n.classList.contains("artifact-file-select"))[0].click();
  await new Promise((r) => setTimeout(r, 0));
  const codeEl = doc.getElementById("artifact-preview-pane").findAll((n) => n.tagName === "PRE")[0];
  assert.equal(codeEl.textContent, '{\n  "step": 10,\n  "score": 0.8\n}');
  const copyBtn = doc.getElementById("artifact-preview-pane").findAll((n) => n.classList.contains("artifact-copy-btn"))[0];
  copyBtn.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(copiedValue, '{\n  "step": 10,\n  "score": 0.8\n}');

  // 3. Live refresh when best_rules_live.json updates on disk auto-reloads preview!
  liveVersion = 2;
  await panel.refresh();
  await new Promise((r) => setTimeout(r, 0));
  const updatedCodeEl = doc.getElementById("artifact-preview-pane").findAll((n) => n.tagName === "PRE")[0];
  assert.equal(updatedCodeEl.textContent, '{\n  "step": 20,\n  "score": 0.95\n}');

  // 4. Click truncated .json file: shows Truncated badge, banner with byte counts + download, and raw fallback
  const truncRow = doc.root.findAll((n) => n.dataset?.path === "large_scorecard.json")[0];
  truncRow.findAll((n) => n.classList.contains("artifact-file-select"))[0].click();
  await new Promise((r) => setTimeout(r, 0));
  const truncPane = doc.getElementById("artifact-preview-pane");
  assert.ok(truncPane.findAll((n) => n.classList.contains("artifact-truncated-badge")).length === 1);
  const banner = truncPane.findAll((n) => n.classList.contains("artifact-truncation-banner"))[0];
  assert.ok(banner);
  assert.match(banner.textContent, /256\.0 KB/);
  assert.match(banner.textContent, /512\.0 KB/);
  assert.equal(
    truncPane.findAll((n) => n.tagName === "PRE")[0].textContent,
    '{"entries":[{"id":1},{"id":2',
  );

  // 5. Click .md file: safe DOM rendering (no <script>, no javascript: href), Raw toggle works
  const mdRow = doc.root.findAll((n) => n.dataset?.path === "reports/cross_verify_report.md")[0];
  mdRow.findAll((n) => n.classList.contains("artifact-file-select"))[0].click();
  await new Promise((r) => setTimeout(r, 0));
  const mdPane = doc.getElementById("artifact-preview-pane");
  assert.equal(mdPane.findAll((n) => n.tagName === "SCRIPT").length, 0);
  const mdAnchors = mdPane.findAll((n) => n.tagName === "A" && !n.classList.contains("artifact-preview-download"));
  assert.equal(mdAnchors.length, 1);
  assert.equal(mdAnchors[0].href, "https://example.com/");
  assert.equal(mdPane.findAll((n) => n.classList.contains("md-blocked-link")).length, 1);
  // Toggle to Raw mode
  const rawBtn = mdPane.findAll((n) => n.dataset?.mode === "raw")[0];
  rawBtn.click();
  assert.match(
    doc.getElementById("artifact-preview-pane").findAll((n) => n.tagName === "PRE")[0].textContent,
    /^# Verify/,
  );
  panel.reset();
});
