# Local observation UI

A small JavaScript application consumes the same authenticated public JSON/SSE
API as external clients. The browser owns live view reduction in a dedicated
worker using HyperGAN's bundled Rust/WASM kernel. The server supplies bounded
historical bootstrap state and forwards live contributions unchanged.

No CDN, remote fonts, runtime npm installation, React, or alternate numerical
implementation is required. The shipped module is a modular ECharts build with
line charts, axes, rich-text tooltips and Canvas rendering. Explicit bounded PNG
grids render as images; tensor JSON is not interpreted as an image. The artifact
shelf uses the indexed artifact API and stream notifications,
with name, role, modality, media type, shape, step and safe downloads. Samples
are grouped by their short stable `name` (`g` generated, `x` real) and modality:
each group shows its most recent version and, when earlier versions are
retained, a range slider (with keyboard support and a `Latest` button) scrubs
back through them. A scrubbed position is kept while newer versions arrive and
falls back to the newest version once retention removes it. At most 20 groups
and 100 versions per group are rendered, and only the selected version of a
group is in the DOM. The shown picture stays until the next one is decoded, the
four versions either side of the slider are fetched ahead, and a bounded cache
of decoded pictures makes scrubbing back and forth instant.

An explicitly requested JSON tensor preview is limited to 64 KiB, eight axes and 4,096 finite
values; it validates the declared shape and shows at most 128 numbers. Unknown
media remain downloadable without decoding or executing them.

## Branding

HyperGAN follows the [255labs product UI guide](https://branding.255labs.xyz/ui/)
with its own name and HG icon and a “by 255labs” signature. Both viewer pages
load `web_assets/brand.css`, which maps the v2.0.0 semantic tokens to the shared
layout and controls. `theme.js` applies the browser's saved preference before
first paint. The viewer defaults to dark mode when storage is unavailable.
Canvas charts read the CSS palette on startup and when the theme changes.

The lockup, tokens, Manrope Variable and IBM Plex Mono come from the v2.0.0
brand kit. Check downloads against the kit's SHA-256 manifest before flattening
the font URLs to fit the asset route. The fonts and their licenses ship alongside
the CSS for offline use. Preserve the lockup geometry, 120px minimum width and
16px clear space.

## Inline HNDL

The model API records each HNDL GraphModule as a subgraph. The viewer joins
loop bodies and block-MoE experts to their parent using the recorded module
paths. Their source line numbers belong to the same file. Each child is
scoped to its caller so that two experts can use the same node ID. Parent
counts already include those weights. Independent graphs retain their own
tables. See the [viewer guide](../docs/local-web.md#model-tab) for controls.

## Rebuild

```sh
npm ci --prefix frontend
npm run --prefix frontend build
npm run --prefix frontend check
```

Node 22 was used for local validation. `package-lock.json` pins ECharts 6.1.0,
esbuild 0.28.2 and transitive dependencies. `build.mjs` produces the bundled
`app.js` plus upstream license/notice texts in `src/hypergan/web_assets`;
`--check` compares bytes without changing them. Browser runtime has no npm
requirement. HTML, CSS and the small worker remain readable static resources.

## Develop the UI while training runs

Editing the UI never requires stopping or resuming training. Start the run once
with viewer development mode, leave the watcher running, and refresh the browser:

```sh
hypergan train config.toml --run-dir runs/example --dev
# In another terminal, rebuild on every change under frontend/src:
npm run --prefix frontend watch
```

`npm run watch` uses esbuild's context/watch API and writes exactly the bytes
`npm run build` writes, so `npm run check` still passes afterwards. It rebuilds
`src/hypergan/web_assets/app.js` and the license notices, printing the bundle
size on each rebuild.

In development mode the server reads every browser asset from disk per request
and answers with `Cache-Control: no-store` and no cache validator, so a plain
refresh always shows the current files. It also prints the resolved asset
directory once at startup, and serves the checkout containing `frontend/` in
preference to the installed package, which matters when an editable install
points at a different checkout or worktree. `index.html`, `style.css` and
`view-worker.js` are served directly from `src/hypergan/web_assets` and need no
build step at all; only `app.js` comes from `frontend/src`.

The global runs index is rendered by `web_server.py` and uses the readable
`web_assets/runs.js` and `runs.css` files directly, without a bundle step. Its
external script and event listeners work with the viewer's content security
policy. Its browser regression gate is
`python -m pytest tests/browser/test_run_index.py -q`.

A small same-origin `/dev/reload.js` module polls `/dev/version` once a second
and reloads the page when the served assets change. Both routes exist only in
development mode. See [the viewer documentation](../docs/local-web.md#viewer-development-mode)
for the flags and environment variables.

The [public API contract](API.md) describes paths and envelopes. Data selection,
lineage changes and step ranges request a new bootstrap. Pending history waits
for an SSE notification, with no HTTP polling. Source events and mapped
contributions remain independently readable through the server API.

## Correctness and limits

The worker stages an entire projection frame before committing state and its
cursor. Replay does not double count; gaps require a new bootstrap. Reconnect
uses only the acknowledged application bookmark. Native EventSource's received
message ID is not used as a commit. The browser closes failed EventSources and
reopens explicitly after queued complete frames finish.

There are at most eight selected chart metrics, 2,048 reduced groups, and 128
queued frames / 1 MiB of queued text. Worker requests have a ten-second deadline.
Increasing aligned step buckets can free capacity; four automatic coarsening
attempts are the limit, then the user must narrow the range or selection.
Different metric definitions and attempts stay separate chart series. Earlier
snapshot recovery obeys backend-provided attempt/through-step lineage.

An envelope contains actual first/min/max/last observations. Optional EMA is a
presentation of those visible points, labeled separately from raw values; it is
not a newly published metric or an average of omitted history. All training and
evaluation charts use y axes that include zero. Positive-only charts start at
zero; negative values remain visible below zero. Learning curves also offer a
symmetric log scale: `sign(y) * ln(1 + abs(y))`, linear near zero and logarithmic
farther away, with ticks labeled in original units. Unlike a true log scale, it
includes zero and negative values. EMA is computed before this display transform.
Tooltips and the keyboard accessible latest-value table retain exact numeric
values, while summary cards use compact formatting.

```sh
python -m pytest tests/browser/test_viewer_ui.py -q
```

This dedicated Playwright/Chromium gate uses a real HTTP/SSE fixture: login,
plots, live updates, ACK-based reconnect, pending history without polling,
pretraining server activation, range/selection/search controls, responsive
layout, and atomic worker recovery. Missing Chromium is a failure. Integration
with the real ASGI server is additionally qualified in the server workstream.
