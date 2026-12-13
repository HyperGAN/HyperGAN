# {{MODEL_NAME}} — WebGPU / WASM Web Runtime & SDK

Self-contained offline browser demo and standalone ES module SDK (`hypergan-web.mjs`) layered onto this `hypergan-artifact/1` bundle.

## Quick Start

1. **Vendor `onnxruntime-web` locally (offline, zero CDN)**:
   Rebuild with `--ort-web-dir <path/to/onnxruntime-web/dist>`, or copy the `onnxruntime-web` `dist/` `.mjs` and `.wasm` files into `targets/web/vendor/ort/`.
   {{ORT_VENDOR_NOTE}}

2. **Serve the artifact root directory** (so `targets/web/` can fetch `../../manifest.json`, `models/`, `prior/`, and `conditioner/`):
   ```sh
   python3 -m http.server 8080 --directory <artifact_dir>
   ```
   Then open `http://127.0.0.1:8080/targets/web/`.

3. **Production COOP/COEP headers**:
   - Cloudflare Pages / Netlify: deploy `_headers` at the site root.
   - Nginx: include `nginx.conf.snippet`.
   - On hosts without COOP/COEP (GitHub Pages, embedded iframes, OBS Browser Source), `hypergan-web.mjs` detects `window.crossOriginIsolated === false` and silently falls back to single-threaded WASM (`numThreads = 1`).

## Standalone ES Module SDK (`hypergan-web.mjs`)

Use `HyperGANModel` directly in Three.js, Babylon.js, or custom WebGPU applications with shared `GPUDevice` zero-copy IO binding:

```js
import { HyperGANModel } from "./targets/web/hypergan-web.mjs";

// Optionally pass your Three.js WebGPURenderer or Babylon.js WebGPUEngine GPUDevice
const model = await HyperGANModel.load("./manifest.json", {
  gpuDevice: renderer?.backend?.device ?? null,
  cache: "opfs",
  ortBaseUrl: "./targets/web/vendor/ort/",
});

const sample = await model.sample({ seed: 42 });
const gpuBuf = model.getOutputGpuBuffer(); // zero-copy GPUBuffer on WebGPU static:1
```

## Artifact Summary

- **Precision**: `{{PRECISION}}` | **Opset**: `{{OPSET}}` | **Batch**: `{{BATCH}}`
- **Primary ONNX**: `{{PRIMARY_ONNX}}`{{EXTERNAL_DATA_NOTE}}
- **Prior**: `{{PRIOR_SUMMARY}}`
- **Conditioner**: `{{CONDITIONER_KIND}}`
- **Assets**: Offline 255labs v2 tokens, self-hosted Manrope & IBM Plex Mono `.woff2` fonts (`assets/`), zero CDN dependencies.
