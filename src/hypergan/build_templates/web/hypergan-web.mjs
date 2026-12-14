/**
 * HyperGAN Web SDK (hypergan-web.mjs)
 *
 * Zero-CDN standalone ES module for running `hypergan-artifact/1` ONNX models
 * in browsers (Three.js, Babylon.js, custom WebGPU/Canvas apps) and Web Workers.
 *
 * Features:
 * - Shared GPUDevice + ort.Tensor.fromGpuBuffer() zero-copy IO binding
 * - enableGraphCapture for static:1 models on WebGPU
 * - Explicit adapter.limits.maxBufferSize request & shader-f16 check w/ FP32/WASM fallback
 * - Runtime window.crossOriginIsolated guard (silent single-thread WASM fallback)
 * - Deterministic PCG32 + Box-Muller + IEEE-754 FP16 prior.bin sampler + SLERP/LERP
 * - Automatic sibling .onnx_data external-data fetch + SHA-256-keyed OPFS cache
 * - Client-side BT.601 colorization luma & SigLIP2 prompt-bank / remote / lazy Transformers.js
 */

const PCG_MULT = 6364136223846793005n;
const U64_MASK = 0xffffffffffffffffn;
const U32_MASK = 0xffffffffn;
const SHA256_RE = /^[0-9a-f]{64}$/;
const TWO_PI = Math.PI * 2.0;

/**
 * Canonical 32-bit PCG-XSH-RR deterministic PRNG using exact 64-bit BigInt arithmetic.
 */
export class PCG32 {
  constructor(seed = 42, stream = 54) {
    this._state = 0n;
    this._inc = ((BigInt.asUintN(64, BigInt(stream)) << 1n) | 1n) & U64_MASK;
    this._spare = null;
    this.nextU32();
    this._state = (this._state + BigInt.asUintN(64, BigInt(seed))) & U64_MASK;
    this.nextU32();
  }

  nextU32() {
    const oldState = this._state;
    this._state = (oldState * PCG_MULT + this._inc) & U64_MASK;
    const xorshifted = Number(((oldState >> 18n) ^ oldState) >> 27n & U32_MASK) >>> 0;
    const rot = Number(oldState >> 59n) & 31;
    return ((xorshifted >>> rot) | (xorshifted << ((-rot) & 31))) >>> 0;
  }

  /**
   * Unbiased uniform integer in [0, bound).
   */
  nextInt(bound) {
    const b = Math.floor(Number(bound));
    if (!Number.isFinite(b) || b <= 0) {
      throw new RangeError(`PCG32.nextInt bound must be positive, got ${bound}`);
    }
    if (b === 1) return 0;
    const ub = b >>> 0;
    const threshold = ((0x100000000 - ub) % ub) >>> 0;
    while (true) {
      const r = this.nextU32();
      if (r >= threshold) {
        return r % ub;
      }
    }
  }

  /**
   * Uniform float in (0, 1] suitable for Box-Muller log safety.
   */
  nextFloat() {
    return (this.nextU32() + 1) / 4294967296.0;
  }

  /**
   * Deterministic standard normal N(0, 1) via Box-Muller transform.
   */
  nextGaussian() {
    if (this._spare !== null) {
      const val = this._spare;
      this._spare = null;
      return val;
    }
    const u1 = Math.max(1e-12, this.nextFloat());
    const u2 = this.nextFloat();
    const radius = Math.sqrt(-2.0 * Math.log(u1));
    const theta = TWO_PI * u2;
    this._spare = radius * Math.sin(theta);
    return radius * Math.cos(theta);
  }
}

/**
 * Draw `count` standard normal values scaled by `std` using Box-Muller.
 */
export function sampleGaussian(rng, count, std = 1.0) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = rng.nextGaussian() * std;
  }
  return out;
}

/**
 * Decode a single IEEE-754 binary16 (uint16) value to a JavaScript number (float32 range).
 */
export function float16ToFloat32(bits) {
  const h = bits & 0xffff;
  const sign = (h & 0x8000) !== 0 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) {
      return sign === -1 ? -0.0 : 0.0;
    }
    return sign * Math.pow(2, -14) * (mant / 1024.0);
  }
  if (exp === 31) {
    return mant === 0 ? sign * Infinity : NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1.0 + mant / 1024.0);
}

/**
 * Decode a raw little-endian FP16 buffer (e.g. `prior/prior.bin`) into a Float32Array.
 */
export function decodeFloat16Buffer(input) {
  let bytes;
  if (input instanceof ArrayBuffer) {
    bytes = new Uint8Array(input);
  } else if (ArrayBuffer.isView(input)) {
    bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  } else {
    throw new TypeError("decodeFloat16Buffer expects an ArrayBuffer or TypedArray");
  }
  if (bytes.byteLength % 2 !== 0) {
    throw new RangeError(`FP16 buffer byte length must be even, got ${bytes.byteLength}`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = bytes.byteLength >>> 1;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = float16ToFloat32(view.getUint16(i * 2, true));
  }
  return out;
}

/**
 * Linear interpolation between two equal-length Float32Arrays.
 */
export function lerp(a, b, t) {
  if (a.length !== b.length) {
    throw new RangeError(`lerp vector length mismatch: ${a.length} vs ${b.length}`);
  }
  const alpha = Number(t);
  const oneMinus = 1.0 - alpha;
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = oneMinus * a[i] + alpha * b[i];
  }
  return out;
}

/**
 * Spherical linear interpolation (SLERP) with linear fallback for near-collinear / zero vectors.
 */
export function slerp(a, b, t) {
  if (a.length !== b.length) {
    throw new RangeError(`slerp vector length mismatch: ${a.length} vs ${b.length}`);
  }
  const alpha = Number(t);
  if (alpha <= 0.0) return new Float32Array(a);
  if (alpha >= 1.0) return new Float32Array(b);

  let normA = 0.0;
  let normB = 0.0;
  let dot = 0.0;
  for (let i = 0; i < a.length; i += 1) {
    const va = a[i];
    const vb = b[i];
    normA += va * va;
    normB += vb * vb;
    dot += va * vb;
  }
  normA = Math.sqrt(normA);
  normB = Math.sqrt(normB);
  if (normA < 1e-8 || normB < 1e-8) {
    return lerp(a, b, alpha);
  }

  const cosTheta = Math.max(-1.0, Math.min(1.0, dot / (normA * normB)));
  if (Math.abs(cosTheta) > 0.9995) {
    return lerp(a, b, alpha);
  }
  const theta = Math.acos(cosTheta);
  const sinTheta = Math.sin(theta);
  if (Math.abs(sinTheta) < 1e-8) {
    return lerp(a, b, alpha);
  }
  const wA = Math.sin((1.0 - alpha) * theta) / sinTheta;
  const wB = Math.sin(alpha * theta) / sinTheta;
  const targetNorm = (1.0 - alpha) * normA + alpha * normB;

  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i += 1) {
    out[i] = (wA * (a[i] / normA) + wB * (b[i] / normB)) * targetNorm;
  }
  return out;
}

/**
 * L2-normalize a vector into a new Float32Array.
 */
export function normalizeVector(vec, eps = 1e-8) {
  const out = new Float32Array(vec.length);
  let sumSq = 0.0;
  for (let i = 0; i < vec.length; i += 1) {
    sumSq += vec[i] * vec[i];
  }
  const denom = Math.max(Math.sqrt(sumSq), eps);
  for (let i = 0; i < vec.length; i += 1) {
    out[i] = vec[i] / denom;
  }
  return out;
}

/**
 * Center a SigLIP2 embedding with `trainMean` (if provided) and L2-normalize.
 */
export function centerAndNormalizeEmbedding(embedding, trainMean = null) {
  const arr = new Float32Array(embedding.length);
  if (trainMean && trainMean.length === embedding.length) {
    for (let i = 0; i < embedding.length; i += 1) {
      arr[i] = embedding[i] - trainMean[i];
    }
  } else {
    arr.set(embedding);
  }
  return normalizeVector(arr);
}

/**
 * Convert RGBA8 pixels to BT.601 grayscale luma NCHW [1, 1, targetH, targetW] in [-1, 1],
 * compositing transparency onto white and letterboxing to match HyperGAN colorization training.
 */
export function rgbToBt601Luma(rgbaBytes, srcWidth, srcHeight, targetWidth, targetHeight, options = {}) {
  const alphaComposite = options.alphaComposite ?? "white";
  const bg = alphaComposite === "black" ? 0.0 : 1.0;
  const out = new Float32Array(targetWidth * targetHeight);

  // Compute aspect-preserving letterbox region inside targetWidth x targetHeight.
  const scale = Math.min(targetWidth / Math.max(1, srcWidth), targetHeight / Math.max(1, srcHeight));
  const drawW = Math.max(1, Math.round(srcWidth * scale));
  const drawH = Math.max(1, Math.round(srcHeight * scale));
  const padX = Math.floor((targetWidth - drawW) / 2);
  const padY = Math.floor((targetHeight - drawH) / 2);

  for (let ty = 0; ty < targetHeight; ty += 1) {
    for (let tx = 0; tx < targetWidth; tx += 1) {
      const idx = ty * targetWidth + tx;
      if (tx < padX || tx >= padX + drawW || ty < padY || ty >= padY + drawH) {
        out[idx] = bg * 2.0 - 1.0;
        continue;
      }
      // Bilinear sample from source RGBA buffer.
      const fx = ((tx - padX + 0.5) / drawW) * srcWidth - 0.5;
      const fy = ((ty - padY + 0.5) / drawH) * srcHeight - 0.5;
      const x0 = Math.max(0, Math.min(srcWidth - 1, Math.floor(fx)));
      const y0 = Math.max(0, Math.min(srcHeight - 1, Math.floor(fy)));
      const x1 = Math.min(srcWidth - 1, x0 + 1);
      const y1 = Math.min(srcHeight - 1, y0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));
      const wy = Math.max(0, Math.min(1, fy - y0));

      const sampleChannel = (c) => {
        const i00 = (y0 * srcWidth + x0) * 4 + c;
        const i10 = (y0 * srcWidth + x1) * 4 + c;
        const i01 = (y1 * srcWidth + x0) * 4 + c;
        const i11 = (y1 * srcWidth + x1) * 4 + c;
        const top = rgbaBytes[i00] * (1 - wx) + rgbaBytes[i10] * wx;
        const bot = rgbaBytes[i01] * (1 - wx) + rgbaBytes[i11] * wx;
        return (top * (1 - wy) + bot * wy) / 255.0;
      };

      const a = sampleChannel(3);
      const r = sampleChannel(0) * a + bg * (1.0 - a);
      const g = sampleChannel(1) * a + bg * (1.0 - a);
      const b = sampleChannel(2) * a + bg * (1.0 - a);
      const y01 = 0.299 * r + 0.587 * g + 0.114 * b;
      out[idx] = Math.max(-1.0, Math.min(1.0, y01 * 2.0 - 1.0));
    }
  }
  return out;
}

/**
 * Convert RGBA8 pixels to 3-channel RGB NCHW [1, 3, targetH, targetW] in [-1, 1],
 * compositing transparency onto white (or black) and letterboxing to match colorization training
 * when built with `--include-preprocessor`.
 */
export function rgbToLetterboxNchw(rgbaBytes, srcWidth, srcHeight, targetWidth, targetHeight, options = {}) {
  const alphaComposite = options.alphaComposite ?? "white";
  const bg = alphaComposite === "black" ? 0.0 : 1.0;
  const hw = targetWidth * targetHeight;
  const out = new Float32Array(3 * hw);

  const scale = Math.min(targetWidth / Math.max(1, srcWidth), targetHeight / Math.max(1, srcHeight));
  const drawW = Math.max(1, Math.round(srcWidth * scale));
  const drawH = Math.max(1, Math.round(srcHeight * scale));
  const padX = Math.floor((targetWidth - drawW) / 2);
  const padY = Math.floor((targetHeight - drawH) / 2);

  for (let ty = 0; ty < targetHeight; ty += 1) {
    for (let tx = 0; tx < targetWidth; tx += 1) {
      const idx = ty * targetWidth + tx;
      if (tx < padX || tx >= padX + drawW || ty < padY || ty >= padY + drawH) {
        const bgVal = bg * 2.0 - 1.0;
        out[idx] = bgVal;
        out[hw + idx] = bgVal;
        out[2 * hw + idx] = bgVal;
        continue;
      }
      const fx = ((tx - padX + 0.5) / drawW) * srcWidth - 0.5;
      const fy = ((ty - padY + 0.5) / drawH) * srcHeight - 0.5;
      const x0 = Math.max(0, Math.min(srcWidth - 1, Math.floor(fx)));
      const y0 = Math.max(0, Math.min(srcHeight - 1, Math.floor(fy)));
      const x1 = Math.min(srcWidth - 1, x0 + 1);
      const y1 = Math.min(srcHeight - 1, y0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));
      const wy = Math.max(0, Math.min(1, fy - y0));

      const sampleChannel = (c) => {
        const i00 = (y0 * srcWidth + x0) * 4 + c;
        const i10 = (y0 * srcWidth + x1) * 4 + c;
        const i01 = (y1 * srcWidth + x0) * 4 + c;
        const i11 = (y1 * srcWidth + x1) * 4 + c;
        const top = rgbaBytes[i00] * (1 - wx) + rgbaBytes[i10] * wx;
        const bot = rgbaBytes[i01] * (1 - wx) + rgbaBytes[i11] * wx;
        return (top * (1 - wy) + bot * wy) / 255.0;
      };

      const a = sampleChannel(3);
      const r = sampleChannel(0) * a + bg * (1.0 - a);
      const g = sampleChannel(1) * a + bg * (1.0 - a);
      const b = sampleChannel(2) * a + bg * (1.0 - a);
      out[idx] = Math.max(-1.0, Math.min(1.0, r * 2.0 - 1.0));
      out[hw + idx] = Math.max(-1.0, Math.min(1.0, g * 2.0 - 1.0));
      out[2 * hw + idx] = Math.max(-1.0, Math.min(1.0, b * 2.0 - 1.0));
    }
  }
  return out;
}

/**
 * Sanitize a `?manifest=` query parameter, rejecting protocol-relative (`//...`),
 * cross-origin, or scheme-prefixed URLs and falling back to `defaultPath`.
 */
export function sanitizeManifestParam(custom, baseHref, defaultPath = "../../manifest.json") {
  const fallback = new URL(defaultPath || "../../manifest.json", baseHref).href;
  if (!custom || typeof custom !== "string") {
    return fallback;
  }
  const trimmed = custom.trim();
  if (
    !trimmed ||
    trimmed.startsWith("//") ||
    trimmed.startsWith("\\\\") ||
    /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)
  ) {
    return fallback;
  }
  try {
    const baseUrl = new URL(baseHref);
    const resolved = new URL(trimmed, baseUrl);
    if (resolved.origin !== baseUrl.origin) {
      return fallback;
    }
    return resolved.href;
  } catch {
    return fallback;
  }
}

/**
 * Resolve the onnxruntime-web base directory URL cleanly:
 * - When omitted, defaults relative to `hypergan-web.mjs` (`import.meta.url`).
 * - When explicitly provided (e.g. `"./targets/web/vendor/ort/"` from the artifact root),
 *   resolves relative to `globalThis.location.href` (falling back to `import.meta.url`).
 */
export function resolveOrtBaseUrl(ortBaseUrl = null) {
  let resolved;
  if (ortBaseUrl === null || ortBaseUrl === undefined || String(ortBaseUrl).trim() === "") {
    resolved = new URL("./vendor/ort/", import.meta.url).href;
  } else {
    const raw = String(ortBaseUrl).trim();
    const withSlash = raw.endsWith("/") ? raw : `${raw}/`;
    const baseHref =
      typeof globalThis !== "undefined" && globalThis.location && globalThis.location.href
        ? globalThis.location.href
        : import.meta.url;
    resolved = new URL(withSlash, baseHref).href;
  }
  return resolved.endsWith("/") ? resolved : `${resolved}/`;
}

/**
 * Deterministic ParticleGAN / Gaussian prior sampler handling:
 * - `sidecar` / `both`: FP16 `prior.bin` centers + sigma * N(0, I)
 * - `inline`: deterministic `(particle_idx[int32], eps[float32])` inputs for in-graph Gather+Mul+Add
 * - `none` / `fresh_gaussian` / `gaussian`: fresh `init_std * N(0, I)`
 */
export class PriorSampler {
  constructor(priorMeta = {}, centersFloat32 = null) {
    this.kind = String(priorMeta.kind ?? "gaussian");
    this.codeLaw = String(priorMeta.code_law ?? "table");
    this.mode = String(priorMeta.mode ?? "none");
    this.zDim = Number(priorMeta.z_dim ?? 16);
    this.numParticles = Number(priorMeta.num_particles ?? 0);
    this.sigma = Number(priorMeta.sigma ?? 0.0);
    this.initStd = Number(priorMeta.init_std ?? 1.0);
    this.centers = centersFloat32;

    if (this.centers && this.numParticles > 0 && this.centers.length !== this.numParticles * this.zDim) {
      throw new RangeError(
        `prior.bin decoded length ${this.centers.length} != num_particles (${this.numParticles}) * z_dim (${this.zDim})`
      );
    }
  }

  static fromBinary(priorMeta, priorBinBuffer = null) {
    const centers = priorBinBuffer ? decodeFloat16Buffer(priorBinBuffer) : null;
    return new PriorSampler(priorMeta, centers);
  }

  get hasParticleTable() {
    return (
      this.codeLaw !== "fresh_gaussian" &&
      this.kind !== "gaussian" &&
      this.numParticles > 0 &&
      (this.centers !== null || this.mode === "inline")
    );
  }

  sampleLatent(seed = 42, options = {}) {
    const rng = new PCG32(seed);
    const sigmaScale = Number(options.sigmaScale ?? 1.0);
    const z = new Float32Array(this.zDim);

    if (this.centers && this.numParticles > 0 && this.codeLaw !== "fresh_gaussian" && this.kind !== "gaussian") {
      const idx =
        options.particleIndex !== undefined && options.particleIndex !== null
          ? ((Math.floor(Number(options.particleIndex)) % this.numParticles) + this.numParticles) % this.numParticles
          : rng.nextInt(this.numParticles);
      const offset = idx * this.zDim;
      const effSigma = this.sigma * sigmaScale;
      for (let d = 0; d < this.zDim; d += 1) {
        z[d] = this.centers[offset + d] + effSigma * rng.nextGaussian();
      }
      return { latent: z, particleIndex: idx };
    }

    const std = this.initStd * sigmaScale;
    for (let d = 0; d < this.zDim; d += 1) {
      z[d] = std * rng.nextGaussian();
    }
    return { latent: z, particleIndex: null };
  }

  sampleInline(seed = 42, options = {}) {
    const rng = new PCG32(seed);
    const sigmaScale = Number(options.sigmaScale ?? 1.0);
    const maxP = Math.max(1, this.numParticles);
    const idx =
      options.particleIndex !== undefined && options.particleIndex !== null
        ? ((Math.floor(Number(options.particleIndex)) % maxP) + maxP) % maxP
        : rng.nextInt(maxP);
    const eps = new Float32Array(this.zDim);
    for (let d = 0; d < this.zDim; d += 1) {
      eps[d] = rng.nextGaussian() * sigmaScale;
    }
    return {
      particleIdx: new Int32Array([idx]),
      eps,
      particleIndex: idx,
    };
  }

  interpolateLatents(seedA, seedB, t, options = {}) {
    const mode = options.mode ?? "slerp";
    const a = this.sampleLatent(seedA, options).latent;
    const b = this.sampleLatent(seedB, options).latent;
    return mode === "lerp" ? lerp(a, b, t) : slerp(a, b, t);
  }
}

/**
 * Runtime crossOriginIsolated guard (handles browser Window, Web Worker, and Node.js).
 */
export function isCrossOriginIsolated() {
  if (typeof window !== "undefined" && typeof window.crossOriginIsolated === "boolean") {
    return window.crossOriginIsolated;
  }
  if (typeof globalThis !== "undefined" && typeof globalThis.crossOriginIsolated === "boolean") {
    return globalThis.crossOriginIsolated;
  }
  return false;
}

/**
 * Determine safe WASM thread count: multi-threaded when crossOriginIsolated,
 * silent automatic fallback to 1 when COOP/COEP headers are absent (GitHub Pages / iframes / OBS).
 */
export function resolveWasmNumThreads(requestedThreads = null) {
  if (!isCrossOriginIsolated()) {
    return 1;
  }
  if (Number.isInteger(requestedThreads) && requestedThreads >= 1) {
    return requestedThreads;
  }
  const cores =
    typeof navigator !== "undefined" && Number.isFinite(navigator.hardwareConcurrency)
      ? navigator.hardwareConcurrency
      : 4;
  return Math.max(1, Math.min(4, cores));
}

/**
 * Probe WebGPU adapter/device capabilities with explicit maxBufferSize limit request and shader-f16 detection.
 */
export async function initWebGPUDevice(providedDevice = null) {
  if (providedDevice) {
    const hasF16 = Boolean(providedDevice.features && providedDevice.features.has("shader-f16"));
    return {
      available: true,
      device: providedDevice,
      shared: true,
      shaderF16: hasF16,
      maxBufferSize: providedDevice.limits?.maxBufferSize ?? null,
      maxStorageBufferBindingSize: providedDevice.limits?.maxStorageBufferBindingSize ?? null,
    };
  }
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return {
      available: false,
      device: null,
      shared: false,
      shaderF16: false,
      maxBufferSize: null,
      maxStorageBufferBindingSize: null,
    };
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    return {
      available: false,
      device: null,
      shared: false,
      shaderF16: false,
      maxBufferSize: null,
      maxStorageBufferBindingSize: null,
    };
  }
  const shaderF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
  const requiredFeatures = shaderF16 ? ["shader-f16"] : [];
  const requiredLimits = {};
  if (adapter.limits && Number.isFinite(adapter.limits.maxBufferSize)) {
    requiredLimits.maxBufferSize = adapter.limits.maxBufferSize;
  }
  if (adapter.limits && Number.isFinite(adapter.limits.maxStorageBufferBindingSize)) {
    requiredLimits.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
  }
  try {
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    return {
      available: true,
      device,
      shared: false,
      shaderF16,
      maxBufferSize: device.limits?.maxBufferSize ?? requiredLimits.maxBufferSize ?? null,
      maxStorageBufferBindingSize:
        device.limits?.maxStorageBufferBindingSize ?? requiredLimits.maxStorageBufferBindingSize ?? null,
    };
  } catch {
    return {
      available: false,
      device: null,
      shared: false,
      shaderF16: false,
      maxBufferSize: null,
      maxStorageBufferBindingSize: null,
    };
  }
}

/**
 * OPFS cache keyed strictly by lowercase 64-char SHA-256 hex digest from manifest.json.
 */
export class OPFSCache {
  constructor(dirName = "hypergan-artifact-cache") {
    this.dirName = dirName;
    this._dirPromise = null;
  }

  static isSupported() {
    return (
      typeof navigator !== "undefined" &&
      Boolean(navigator.storage) &&
      typeof navigator.storage.getDirectory === "function"
    );
  }

  async _getDir() {
    if (!OPFSCache.isSupported()) return null;
    if (!this._dirPromise) {
      this._dirPromise = navigator.storage
        .getDirectory()
        .then((root) => root.getDirectoryHandle(this.dirName, { create: true }))
        .catch(() => null);
    }
    return this._dirPromise;
  }

  async get(sha256) {
    if (!SHA256_RE.test(String(sha256 || ""))) return null;
    const dir = await this._getDir();
    if (!dir) return null;
    try {
      const handle = await dir.getFileHandle(`${sha256}.bin`);
      const file = await handle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      return null;
    }
  }

  async put(sha256, bytes) {
    if (!SHA256_RE.test(String(sha256 || ""))) return false;
    const dir = await this._getDir();
    if (!dir) return false;
    try {
      const handle = await dir.getFileHandle(`${sha256}.bin`, { create: true });
      const writable = await handle.createWritable();
      await writable.write(bytes);
      await writable.close();
      return true;
    } catch {
      return false;
    }
  }
}

async function computeSha256Hex(bytes) {
  if (typeof crypto === "undefined" || !crypto.subtle) {
    return null;
  }
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const view = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < view.length; i += 1) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function resolveArtifactUrl(relPath, rootUrl) {
  return new URL(relPath, rootUrl).href;
}

function basenamePosix(relPath) {
  const parts = String(relPath || "").split("/");
  return parts[parts.length - 1] || "";
}

/**
 * Parse and validate a `hypergan-artifact/1` manifest and schema pair into resolved asset descriptors.
 */
export function parseManifestAndSchema(manifest, schema = null, manifestUrl = "http://localhost/manifest.json") {
  if (!manifest || typeof manifest !== "object") {
    throw new Error("Invalid HyperGAN manifest: expected a JSON object");
  }
  if (manifest.format && manifest.format !== "hypergan-artifact/1") {
    throw new Error(`Unsupported HyperGAN artifact format: ${manifest.format}`);
  }
  const baseHref =
    typeof globalThis !== "undefined" && globalThis.location && globalThis.location.href
      ? globalThis.location.href
      : "http://localhost/";
  const resolvedManifestUrl = new URL(manifestUrl, baseHref).href;
  const rootUrl = new URL(".", resolvedManifestUrl).href;
  const files = manifest.files && typeof manifest.files === "object" ? manifest.files : {};

  const effSchema = schema || {
    format: manifest.format || "hypergan-artifact/1",
    batch: manifest.batch || "static:1",
    precision: manifest.precision || "fp16",
    opset: manifest.opset || 20,
    models: {
      primary_onnx: "models/generator.onnx",
      primary_onnx_data: files["models/generator.onnx_data"] ? "models/generator.onnx_data" : null,
      inline_prior_onnx: files["models/generator_inline_prior.onnx"] ? "models/generator_inline_prior.onnx" : null,
    },
    inputs: [],
    outputs: [],
    prior: manifest.prior || {},
    conditioner: manifest.conditioner || { kind: "none", inputs: [] },
  };

  const models = effSchema.models || {};
  const primaryOnnx = models.primary_onnx || "models/generator.onnx";
  const primaryOnnxData = models.primary_onnx_data || (files["models/generator.onnx_data"] ? "models/generator.onnx_data" : null);
  const priorMeta = effSchema.prior || manifest.prior || {};
  const conditionerMeta = effSchema.conditioner || manifest.conditioner || { kind: "none", inputs: [] };
  const priorBinRel = priorMeta.files?.bin || null;

  const describeFile = (rel) =>
    rel
      ? {
          path: rel,
          url: resolveArtifactUrl(rel, rootUrl),
          sha256: files[rel]?.sha256 ?? null,
          bytes: files[rel]?.bytes ?? null,
        }
      : null;

  const inputs = Array.isArray(effSchema.inputs) ? effSchema.inputs : [];
  const outputs = Array.isArray(effSchema.outputs) ? effSchema.outputs : [];
  const primaryOutput = outputs[0] || {
    name: "output",
    shape: [1, 3, 64, 64],
    dtype: "float32",
    layout: "nchw",
    adapter: "none",
    range: [-1.0, 1.0],
  };

  return {
    manifestUrl: resolvedManifestUrl,
    rootUrl,
    name: manifest.name || "model",
    step: Number(manifest.step ?? 0),
    precision: String(effSchema.precision || manifest.precision || "fp16"),
    opset: Number(effSchema.opset || manifest.opset || 20),
    batch: String(effSchema.batch || manifest.batch || "static:1"),
    isStaticBatch1: String(effSchema.batch || manifest.batch || "static:1") === "static:1",
    usesInlinePrior: inputs.some((inp) => inp.role === "prior_particle_index"),
    inputs,
    outputs,
    primaryOutput,
    prior: priorMeta,
    conditioner: conditionerMeta,
    assets: {
      onnx: describeFile(primaryOnnx),
      onnxData: describeFile(primaryOnnxData),
      priorBin: describeFile(priorBinRel),
      trainMeanBin: describeFile(conditionerMeta.train_mean_bin || null),
      promptBankJson: describeFile(conditionerMeta.prompt_bank || null),
      promptBankBin: describeFile(conditionerMeta.prompt_bank_bin || null),
    },
    files,
  };
}

async function fetchAssetBytes(descriptor, { cache = null, cacheHits = null, verifyDigest = true } = {}) {
  if (!descriptor) return null;
  if (cache && descriptor.sha256) {
    const cached = await cache.get(descriptor.sha256);
    if (cached) {
      if (cacheHits) cacheHits.push(descriptor.path);
      return cached;
    }
  }
  const resp = await fetch(descriptor.url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${descriptor.path} (${resp.status} ${resp.statusText})`);
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  if (verifyDigest && descriptor.sha256) {
    const actual = await computeSha256Hex(bytes);
    if (actual && actual !== descriptor.sha256) {
      throw new Error(`SHA-256 mismatch for ${descriptor.path}: expected ${descriptor.sha256}, got ${actual}`);
    }
  }
  if (cache && descriptor.sha256) {
    await cache.put(descriptor.sha256, bytes);
  }
  return bytes;
}

async function resolveOrtModule({ ort = null, ortBaseUrl = null } = {}) {
  if (ort) return ort;
  if (typeof globalThis !== "undefined" && globalThis.ort) {
    return globalThis.ort;
  }
  const base = resolveOrtBaseUrl(ortBaseUrl);
  const candidates = ["ort.webgpu.min.mjs", "ort.all.min.mjs", "ort.min.mjs", "ort.mjs"];
  const errors = [];
  for (const file of candidates) {
    const url = new URL(file, base).href;
    try {
      const mod = await import(url);
      return mod.default || mod;
    } catch (err) {
      errors.push(`${file}: ${err?.message || err}`);
    }
  }
  throw new Error(
    `onnxruntime-web runtime not found under '${base}'. ` +
      `Rebuild with '--ort-web-dir <path-to-onnxruntime-web/dist>' or copy ORT Web dist files into '${base}'. ` +
      `(Tried: ${errors.join("; ")})`
  );
}

function getOutputImageDims(primaryOutput) {
  const shape = Array.isArray(primaryOutput?.shape) ? primaryOutput.shape : [];
  if (shape.length !== 4) {
    return { isImage: false, channels: Number(shape[1] || 1), height: 1, width: 1 };
  }
  if (primaryOutput.layout === "nhwc") {
    return {
      isImage: true,
      height: Number(shape[1]),
      width: Number(shape[2]),
      channels: Number(shape[3]),
    };
  }
  return {
    isImage: true,
    channels: Number(shape[1]),
    height: Number(shape[2]),
    width: Number(shape[3]),
  };
}

/**
 * Main standalone HyperGAN inference model handle for browser / WebGPU / WASM runtimes.
 */
export class HyperGANModel {
  constructor(state) {
    this.manifest = state.manifest;
    this.schema = state.schema;
    this.parsed = state.parsed;
    this.ort = state.ort;
    this.session = state.session;
    this.prior = state.prior;
    this.trainMean = state.trainMean;
    this.promptBank = state.promptBank;
    this.webgpu = state.webgpu;
    this.executionProvider = state.executionProvider;
    this.graphCaptureEnabled = state.graphCaptureEnabled;
    this.crossOriginIsolated = state.crossOriginIsolated;
    this.wasmNumThreads = state.wasmNumThreads;
    this.opfsCacheHits = state.opfsCacheHits;
    this.warnings = state.warnings;
    this.wgslUrl = state.wgslUrl;
    this.transformersUrl = state.transformersUrl;
    this._lazyEncoder = null;
    this._gpuOutputBuffer = state.gpuOutputBuffer || null;
    this._gpuOutputTensor = state.gpuOutputTensor || null;
    this._blitPipeline = null;
    this._blitShaderSource = null;
    this._disposed = false;
  }

  /**
   * Load a HyperGAN artifact from `manifestUrl`.
   *
   * @param {string} manifestUrl Path or URL to `manifest.json`.
   * @param {object} [options]
   * @param {GPUDevice|null} [options.gpuDevice] Optional shared WebGPU device (Three.js / Babylon.js).
   * @param {"opfs"|"none"} [options.cache="opfs"] Cache strategy keyed by manifest SHA-256.
   * @param {string} [options.ortBaseUrl="./vendor/ort/"] Local base URL for vendored onnxruntime-web files.
   * @param {object|null} [options.ort] Optional pre-imported `onnxruntime-web` module.
   * @param {boolean} [options.preferWebGPU=true] Prefer WebGPU EP when available.
   * @param {boolean|null} [options.graphCapture=null] Force enable/disable ORT Web graph capture (defaults to true for static:1).
   * @param {number|null} [options.numThreads=null] Requested WASM thread count (clamped to 1 when not crossOriginIsolated).
   * @param {string|null} [options.transformersUrl=null] Optional local/custom Transformers.js module URL for opt-in SigLIP2 encoding.
   * @param {string|null} [options.wgslUrl=null] Optional custom URL to `blit_nchw_to_rgba.wgsl`.
   */
  static async load(manifestUrl, options = {}) {
    const cacheMode = options.cache ?? "opfs";
    const resolvedOrtBaseUrl = resolveOrtBaseUrl(options.ortBaseUrl ?? null);
    const preferWebGPU = options.preferWebGPU ?? true;
    const warnings = [];
    const opfsCacheHits = [];

    const manifestResp = await fetch(manifestUrl);
    if (!manifestResp.ok) {
      throw new Error(`Failed to fetch manifest from ${manifestUrl} (${manifestResp.status})`);
    }
    const manifest = await manifestResp.json();
    const baseParsed = parseManifestAndSchema(manifest, null, manifestUrl);

    let schema = null;
    try {
      const schemaResp = await fetch(resolveArtifactUrl("schema.json", baseParsed.rootUrl));
      if (schemaResp.ok) {
        schema = await schemaResp.json();
      }
    } catch {
      // Fallback to manifest fields if schema.json is absent.
    }
    const parsed = parseManifestAndSchema(manifest, schema, manifestUrl);
    const cache = cacheMode === "opfs" && OPFSCache.isSupported() ? new OPFSCache() : null;

    // Load prior.bin, train_mean.bin, and prompt_bank sidecars in parallel with model bytes.
    const [onnxBytes, onnxDataBytes, priorBinBytes, trainMeanBytes, promptBankJson, promptBankBinBytes] =
      await Promise.all([
        fetchAssetBytes(parsed.assets.onnx, { cache, cacheHits: opfsCacheHits }),
        parsed.assets.onnxData ? fetchAssetBytes(parsed.assets.onnxData, { cache, cacheHits: opfsCacheHits }) : null,
        parsed.assets.priorBin ? fetchAssetBytes(parsed.assets.priorBin, { cache, cacheHits: opfsCacheHits }) : null,
        parsed.assets.trainMeanBin
          ? fetchAssetBytes(parsed.assets.trainMeanBin, { cache, cacheHits: opfsCacheHits })
          : null,
        parsed.assets.promptBankJson
          ? fetch(parsed.assets.promptBankJson.url).then((r) => (r.ok ? r.json() : null)).catch(() => null)
          : null,
        parsed.assets.promptBankBin
          ? fetchAssetBytes(parsed.assets.promptBankBin, { cache, cacheHits: opfsCacheHits })
          : null,
      ]);

    const prior = PriorSampler.fromBinary(parsed.prior, priorBinBytes);
    const trainMean = trainMeanBytes
      ? new Float32Array(
          trainMeanBytes.buffer.slice(trainMeanBytes.byteOffset, trainMeanBytes.byteOffset + trainMeanBytes.byteLength)
        )
      : null;

    let promptBank = null;
    if (promptBankJson && promptBankBinBytes) {
      const dim = Number(promptBankJson.dim || parsed.conditioner?.dim || 768);
      const count = Number(promptBankJson.count || promptBankJson.entries?.length || 0);
      const embeddings = new Float32Array(
        promptBankBinBytes.buffer.slice(
          promptBankBinBytes.byteOffset,
          promptBankBinBytes.byteOffset + promptBankBinBytes.byteLength
        )
      );
      promptBank = {
        dim,
        count,
        centered: Boolean(promptBankJson.centered),
        entries: Array.isArray(promptBankJson.entries) ? promptBankJson.entries : [],
        embeddings,
      };
    }

    // Configure ORT Web with crossOriginIsolated guard.
    const ort = await resolveOrtModule({ ort: options.ort, ortBaseUrl: resolvedOrtBaseUrl });
    const isolated = isCrossOriginIsolated();
    const numThreads = resolveWasmNumThreads(options.numThreads ?? null);
    if (ort.env && ort.env.wasm) {
      ort.env.wasm.wasmPaths = resolvedOrtBaseUrl;
      ort.env.wasm.numThreads = numThreads;
      if (numThreads === 1) {
        ort.env.wasm.proxy = false;
      }
    }
    if (!isolated) {
      warnings.push("crossOriginIsolated is false; running WASM single-threaded (numThreads=1).");
    }

    const webgpu = preferWebGPU
      ? await initWebGPUDevice(options.gpuDevice || null)
      : { available: false, device: null, shared: false, shaderF16: false, maxBufferSize: null };

    if (webgpu.available && parsed.precision === "fp16" && !webgpu.shaderF16) {
      warnings.push("WebGPU adapter does not advertise shader-f16; using FP32/WASM-safe fallback.");
    }
    if (webgpu.available && webgpu.device && ort.env && ort.env.webgpu) {
      try {
        ort.env.webgpu.device = webgpu.device;
      } catch {
        // Older ORT Web builds may expose read-only webgpu device property.
      }
    }

    const externalData =
      onnxDataBytes && parsed.assets.onnxData
        ? [{ path: basenamePosix(parsed.assets.onnxData.path), data: onnxDataBytes }]
        : undefined;

    const wantGraphCapture =
      options.graphCapture !== undefined && options.graphCapture !== null
        ? Boolean(options.graphCapture)
        : parsed.isStaticBatch1;

    let session = null;
    let executionProvider = "wasm";
    let graphCaptureEnabled = false;
    let gpuOutputBuffer = null;
    let gpuOutputTensor = null;

    const createSession = async (eps, enableGraphCapture) => {
      const sessOpts = {
        executionProviders: eps,
        graphOptimizationLevel: "all",
      };
      if (externalData) {
        sessOpts.externalData = externalData;
      }
      if (enableGraphCapture) {
        sessOpts.enableGraphCapture = true;
      }
      if (eps[0] === "webgpu" && parsed.isStaticBatch1) {
        sessOpts.preferredOutputLocation = "gpu-buffer";
      }
      return ort.InferenceSession.create(onnxBytes, sessOpts);
    };

    if (Array.isArray(options.executionProviders) && options.executionProviders.length > 0) {
      session = await createSession(options.executionProviders, false);
      executionProvider = String(options.executionProviders[0]);
    } else if (webgpu.available && (parsed.precision !== "fp16" || webgpu.shaderF16)) {
      try {
        if (wantGraphCapture) {
          try {
            session = await createSession(["webgpu"], true);
            executionProvider = "webgpu";
            graphCaptureEnabled = true;
          } catch {
            session = await createSession(["webgpu"], false);
            executionProvider = "webgpu";
          }
        } else {
          session = await createSession(["webgpu"], false);
          executionProvider = "webgpu";
        }
      } catch (err) {
        warnings.push(`WebGPU session creation failed (${err?.message || err}); falling back to WASM.`);
        session = await createSession(["wasm"], false);
        executionProvider = "wasm";
      }
    } else {
      session = await createSession(["wasm"], false);
      executionProvider = "wasm";
    }

    // Allocate persistent shared GPU output buffer for zero-copy IO binding when on WebGPU static:1.
    if (
      executionProvider === "webgpu" &&
      webgpu.device &&
      parsed.isStaticBatch1 &&
      ort.Tensor &&
      typeof ort.Tensor.fromGpuBuffer === "function"
    ) {
      const outShape = parsed.primaryOutput.shape.map((d) => (typeof d === "number" ? d : 1));
      const outElements = outShape.reduce((acc, v) => acc * v, 1);
      const outDtype = parsed.primaryOutput.dtype === "uint8" ? "uint8" : "float32";
      const bytesPerElem = outDtype === "uint8" ? 1 : 4;
      const byteLength = Math.max(16, Math.ceil((outElements * bytesPerElem) / 4) * 4);
      const usage =
        (globalThis.GPUBufferUsage?.STORAGE ?? 0x80) |
        (globalThis.GPUBufferUsage?.COPY_SRC ?? 0x04) |
        (globalThis.GPUBufferUsage?.COPY_DST ?? 0x08);
      try {
        gpuOutputBuffer = webgpu.device.createBuffer({
          label: "hypergan-output-buffer",
          size: byteLength,
          usage,
        });
        gpuOutputTensor = ort.Tensor.fromGpuBuffer(gpuOutputBuffer, {
          dataType: outDtype,
          dims: outShape,
        });
      } catch {
        if (gpuOutputBuffer) {
          gpuOutputBuffer.destroy?.();
        }
        gpuOutputBuffer = null;
        gpuOutputTensor = null;
      }
    }

    const wgslUrl = options.wgslUrl || new URL("./blit_nchw_to_rgba.wgsl", import.meta.url).href;

    return new HyperGANModel({
      manifest,
      schema: schema || parsed,
      parsed,
      ort,
      session,
      prior,
      trainMean,
      promptBank,
      webgpu,
      executionProvider,
      graphCaptureEnabled,
      crossOriginIsolated: isolated,
      wasmNumThreads: numThreads,
      opfsCacheHits,
      warnings,
      wgslUrl,
      transformersUrl: options.transformersUrl || null,
      gpuOutputBuffer,
      gpuOutputTensor,
    });
  }

  get outputContract() {
    return this.parsed.primaryOutput;
  }

  get conditioner() {
    return this.parsed.conditioner;
  }

  getOutputGpuBuffer() {
    return this._gpuOutputBuffer;
  }

  sampleLatent(seed = 42, options = {}) {
    return this.prior.sampleLatent(seed, options);
  }

  sampleInlineInputs(seed = 42, options = {}) {
    return this.prior.sampleInline(seed, options);
  }

  /**
   * Look up a pre-encoded prompt bank embedding by index or prompt substring.
   */
  getPromptBankEmbedding(indexOrPrompt) {
    if (!this.promptBank) return null;
    let idx = -1;
    if (typeof indexOrPrompt === "number") {
      idx = indexOrPrompt;
    } else if (typeof indexOrPrompt === "string") {
      const needle = indexOrPrompt.trim().toLowerCase();
      idx = this.promptBank.entries.findIndex((e) => String(e.prompt || "").trim().toLowerCase() === needle);
    }
    if (idx < 0 || idx >= this.promptBank.count) return null;
    const start = idx * this.promptBank.dim;
    return this.promptBank.embeddings.slice(start, start + this.promptBank.dim);
  }

  /**
   * Encode a text prompt for SigLIP2-conditioned models via:
   * 1. Offline prompt_bank.json/bin match
   * 2. Configured remote HTTPS endpoint
   * 3. Opt-in lazy Transformers.js SigLIP2 + train_mean.bin centering
   */
  async encodePrompt(prompt, options = {}) {
    const text = String(prompt || "").trim();
    const bankHit = this.getPromptBankEmbedding(text);
    if (bankHit) {
      return { embedding: bankHit, source: "prompt-bank" };
    }

    const endpoint = options.remoteEndpoint || this.parsed.conditioner?.remote_endpoint || null;
    if (endpoint && !options.forceLocalEncoder) {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, model_id: this.parsed.conditioner?.model_id }),
      });
      if (!resp.ok) {
        throw new Error(`Remote conditioner endpoint failed (${resp.status})`);
      }
      const payload = await resp.json();
      const raw = Float32Array.from(payload.embedding || payload.data || []);
      const centered = payload.centered === true ? normalizeVector(raw) : centerAndNormalizeEmbedding(raw, this.trainMean);
      return { embedding: centered, source: "remote-endpoint" };
    }

    const transformersUrl = options.transformersUrl || this.transformersUrl;
    if (!transformersUrl) {
      throw new Error(
        "Prompt is not in prompt_bank and no remote_endpoint or opt-in transformersUrl was configured."
      );
    }

    if (!this._lazyEncoder) {
      const tf = await import(transformersUrl);
      const modelId = this.parsed.conditioner?.model_id || "google/siglip2-base-patch16-224";
      const tokenizer = await tf.AutoTokenizer.from_pretrained(modelId);
      const textModel = await tf.SiglipTextModel.from_pretrained(modelId);
      this._lazyEncoder = { tokenizer, textModel };
    }
    const { tokenizer, textModel } = this._lazyEncoder;
    const inputs = await tokenizer([text], { padding: "max_length", truncation: true });
    const outputs = await textModel(inputs);
    const pooled = outputs.pooler_output || outputs.text_embeds || outputs.last_hidden_state;
    const raw = Float32Array.from(pooled.data);
    return {
      embedding: centerAndNormalizeEmbedding(raw, this.trainMean),
      source: "transformers-js",
    };
  }

  /**
   * Preprocess an HTMLImageElement / ImageBitmap / ImageData / RGBA buffer for colorization.
   * Supports both default stripped-luma models (`[1, 1, H, W]` BT.601) and `--include-preprocessor`
   * models (`[1, 3, H, W]` RGB `[-1, 1]`).
   */
  preprocessColorizationImage(source) {
    const cond = this.parsed.conditioner || {};
    const condShape = cond.shape || [1, 1, 128, 128];
    const wantsRgb = Boolean(cond.include_preprocessor) || Number(condShape[1]) === 3;
    const targetH = Number(condShape[2] || 128);
    const targetW = Number(condShape[3] || 128);
    const opts = { alphaComposite: cond.alpha_composite || "white" };

    const convert = (rgba, w, h) => {
      const luma = rgbToBt601Luma(rgba, w, h, targetW, targetH, opts);
      if (wantsRgb) {
        const rgb = rgbToLetterboxNchw(rgba, w, h, targetW, targetH, opts);
        return { data: rgb, rgb, luma, channels: 3, width: targetW, height: targetH, shape: [1, 3, targetH, targetW] };
      }
      return { data: luma, luma, channels: 1, width: targetW, height: targetH, shape: [1, 1, targetH, targetW] };
    };

    if (source && source.data instanceof Uint8ClampedArray && source.width && source.height) {
      return convert(source.data, source.width, source.height);
    }

    if (typeof document !== "undefined") {
      const w = source.naturalWidth || source.videoWidth || source.width;
      const h = source.naturalHeight || source.videoHeight || source.height;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(source, 0, 0, w, h);
      const imgData = ctx.getImageData(0, 0, w, h);
      return convert(imgData.data, w, h);
    }

    throw new TypeError("Unsupported colorization image source");
  }

  _coerceTypedArray(dtype, supplied, numel) {
    if (dtype === "int64") {
      if (supplied instanceof BigInt64Array) return supplied;
      if (supplied && (ArrayBuffer.isView(supplied) || Array.isArray(supplied))) {
        return BigInt64Array.from(supplied, (v) => (typeof v === "bigint" ? v : BigInt(Math.trunc(Number(v)))));
      }
      return new BigInt64Array(numel);
    }
    if (dtype === "int32") {
      if (supplied instanceof Int32Array) return supplied;
      if (supplied && (ArrayBuffer.isView(supplied) || Array.isArray(supplied))) {
        return Int32Array.from(supplied, (v) => Math.trunc(Number(v)));
      }
      return new Int32Array(numel);
    }
    if (dtype === "uint8") {
      if (supplied instanceof Uint8Array) return supplied;
      if (supplied && (ArrayBuffer.isView(supplied) || Array.isArray(supplied))) {
        return Uint8Array.from(supplied, (v) => Math.max(0, Math.min(255, Math.round(Number(v)))));
      }
      return new Uint8Array(numel);
    }
    if (supplied instanceof Float32Array) return supplied;
    if (supplied && (ArrayBuffer.isView(supplied) || Array.isArray(supplied))) {
      return Float32Array.from(supplied, (v) => Number(v));
    }
    return new Float32Array(numel);
  }

  _buildFeeds({ latent = null, inlineInputs = null, conditioning = {} } = {}) {
    const feeds = {};
    const ort = this.ort;
    for (const inp of this.parsed.inputs) {
      const name = inp.name;
      const concreteDims = inp.shape.map((d) => (typeof d === "number" ? d : 1));
      if (inp.role === "latent") {
        const zData = latent || this.sampleLatent(42).latent;
        feeds[name] = new ort.Tensor("float32", zData, concreteDims);
      } else if (inp.role === "prior_particle_index") {
        const idxData = inlineInputs ? inlineInputs.particleIdx : new Int32Array([0]);
        feeds[name] = new ort.Tensor("int32", idxData, concreteDims);
      } else if (inp.role === "prior_noise") {
        const epsData = inlineInputs ? inlineInputs.eps : new Float32Array(this.prior.zDim);
        feeds[name] = new ort.Tensor("float32", epsData, concreteDims);
      } else if (inp.role === "conditioning") {
        const supplied = conditioning[name];
        const numel = concreteDims.reduce((a, b) => a * b, 1);
        const dtype =
          inp.dtype === "int64"
            ? "int64"
            : inp.dtype === "int32"
              ? "int32"
              : inp.dtype === "uint8"
                ? "uint8"
                : "float32";
        if (supplied instanceof ort.Tensor) {
          feeds[name] = supplied;
        } else {
          const typed = this._coerceTypedArray(dtype, supplied, numel);
          feeds[name] = new ort.Tensor(dtype, typed, concreteDims);
        }
      }
    }
    return feeds;
  }

  /**
   * Run a single generator forward pass.
   */
  async run({ latent = null, inlineInputs = null, conditioning = {}, readback = true } = {}) {
    if (this._disposed) {
      throw new Error("HyperGANModel has been disposed");
    }
    const feeds = this._buildFeeds({ latent, inlineInputs, conditioning });
    const outName = this.parsed.primaryOutput.name;
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();

    const results = this._gpuOutputTensor
      ? await this.session.run(feeds, { [outName]: this._gpuOutputTensor })
      : await this.session.run(feeds);

    const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const tensor = results[outName];
    let data = null;
    if (readback && tensor) {
      if (typeof tensor.getData === "function") {
        data = await tensor.getData();
      } else {
        data = tensor.data;
      }
    }
    return {
      tensor,
      data,
      gpuBuffer: this._gpuOutputBuffer,
      dims: tensor ? Array.from(tensor.dims) : this.parsed.primaryOutput.shape,
      latencyMs: t1 - t0,
    };
  }

  /**
   * Sample from the learned prior using deterministic PCG32 + Box-Muller and run inference.
   */
  async sample({ seed = 42, particleIndex = null, sigmaScale = 1.0, conditioning = {}, readback = true } = {}) {
    if (this.parsed.usesInlinePrior) {
      const inlineInputs = this.sampleInlineInputs(seed, { particleIndex, sigmaScale });
      const res = await this.run({ inlineInputs, conditioning, readback });
      return { ...res, seed, particleIndex: inlineInputs.particleIndex };
    }
    const { latent, particleIndex: picked } = this.sampleLatent(seed, { particleIndex, sigmaScale });
    const res = await this.run({ latent, conditioning, readback });
    return { ...res, seed, particleIndex: picked, latent };
  }

  /**
   * Interpolate between two seeds using SLERP or LERP and run inference at fraction `t` in [0, 1].
   */
  async interpolate({ seedA = 42, seedB = 1337, t = 0.5, mode = "slerp", sigmaScale = 1.0, conditioning = {}, readback = true } = {}) {
    if (this.parsed.usesInlinePrior) {
      const a = this.sampleInlineInputs(seedA, { sigmaScale });
      const b = this.sampleInlineInputs(seedB, { sigmaScale });
      const eps = mode === "lerp" ? lerp(a.eps, b.eps, t) : slerp(a.eps, b.eps, t);
      const pickedIdx = t < 0.5 ? a.particleIndex : b.particleIndex;
      const res = await this.run({
        inlineInputs: { particleIdx: new Int32Array([pickedIdx]), eps, particleIndex: pickedIdx },
        conditioning,
        readback,
      });
      return { ...res, t, mode, particleIndex: pickedIdx };
    }
    const latent = this.prior.interpolateLatents(seedA, seedB, t, { mode, sigmaScale });
    const res = await this.run({ latent, conditioning, readback });
    return { ...res, t, mode, latent };
  }

  /**
   * Zero-copy WebGPU compute blit from `gpuBuffer` to an `rgba8unorm` GPUTexture using `blit_nchw_to_rgba.wgsl`.
   */
  async blitGpuBufferToTexture(gpuBuffer, targetTexture) {
    if (!this.webgpu?.device) {
      throw new Error("WebGPU device is not initialized");
    }
    const device = this.webgpu.device;
    const { isImage, channels, height, width } = getOutputImageDims(this.parsed.primaryOutput);
    if (!isImage) {
      throw new Error("blitGpuBufferToTexture requires a 4D image output");
    }
    if (!this._blitPipeline) {
      if (!this._blitShaderSource) {
        const resp = await fetch(this.wgslUrl);
        if (!resp.ok) throw new Error(`Failed to fetch WGSL shader (${resp.status})`);
        this._blitShaderSource = await resp.text();
      }
      const shaderModule = device.createShaderModule({ code: this._blitShaderSource });
      this._blitPipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: shaderModule, entryPoint: "main" },
      });
    }

    const layoutCode = this.parsed.primaryOutput.layout === "nhwc" ? 1 : 0;
    const adapterCode =
      this.parsed.primaryOutput.adapter === "rgba_u8"
        ? 2
        : this.parsed.primaryOutput.adapter === "rgb01" || this.parsed.primaryOutput.adapter === "rgba01"
          ? 1
          : 0;
    const paramsData = new Uint32Array([width, height, channels, layoutCode, adapterCode, 0, 0, 0]);
    const paramsBuffer = device.createBuffer({
      size: paramsData.byteLength,
      usage: (globalThis.GPUBufferUsage?.UNIFORM ?? 0x40) | (globalThis.GPUBufferUsage?.COPY_DST ?? 0x08),
    });
    device.queue.writeBuffer(paramsBuffer, 0, paramsData);

    const bindGroup = device.createBindGroup({
      layout: this._blitPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuffer } },
        { binding: 1, resource: { buffer: gpuBuffer } },
        { binding: 2, resource: targetTexture.createView() },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this._blitPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8), 1);
    pass.end();
    device.queue.submit([encoder.finish()]);
    paramsBuffer.destroy?.();
  }

  /**
   * Render a model output tensor to a 2D `<canvas>` (supports 4D images and 2D point clouds).
   */
  renderToCanvas(canvas, outputData) {
    const outInfo = this.parsed.primaryOutput;
    const { isImage, channels, height, width } = getOutputImageDims(outInfo);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!isImage) {
      // Non-image generator (e.g. gaussian-grid [B, 2] points): draw clean 2D scatter plot.
      const w = canvas.width || 256;
      const h = canvas.height || 256;
      ctx.fillStyle = "#090A0B";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#2B2D31";
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.moveTo(w / 2, 0);
      ctx.lineTo(w / 2, h);
      ctx.stroke();

      const x = Number(outputData[0] ?? 0);
      const y = Number(outputData[1] ?? 0);
      const px = ((x + 1.2) / 2.4) * w;
      const py = (1.0 - (y + 1.2) / 2.4) * h;
      ctx.fillStyle = "#D7FF3F";
      ctx.beginPath();
      ctx.arc(Math.max(6, Math.min(w - 6, px)), Math.max(6, Math.min(h - 6, py)), 6, 0, TWO_PI);
      ctx.fill();
      return;
    }

    canvas.width = width;
    canvas.height = height;
    const imageData = ctx.createImageData(width, height);
    const rgba = imageData.data;
    const layout = outInfo.layout || "nchw";
    const adapter = outInfo.adapter || "none";
    const hw = width * height;

    const toByte = (v) => {
      if (adapter === "rgba_u8") return Math.max(0, Math.min(255, Math.round(v)));
      if (adapter === "rgb01" || adapter === "rgba01") return Math.max(0, Math.min(255, Math.round(v * 255.0)));
      return Math.max(0, Math.min(255, Math.round((Math.max(-1.0, Math.min(1.0, v)) * 0.5 + 0.5) * 255.0)));
    };

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const p = y * width + x;
        let r;
        let g;
        let b;
        let a = 255;
        if (layout === "nhwc") {
          const base = p * channels;
          r = toByte(outputData[base]);
          g = toByte(channels >= 2 ? outputData[base + 1] : outputData[base]);
          b = toByte(channels >= 3 ? outputData[base + 2] : outputData[base]);
          if (channels >= 4) a = toByte(outputData[base + 3]);
        } else {
          r = toByte(outputData[p]);
          g = toByte(channels >= 2 ? outputData[hw + p] : outputData[p]);
          b = toByte(channels >= 3 ? outputData[2 * hw + p] : outputData[p]);
          if (channels >= 4) a = toByte(outputData[3 * hw + p]);
        }
        const dst = p * 4;
        rgba[dst] = r;
        rgba[dst + 1] = g;
        rgba[dst + 2] = b;
        rgba[dst + 3] = a;
      }
    }
    ctx.putImageData(imageData, 0, 0);
  }

  async dispose() {
    this._disposed = true;
    if (this._gpuOutputTensor) {
      this._gpuOutputTensor.dispose?.();
      this._gpuOutputTensor = null;
    }
    if (this._gpuOutputBuffer) {
      this._gpuOutputBuffer.destroy?.();
      this._gpuOutputBuffer = null;
    }
    if (this.session) {
      await this.session.release?.();
      this.session = null;
    }
  }
}

export default HyperGANModel;
