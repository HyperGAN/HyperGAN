/**
 * HyperGAN Interactive Web Demo Controller (app.mjs)
 *
 * Schema-driven UI supporting:
 * - Unconditional models (seed + particle override + SLERP/LERP walk)
 * - Colorization models (drag-and-drop image -> client-side BT.601 luma + white alpha composite)
 * - Text-to-image models (prompt_bank.json / remote endpoint / opt-in lazy Transformers.js SigLIP2 + train_mean.bin)
 * - Generic tensor-conditioned models
 */

import {
  HyperGANModel,
  isCrossOriginIsolated,
  resolveWasmNumThreads,
  rgbToBt601Luma,
  rgbToLetterboxNchw,
  sanitizeManifestParam,
} from "./hypergan-web.mjs";

const $ = (id) => document.getElementById(id);

const state = {
  model: null,
  worker: null,
  useWorker: false,
  reqCounter: 0,
  pending: new Map(),
  meta: null,
  conditioning: {},
  walkTimer: null,
  walkT: 0.0,
  busy: false,
};

function setStatus(text, kind = "") {
  const el = $("runtime-status");
  if (!el) return;
  el.className = `connection${kind ? ` ${kind}` : ""}`;
  el.textContent = text;
  const dot = document.createElement("i");
  el.prepend(dot);
}

function showAlert(message) {
  const el = $("alert-banner");
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.hidden = false;
  el.textContent = message;
}

function resolveManifestUrl(defaultPath) {
  const params = new URLSearchParams(window.location.search);
  return sanitizeManifestParam(params.get("manifest"), window.location.href, defaultPath || "../../manifest.json");
}

function renderOutputToCanvas(canvas, outputData, outContract) {
  const shape = Array.isArray(outContract?.shape) ? outContract.shape : [];
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  if (shape.length !== 4) {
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
    ctx.arc(Math.max(6, Math.min(w - 6, px)), Math.max(6, Math.min(h - 6, py)), 6, 0, Math.PI * 2);
    ctx.fill();
    return;
  }

  const layout = outContract.layout || "nchw";
  const adapter = outContract.adapter || "none";
  const channels = layout === "nhwc" ? Number(shape[3]) : Number(shape[1]);
  const height = layout === "nhwc" ? Number(shape[1]) : Number(shape[2]);
  const width = layout === "nhwc" ? Number(shape[2]) : Number(shape[3]);
  canvas.width = width;
  canvas.height = height;

  const img = ctx.createImageData(width, height);
  const rgba = img.data;
  const hw = width * height;
  const toByte = (v) => {
    if (adapter === "rgba_u8") return Math.max(0, Math.min(255, Math.round(v)));
    if (adapter === "rgb01" || adapter === "rgba01") return Math.max(0, Math.min(255, Math.round(v * 255)));
    return Math.max(0, Math.min(255, Math.round((Math.max(-1, Math.min(1, v)) * 0.5 + 0.5) * 255)));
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
      const d = p * 4;
      rgba[d] = r;
      rgba[d + 1] = g;
      rgba[d + 2] = b;
      rgba[d + 3] = a;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function drawGrayPreview(canvas, lumaFloat, width, height) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(width, height);
  const rgba = img.data;
  for (let i = 0; i < width * height; i += 1) {
    const v = Math.max(0, Math.min(255, Math.round((lumaFloat[i] * 0.5 + 0.5) * 255)));
    rgba[i * 4] = v;
    rgba[i * 4 + 1] = v;
    rgba[i * 4 + 2] = v;
    rgba[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function workerCall(type, payload) {
  return new Promise((resolve, reject) => {
    const id = ++state.reqCounter;
    state.pending.set(id, { resolve, reject });
    state.worker.postMessage({ id, type, payload });
  });
}

async function runSample(overrides = {}) {
  if (state.busy || (!state.model && !state.worker)) return;
  state.busy = true;
  try {
    const seed = Number.parseInt($("seed-input")?.value || "42", 10) || 0;
    const rawPart = $("particle-input")?.value?.trim();
    const particleIndex = rawPart ? Number.parseInt(rawPart, 10) : null;
    const sigmaScale = Number.parseFloat($("sigma-scale")?.value || "1.0");
    const opts = {
      seed,
      particleIndex: Number.isFinite(particleIndex) ? particleIndex : null,
      sigmaScale: Number.isFinite(sigmaScale) ? sigmaScale : 1.0,
      conditioning: state.conditioning,
      ...overrides,
    };

    const res = state.useWorker
      ? await workerCall("sample", opts)
      : await state.model.sample(opts);

    renderOutputToCanvas($("output-canvas"), res.data, state.meta.outputContract);
    $("pill-latency").textContent = `Latency: ${res.latencyMs.toFixed(1)} ms`;
    setStatus(`Ready · ${state.meta.executionProvider.toUpperCase()}`, "live");
  } catch (err) {
    showAlert(err?.message || String(err));
    setStatus("Inference error", "error");
  } finally {
    state.busy = false;
  }
}

async function runInterpolate(t) {
  if (state.busy || (!state.model && !state.worker)) return;
  state.busy = true;
  try {
    const seedA = Number.parseInt($("seed-input")?.value || "42", 10) || 0;
    const seedB = Number.parseInt($("seed-b-input")?.value || "1337", 10) || 1;
    const mode = $("interp-mode")?.value || "slerp";
    const sigmaScale = Number.parseFloat($("sigma-scale")?.value || "1.0");
    const opts = { seedA, seedB, t, mode, sigmaScale, conditioning: state.conditioning };

    const res = state.useWorker
      ? await workerCall("interpolate", opts)
      : await state.model.interpolate(opts);

    renderOutputToCanvas($("output-canvas"), res.data, state.meta.outputContract);
    $("pill-latency").textContent = `Latency: ${res.latencyMs.toFixed(1)} ms`;
  } catch (err) {
    showAlert(err?.message || String(err));
  } finally {
    state.busy = false;
  }
}

async function handleColorizationFile(file) {
  if (!file || !state.meta) return;
  const cond = state.meta.conditioner || {};
  const shape = cond.shape || [1, 1, 128, 128];
  const wantsRgb = Boolean(cond.include_preprocessor) || Number(shape[1]) === 3;
  const targetH = Number(shape[2] || 128);
  const targetW = Number(shape[3] || 128);

  const bitmap = await createImageBitmap(file);
  const srcW = bitmap.width;
  const srcH = bitmap.height;
  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = srcW;
  tmpCanvas.height = srcH;
  const ctx = tmpCanvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0);
  const imgData = ctx.getImageData(0, 0, srcW, srcH);
  bitmap.close?.();

  const opts = { alphaComposite: cond.alpha_composite || "white" };
  const luma = rgbToBt601Luma(imgData.data, srcW, srcH, targetW, targetH, opts);
  const condTensor = wantsRgb ? rgbToLetterboxNchw(imgData.data, srcW, srcH, targetW, targetH, opts) : luma;
  const inputName = cond.input_name || (wantsRgb ? "real" : "gray");
  state.conditioning = { [inputName]: condTensor };
  drawGrayPreview($("input-canvas"), luma, targetW, targetH);
  $("dropzone-label").textContent = `Loaded: ${file.name} (${srcW}×${srcH} → ${targetW}×${targetH} ${wantsRgb ? "RGB→BT.601" : "BT.601"})`;
  await runSample();
}

function wireControls(meta) {
  const enableIds = [
    "btn-generate",
    "btn-randomize",
    "btn-download",
    "btn-step-seed",
    "interp-slider",
    "btn-walk",
  ];
  for (const id of enableIds) {
    const el = $(id);
    if (el) el.disabled = false;
  }

  if (meta.prior.hasParticleTable) {
    $("particle-controls").hidden = false;
    $("particle-input").max = String(Math.max(0, meta.prior.numParticles - 1));
  }

  const condKind = meta.conditioner?.kind || "none";
  if (condKind === "colorization_luma") {
    $("panel-colorization").hidden = false;
    $("colorization-preview-wrap").hidden = false;
    const shape = meta.conditioner.shape || [1, 1, 128, 128];
    const wantsRgb = Boolean(meta.conditioner.include_preprocessor) || Number(shape[1]) === 3;
    const h = Number(shape[2] || 128);
    const w = Number(shape[3] || 128);
    const defaultGray = new Float32Array(w * h);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        defaultGray[y * w + x] = ((x + y) / Math.max(1, w + h - 2)) * 1.4 - 0.7;
      }
    }
    let initialCond = defaultGray;
    if (wantsRgb) {
      const rgb = new Float32Array(3 * w * h);
      rgb.set(defaultGray, 0);
      rgb.set(defaultGray, w * h);
      rgb.set(defaultGray, 2 * w * h);
      initialCond = rgb;
    }
    state.conditioning = { [meta.conditioner.input_name || (wantsRgb ? "real" : "gray")]: initialCond };
    drawGrayPreview($("input-canvas"), defaultGray, w, h);

    const fileInput = $("image-file");
    const dropzone = $("dropzone");
    fileInput.addEventListener("change", () => {
      if (fileInput.files?.[0]) handleColorizationFile(fileInput.files[0]);
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-active");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-active"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-active");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleColorizationFile(file);
    });
  } else if (condKind === "siglip2_text") {
    $("panel-text2img").hidden = false;
    $("btn-encode-prompt").disabled = false;
    if (meta.conditioner.remote_endpoint) {
      $("remote-endpoint-input").value = meta.conditioner.remote_endpoint;
    }
    const entries = meta.promptBankEntries || [];
    if (entries.length > 0) {
      $("prompt-bank-wrap").hidden = false;
      const select = $("prompt-bank-select");
      for (const entry of entries) {
        const opt = document.createElement("option");
        opt.value = String(entry.index);
        opt.textContent = entry.prompt;
        select.appendChild(opt);
      }
      select.addEventListener("change", async () => {
        const idx = Number.parseInt(select.value, 10);
        const promptText = entries[idx]?.prompt || "";
        $("prompt-input").value = promptText;
        await applyPrompt(promptText);
      });
      $("prompt-input").value = entries[0].prompt;
    }
    $("text-encoder-status").textContent = meta.hasTrainMean
      ? "train_mean.bin loaded: embeddings are mean-centered and L2-normalized."
      : "Embeddings are L2-normalized (no train_mean.bin centering configured).";

    const applyPrompt = async (promptText) => {
      try {
        setStatus("Encoding prompt…");
        const options = {
          remoteEndpoint: $("remote-endpoint-input").value.trim() || undefined,
          transformersUrl: $("transformers-url-input").value.trim() || undefined,
        };
        const res = state.useWorker
          ? await workerCall("encodePrompt", { prompt: promptText, options })
          : await state.model.encodePrompt(promptText, options);
        const inputName = meta.conditioner.input_name || "text";
        state.conditioning = { [inputName]: res.embedding };
        $("text-encoder-status").textContent = `Encoded via ${res.source}.`;
        showAlert("");
        await runSample();
      } catch (err) {
        showAlert(err?.message || String(err));
      }
    };
    $("btn-encode-prompt").addEventListener("click", () => applyPrompt($("prompt-input").value));
  } else if (condKind === "tensor") {
    $("panel-tensor").hidden = false;
    $("tensor-cond-input").addEventListener("change", () => {
      const nums = $("tensor-cond-input")
        .value.split(/[,\s]+/)
        .map((v) => Number.parseFloat(v))
        .filter((v) => Number.isFinite(v));
      const inputName = meta.conditioner?.inputs?.[0]?.name || "cond";
      state.conditioning = { [inputName]: Float32Array.from(nums) };
    });
  }

  $("btn-generate").addEventListener("click", () => runSample());
  $("btn-randomize").addEventListener("click", () => {
    const nextSeed = Math.floor(Math.random() * 1000000);
    $("seed-input").value = String(nextSeed);
    $("interp-seed-a").textContent = String(nextSeed);
    runSample({ seed: nextSeed });
  });
  $("btn-step-seed").addEventListener("click", () => {
    const nextSeed = (Number.parseInt($("seed-input").value || "0", 10) || 0) + 1;
    $("seed-input").value = String(nextSeed);
    $("interp-seed-a").textContent = String(nextSeed);
    runSample({ seed: nextSeed });
  });
  $("sigma-scale").addEventListener("input", () => {
    $("sigma-scale-val").textContent = Number.parseFloat($("sigma-scale").value).toFixed(2);
  });
  $("seed-input").addEventListener("change", () => {
    $("interp-seed-a").textContent = $("seed-input").value;
    runSample();
  });
  $("seed-b-input").addEventListener("change", () => {
    $("interp-seed-b").textContent = $("seed-b-input").value;
  });
  $("interp-mode").addEventListener("change", () => {
    $("interp-mode-label").textContent = $("interp-mode").value.toUpperCase();
  });
  $("interp-slider").addEventListener("input", () => {
    const t = Number.parseFloat($("interp-slider").value);
    $("interp-t-val").textContent = t.toFixed(2);
    runInterpolate(t);
  });
  $("btn-walk").addEventListener("click", () => {
    if (state.walkTimer) {
      clearInterval(state.walkTimer);
      state.walkTimer = null;
      $("btn-walk").textContent = "Play walk";
      return;
    }
    $("btn-walk").textContent = "Stop walk";
    state.walkTimer = setInterval(() => {
      state.walkT = (state.walkT + 0.04) % 1.02;
      const clamped = Math.min(1.0, state.walkT);
      $("interp-slider").value = clamped.toFixed(2);
      $("interp-t-val").textContent = clamped.toFixed(2);
      runInterpolate(clamped);
    }, 120);
  });
  $("btn-download").addEventListener("click", () => {
    const canvas = $("output-canvas");
    const link = document.createElement("a");
    link.download = `${meta.name || "hypergan"}-seed-${$("seed-input").value || "42"}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  });
}

async function boot() {
  const isolated = isCrossOriginIsolated();
  const threads = resolveWasmNumThreads();
  $("pill-isolation").textContent = isolated
    ? `Isolated · ${threads} threads`
    : "Non-isolated · 1 thread";

  let appConfig = {
    manifestUrl: "../../manifest.json",
    ortBaseUrl: "./vendor/ort/",
    ortVendored: false,
  };
  try {
    const resp = await fetch("./config.json");
    if (resp.ok) {
      appConfig = { ...appConfig, ...(await resp.json()) };
    }
  } catch {
    // Use defaults if config.json is absent.
  }

  const manifestUrl = new URL(resolveManifestUrl(appConfig.manifestUrl), window.location.href).href;
  const ortBaseUrl = new URL(appConfig.ortBaseUrl || "./vendor/ort/", window.location.href).href;

  $("diag-ort").textContent = appConfig.ortVendored
    ? "ORT Web: vendored locally under ./vendor/ort/"
    : "ORT Web: expecting local files under ./vendor/ort/ (rebuild with --ort-web-dir to vendor automatically)";

  try {
    // Use Web Worker when supported and WebGPU is not forced onto main-thread canvas; fall back to direct load seamlessly.
    const preferWorker = typeof Worker !== "undefined" && !navigator.gpu;
    if (preferWorker) {
      state.worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
      const failPendingWorkerCalls = (err) => {
        for (const [, slot] of state.pending) {
          slot.reject(err);
        }
        state.pending.clear();
        setStatus("Worker error", "error");
        showAlert(err?.message || String(err));
      };
      state.worker.addEventListener("error", (ev) => {
        const detail = ev?.message || "Web Worker failed to load or crashed";
        failPendingWorkerCalls(new Error(detail));
      });
      state.worker.addEventListener("messageerror", () => {
        failPendingWorkerCalls(new Error("Web Worker message deserialization failed"));
      });
      state.worker.addEventListener("message", (event) => {
        const { id, ok, result, error } = event.data || {};
        const slot = state.pending.get(id);
        if (!slot) return;
        state.pending.delete(id);
        if (ok) slot.resolve(result);
        else slot.reject(new Error(error));
      });
      state.useWorker = true;
      state.meta = await workerCall("load", {
        manifestUrl,
        options: { cache: "opfs", ortBaseUrl },
      });
    } else {
      state.useWorker = false;
      state.model = await HyperGANModel.load(manifestUrl, {
        cache: "opfs",
        ortBaseUrl,
      });
      state.meta = {
        name: state.model.parsed.name,
        step: state.model.parsed.step,
        precision: state.model.parsed.precision,
        opset: state.model.parsed.opset,
        batch: state.model.parsed.batch,
        executionProvider: state.model.executionProvider,
        graphCaptureEnabled: state.model.graphCaptureEnabled,
        crossOriginIsolated: state.model.crossOriginIsolated,
        wasmNumThreads: state.model.wasmNumThreads,
        shaderF16: Boolean(state.model.webgpu?.shaderF16),
        opfsCacheHits: state.model.opfsCacheHits,
        warnings: state.model.warnings,
        outputContract: state.model.outputContract,
        prior: {
          kind: state.model.prior.kind,
          codeLaw: state.model.prior.codeLaw,
          mode: state.model.prior.mode,
          zDim: state.model.prior.zDim,
          numParticles: state.model.prior.numParticles,
          sigma: state.model.prior.sigma,
          hasParticleTable: state.model.prior.hasParticleTable,
        },
        conditioner: state.model.conditioner,
        promptBankEntries: state.model.promptBank ? state.model.promptBank.entries : [],
        hasTrainMean: Boolean(state.model.trainMean),
      };
    }

    $("pill-ep").textContent = `EP: ${state.meta.executionProvider.toUpperCase()}${state.meta.graphCaptureEnabled ? " (GraphCapture)" : ""}`;
    $("pill-f16").textContent = state.meta.shaderF16 ? "shader-f16: yes" : "shader-f16: fallback";
    $("diag-cache").textContent =
      state.meta.opfsCacheHits.length > 0
        ? `OPFS cache: hit (${state.meta.opfsCacheHits.join(", ")})`
        : "OPFS cache: primed from manifest SHA-256";

    if (state.meta.warnings.length > 0) {
      const list = $("diagnostics-list");
      for (const warn of state.meta.warnings) {
        const li = document.createElement("li");
        li.textContent = `Note: ${warn}`;
        list.appendChild(li);
      }
    }

    wireControls(state.meta);
    setStatus(`Ready · ${state.meta.executionProvider.toUpperCase()}`, "live");

    // Pre-populate prompt bank embedding if available before initial render.
    if (state.meta.conditioner?.kind === "siglip2_text" && state.meta.promptBankEntries.length > 0) {
      const firstPrompt = state.meta.promptBankEntries[0].prompt;
      const enc = state.useWorker
        ? await workerCall("encodePrompt", { prompt: firstPrompt })
        : await state.model.encodePrompt(firstPrompt);
      state.conditioning = { [state.meta.conditioner.input_name || "text"]: enc.embedding };
    }

    await runSample();
  } catch (err) {
    setStatus("Setup required", "error");
    showAlert(err?.message || String(err));
  }
}

document.addEventListener("DOMContentLoaded", boot);
