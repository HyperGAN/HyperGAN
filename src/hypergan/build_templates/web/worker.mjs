/**
 * HyperGAN Web Worker (worker.mjs)
 *
 * Offloads ONNX Runtime inference (WebGPU / WASM) off the browser UI thread.
 * Respects runtime crossOriginIsolated guard via HyperGANModel.
 */

import { HyperGANModel } from "./hypergan-web.mjs";

let model = null;

function toTransferable(data) {
  if (!data || !ArrayBuffer.isView(data)) {
    return { data, transfer: [] };
  }
  const copy = new data.constructor(data);
  return { data: copy, transfer: [copy.buffer] };
}

self.addEventListener("message", async (event) => {
  const { id, type, payload = {} } = event.data || {};
  try {
    if (type === "load") {
      if (model) {
        await model.dispose();
        model = null;
      }
      model = await HyperGANModel.load(payload.manifestUrl, payload.options || {});
      self.postMessage({
        id,
        ok: true,
        result: {
          name: model.parsed.name,
          step: model.parsed.step,
          precision: model.parsed.precision,
          opset: model.parsed.opset,
          batch: model.parsed.batch,
          executionProvider: model.executionProvider,
          graphCaptureEnabled: model.graphCaptureEnabled,
          crossOriginIsolated: model.crossOriginIsolated,
          wasmNumThreads: model.wasmNumThreads,
          shaderF16: Boolean(model.webgpu?.shaderF16),
          opfsCacheHits: model.opfsCacheHits,
          warnings: model.warnings,
          outputContract: model.outputContract,
          prior: {
            kind: model.prior.kind,
            codeLaw: model.prior.codeLaw,
            mode: model.prior.mode,
            zDim: model.prior.zDim,
            numParticles: model.prior.numParticles,
            sigma: model.prior.sigma,
            hasParticleTable: model.prior.hasParticleTable,
          },
          conditioner: model.conditioner,
          promptBankEntries: model.promptBank ? model.promptBank.entries : [],
          hasTrainMean: Boolean(model.trainMean),
        },
      });
      return;
    }

    if (!model) {
      throw new Error("Model is not loaded yet");
    }

    if (type === "sample") {
      const res = await model.sample(payload);
      const { data, transfer } = toTransferable(res.data);
      self.postMessage(
        {
          id,
          ok: true,
          result: {
            data,
            dims: res.dims,
            latencyMs: res.latencyMs,
            seed: res.seed,
            particleIndex: res.particleIndex,
          },
        },
        transfer
      );
      return;
    }

    if (type === "interpolate") {
      const res = await model.interpolate(payload);
      const { data, transfer } = toTransferable(res.data);
      self.postMessage(
        {
          id,
          ok: true,
          result: {
            data,
            dims: res.dims,
            latencyMs: res.latencyMs,
            t: res.t,
            mode: res.mode,
            particleIndex: res.particleIndex,
          },
        },
        transfer
      );
      return;
    }

    if (type === "encodePrompt") {
      const res = await model.encodePrompt(payload.prompt, payload.options || {});
      const { data, transfer } = toTransferable(res.embedding);
      self.postMessage(
        {
          id,
          ok: true,
          result: {
            embedding: data,
            source: res.source,
          },
        },
        transfer
      );
      return;
    }

    if (type === "dispose") {
      await model.dispose();
      model = null;
      self.postMessage({ id, ok: true, result: { disposed: true } });
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err?.message || String(err),
    });
  }
});
