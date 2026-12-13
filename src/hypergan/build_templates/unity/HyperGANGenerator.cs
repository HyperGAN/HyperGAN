// Auto-parameterized HyperGAN Unity Inference Engine runtime kit.
// Requires Unity package: com.unity.ai.inference >= 2.6.0 (Unity 6 / 2023.2+).
// Artifact: {{MODEL_NAME_C}} | Precision: {{PRECISION}} | Opset: {{OPSET}} | Batch: {{BATCH}}

using System;
using System.Collections;
using System.IO;
using Unity.InferenceEngine;
using UnityEngine;

namespace HyperGAN.Runtime
{
    public sealed class HyperGANGenerator : MonoBehaviour
    {
        // Schema-parameterized artifact contract
        public const string ModelName = "{{MODEL_NAME_C}}";
        public const string PrimaryOnnxPath = "{{PRIMARY_ONNX}}";
        public const string PriorBinPath = "{{PRIOR_BIN}}";
        public const string PriorMode = "{{PRIOR_MODE}}";
        public const string PriorKind = "{{PRIOR_KIND}}";
        public const string PriorCodeLaw = "{{PRIOR_CODE_LAW}}";
        public const bool UsesInlinePrior = {{USES_INLINE_PRIOR}};
        public const int LatentDim = {{Z_DIM}};
        public const int NumParticles = {{NUM_PARTICLES}};
        public const float PriorSigma = {{PRIOR_SIGMA}}f;
        public const float PriorInitStd = {{PRIOR_INIT_STD}}f;

        public const string LatentInputName = "{{LATENT_INPUT_NAME}}";
        public const string OutputTensorName = "{{OUTPUT_NAME}}";
        public const string OutputLayout = "{{OUTPUT_LAYOUT}}";
        public const string OutputAdapter = "{{OUTPUT_ADAPTER}}";
        public const bool IsImageOutput = {{IS_IMAGE}};
        public const int OutputChannels = {{OUT_CHANNELS}};
        public const int OutputHeight = {{OUT_HEIGHT}};
        public const int OutputWidth = {{OUT_WIDTH}};

        public const string ConditionerKind = "{{CONDITIONER_KIND}}";
        public const string ConditionerInputName = "{{CONDITIONER_INPUT_NAME}}";

        [Header("Artifact Assets")]
        [Tooltip("Import models/generator.onnx as a Unity ModelAsset.")]
        public ModelAsset modelAsset;

        [Tooltip("Optional prior/prior.bin TextAsset or bytes loaded from StreamingAssets when PriorMode is sidecar/both.")]
        public TextAsset priorBinAsset;

        [Tooltip("Optional HyperGANBlit.compute shader for zero-copy [-1, 1] NCHW/NHWC -> RenderTexture conversion.")]
        public ComputeShader blitShader;

        [Header("Execution")]
        public BackendType backend = BackendType.GPUCompute;
        [Min(1)]
        public int layersPerFrameBudget = 16;
        public uint seed = 42;
        [Range(0f, 2f)]
        public float sigmaScale = 1.0f;

        [Header("Output")]
        public RenderTexture targetTexture;

        private Model _runtimeModel;
        private Worker _worker;
        private float[] _priorCenters;
        private ComputeBuffer _stagingBuffer;
        private bool _isRunning;

        private struct Pcg32
        {
            private ulong _state;
            private readonly ulong _inc;
            private bool _hasSpare;
            private float _spare;

            public Pcg32(ulong initState, ulong initSeq = 54UL)
            {
                _state = 0UL;
                _inc = (initSeq << 1) | 1UL;
                _hasSpare = false;
                _spare = 0f;
                NextUInt();
                _state += initState;
                NextUInt();
            }

            public uint NextUInt()
            {
                ulong oldState = _state;
                _state = oldState * 6364136223846793005UL + _inc;
                uint xorshifted = (uint)(((oldState >> 18) ^ oldState) >> 27);
                int rot = (int)(oldState >> 59);
                return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
            }

            public int NextInt(int bound)
            {
                if (bound <= 1) return 0;
                uint uBound = (uint)bound;
                uint threshold = (uint)((0x100000000UL - uBound) % uBound);
                while (true)
                {
                    uint r = NextUInt();
                    if (r >= threshold) return (int)(r % uBound);
                }
            }

            public float NextFloat() => (NextUInt() + 1.0f) / 4294967296.0f;

            public float NextGaussian()
            {
                if (_hasSpare)
                {
                    _hasSpare = false;
                    return _spare;
                }
                float u1 = Mathf.Max(1e-7f, NextFloat());
                float u2 = NextFloat();
                float mag = Mathf.Sqrt(-2.0f * Mathf.Log(u1));
                float theta = 2.0f * Mathf.PI * u2;
                _spare = mag * Mathf.Sin(theta);
                _hasSpare = true;
                return mag * Mathf.Cos(theta);
            }
        }

        private void Awake()
        {
            Initialize();
        }

        public void Initialize()
        {
            if (_worker != null) return;
            if (modelAsset == null)
            {
                Debug.LogError($"[HyperGAN] Assign {PrimaryOnnxPath} to modelAsset before initializing.");
                return;
            }
            _runtimeModel = ModelLoader.Load(modelAsset);
            _worker = new Worker(_runtimeModel, backend);
            LoadPriorCentersIfNeeded();
            EnsureTargetTexture();
        }

        private void LoadPriorCentersIfNeeded()
        {
            if (UsesInlinePrior || PriorCodeLaw == "fresh_gaussian" || PriorKind == "gaussian" || NumParticles <= 0)
            {
                return;
            }
            byte[] raw = null;
            if (priorBinAsset != null)
            {
                raw = priorBinAsset.bytes;
            }
            else if (!string.IsNullOrEmpty(PriorBinPath))
            {
                string streamingPath = Path.Combine(Application.streamingAssetsPath, PriorBinPath);
                if (File.Exists(streamingPath))
                {
                    raw = File.ReadAllBytes(streamingPath);
                }
            }
            if (raw == null || raw.Length < NumParticles * LatentDim * 2)
            {
                Debug.LogWarning($"[HyperGAN] prior.bin not found or truncated; falling back to Gaussian N(0, {PriorInitStd}^2 I).");
                return;
            }
            int count = NumParticles * LatentDim;
            _priorCenters = new float[count];
            for (int i = 0; i < count; i++)
            {
                ushort h = (ushort)(raw[i * 2] | (raw[i * 2 + 1] << 8));
                _priorCenters[i] = Mathf.HalfToFloat(h);
            }
        }

        private void EnsureTargetTexture()
        {
            if (!IsImageOutput) return;
            if (targetTexture == null)
            {
                targetTexture = new RenderTexture(OutputWidth, OutputHeight, 0, RenderTextureFormat.ARGBFloat)
                {
                    enableRandomWrite = true,
                    filterMode = FilterMode.Point
                };
                targetTexture.Create();
            }
            else if (!targetTexture.enableRandomWrite && blitShader != null)
            {
                targetTexture.Release();
                targetTexture.enableRandomWrite = true;
                targetTexture.Create();
            }
        }

        /// <summary>
        /// Deterministically sample a latent vector from the baked FP16 prior.bin table (or fresh Gaussian).
        /// </summary>
        public float[] SampleLatent(uint sampleSeed, int? particleOverride = null)
        {
            var rng = new Pcg32(sampleSeed);
            var z = new float[LatentDim];
            if (_priorCenters != null && NumParticles > 0 && PriorCodeLaw != "fresh_gaussian" && PriorKind != "gaussian")
            {
                int idx = particleOverride.HasValue
                    ? ((particleOverride.Value % NumParticles) + NumParticles) % NumParticles
                    : rng.NextInt(NumParticles);
                int offset = idx * LatentDim;
                float effSigma = PriorSigma * sigmaScale;
                for (int d = 0; d < LatentDim; d++)
                {
                    z[d] = _priorCenters[offset + d] + effSigma * rng.NextGaussian();
                }
                return z;
            }
            float std = PriorInitStd * sigmaScale;
            for (int d = 0; d < LatentDim; d++)
            {
                z[d] = std * rng.NextGaussian();
            }
            return z;
        }

        /// <summary>
        /// Spherical linear interpolation (SLERP) between two equal-length latent vectors.
        /// </summary>
        public static float[] Slerp(float[] a, float[] b, float t)
        {
            float alpha = Mathf.Clamp01(t);
            var result = new float[a.Length];
            double normA = 0.0, normB = 0.0, dot = 0.0;
            for (int i = 0; i < a.Length; i++)
            {
                normA += a[i] * (double)a[i];
                normB += b[i] * (double)b[i];
                dot += a[i] * (double)b[i];
            }
            normA = Math.Sqrt(normA);
            normB = Math.Sqrt(normB);
            if (normA < 1e-8 || normB < 1e-8)
            {
                for (int i = 0; i < a.Length; i++) result[i] = Mathf.Lerp(a[i], b[i], alpha);
                return result;
            }
            double cosTheta = Math.Clamp(dot / (normA * normB), -1.0, 1.0);
            if (Math.Abs(cosTheta) > 0.9995)
            {
                for (int i = 0; i < a.Length; i++) result[i] = Mathf.Lerp(a[i], b[i], alpha);
                return result;
            }
            double theta = Math.Acos(cosTheta);
            double sinTheta = Math.Sin(theta);
            double wA = Math.Sin((1.0 - alpha) * theta) / sinTheta;
            double wB = Math.Sin(alpha * theta) / sinTheta;
            double targetNorm = (1.0 - alpha) * normA + alpha * normB;
            for (int i = 0; i < a.Length; i++)
            {
                result[i] = (float)((wA * (a[i] / normA) + wB * (b[i] / normB)) * targetNorm);
            }
            return result;
        }

        /// <summary>
        /// Frame-budgeted inference coroutine using Worker.ScheduleIterable() to avoid frame hitches.
        /// </summary>
        public IEnumerator GenerateCoroutine(uint sampleSeed, Tensor<float> conditioningTensor = null)
        {
            if (_worker == null) Initialize();
            if (_worker == null || _isRunning) yield break;
            _isRunning = true;

            Tensor<float> latentTensor = null;
            Tensor<int> idxTensor = null;
            Tensor<float> epsTensor = null;
            try
            {
                BindInputs(sampleSeed, conditioningTensor, out latentTensor, out idxTensor, out epsTensor);
                IEnumerator schedule = _worker.ScheduleIterable();
                int step = 0;
                while (schedule.MoveNext())
                {
                    if (++step >= layersPerFrameBudget)
                    {
                        step = 0;
                        yield return null;
                    }
                }
                PresentOutput();
            }
            finally
            {
                latentTensor?.Dispose();
                idxTensor?.Dispose();
                epsTensor?.Dispose();
                _isRunning = false;
            }
        }

        /// <summary>
        /// Synchronous single-frame inference helper.
        /// </summary>
        public void GenerateImmediate(uint sampleSeed, Tensor<float> conditioningTensor = null)
        {
            if (_worker == null) Initialize();
            if (_worker == null) return;

            Tensor<float> latentTensor = null;
            Tensor<int> idxTensor = null;
            Tensor<float> epsTensor = null;
            try
            {
                BindInputs(sampleSeed, conditioningTensor, out latentTensor, out idxTensor, out epsTensor);
                _worker.Schedule();
                PresentOutput();
            }
            finally
            {
                latentTensor?.Dispose();
                idxTensor?.Dispose();
                epsTensor?.Dispose();
            }
        }

        private void BindInputs(
            uint sampleSeed,
            Tensor<float> conditioningTensor,
            out Tensor<float> latentTensor,
            out Tensor<int> idxTensor,
            out Tensor<float> epsTensor)
        {
            latentTensor = null;
            idxTensor = null;
            epsTensor = null;

            if (UsesInlinePrior)
            {
                var rng = new Pcg32(sampleSeed);
                int idx = rng.NextInt(Mathf.Max(1, NumParticles));
                var eps = new float[LatentDim];
                for (int d = 0; d < LatentDim; d++) eps[d] = rng.NextGaussian() * sigmaScale;
                idxTensor = new Tensor<int>(new TensorShape(1), new[] { idx });
                epsTensor = new Tensor<float>(new TensorShape(1, LatentDim), eps);
                _worker.SetInput("particle_idx", idxTensor);
                _worker.SetInput("eps", epsTensor);
            }
            else
            {
                float[] z = SampleLatent(sampleSeed);
                latentTensor = new Tensor<float>(new TensorShape(1, LatentDim), z);
                _worker.SetInput(LatentInputName, latentTensor);
            }

            if (conditioningTensor != null && !string.IsNullOrEmpty(ConditionerInputName))
            {
                _worker.SetInput(ConditionerInputName, conditioningTensor);
            }
        }

        private void DispatchBlitFloatBuffer(float[] hostData)
        {
            int count = hostData.Length;
            if (_stagingBuffer == null || _stagingBuffer.count != count)
            {
                _stagingBuffer?.Release();
                _stagingBuffer = new ComputeBuffer(count, sizeof(float));
            }
            _stagingBuffer.SetData(hostData);

            int kernel = blitShader.FindKernel("BlitOutput");
            blitShader.SetInt("_Width", OutputWidth);
            blitShader.SetInt("_Height", OutputHeight);
            blitShader.SetInt("_Channels", OutputChannels);
            blitShader.SetInt("_Layout", OutputLayout == "nhwc" ? 1 : 0);
            blitShader.SetInt("_Adapter", OutputAdapter == "rgba_u8" ? 2 : (OutputAdapter == "none" ? 0 : 1));
            blitShader.SetBuffer(kernel, "_SrcBuffer", _stagingBuffer);
            blitShader.SetTexture(kernel, "_DstTexture", targetTexture);
            blitShader.Dispatch(kernel, Mathf.CeilToInt(OutputWidth / 8f), Mathf.CeilToInt(OutputHeight / 8f), 1);
        }

        private void PresentOutput()
        {
            if (!IsImageOutput || targetTexture == null) return;
            Tensor rawOutput = _worker.PeekOutput(OutputTensorName);
            if (rawOutput == null) return;

            var layoutTransform = new TextureTransform()
                .SetTensorLayout(OutputLayout == "nhwc" ? TensorLayout.NHWC : TensorLayout.NCHW);

            // Handle integer/uint8 outputs emitted by --output-adapter rgba_u8 (Tensor<int> in Unity Inference Engine).
            if (OutputAdapter == "rgba_u8" && rawOutput is Tensor<int> intTensor)
            {
                int[] rawInts = intTensor.DownloadToArray();
                var hostData = new float[rawInts.Length];
                for (int i = 0; i < rawInts.Length; i++) hostData[i] = rawInts[i];
                if (blitShader != null)
                {
                    DispatchBlitFloatBuffer(hostData);
                }
                else
                {
                    var normalized = new float[rawInts.Length];
                    for (int i = 0; i < rawInts.Length; i++) normalized[i] = Mathf.Clamp01(rawInts[i] / 255f);
                    using var floatTensor = new Tensor<float>(intTensor.shape, normalized);
                    TextureConverter.RenderToTexture(floatTensor, targetTexture, layoutTransform);
                }
                return;
            }

            var outputTensor = rawOutput as Tensor<float>;
            if (outputTensor == null) return;

            // Fast zero-copy path when the model emits [0, 1] via --output-adapter rgb01|rgba01 (NCHW or NHWC).
            if (OutputAdapter == "rgb01" || OutputAdapter == "rgba01")
            {
                TextureConverter.RenderToTexture(outputTensor, targetTexture, layoutTransform);
                return;
            }

            // Custom HLSL compute blit for [-1, 1] NCHW/NHWC outputs.
            if (blitShader != null)
            {
                DispatchBlitFloatBuffer(outputTensor.DownloadToArray());
            }
            else
            {
                TextureConverter.RenderToTexture(outputTensor, targetTexture, layoutTransform);
            }
        }

        private void OnDestroy()
        {
            _stagingBuffer?.Release();
            _stagingBuffer = null;
            _worker?.Dispose();
            _worker = null;
        }
    }
}
