// Auto-parameterized HyperGAN Godot 4 (.NET / C#) ONNX Runtime Runner.
// Add NuGet package: Microsoft.ML.OnnxRuntime (or Microsoft.ML.OnnxRuntime.DirectML / .Gpu).
// Artifact: {{MODEL_NAME_C}} | Precision: {{PRECISION}} | Opset: {{OPSET}} | Batch: {{BATCH}}

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Godot;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

public partial class HyperGANGenerator : Node
{
    public const string ModelName = "{{MODEL_NAME_C}}";
    public const string PrimaryOnnxRel = "{{PRIMARY_ONNX}}";
    public const string PriorBinRel = "{{PRIOR_BIN}}";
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

    [Export] public string ModelResourcePath { get; set; } = "res://{{PRIMARY_ONNX}}";
    [Export] public string PriorBinResourcePath { get; set; } = "{{PRIOR_BIN_RES_PATH}}";
    [Export] public bool PreferGpuProvider { get; set; } = true;

    private InferenceSession _session;
    private float[] _priorCenters;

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
            float u1 = MathF.Max(1e-7f, NextFloat());
            float u2 = NextFloat();
            float mag = MathF.Sqrt(-2.0f * MathF.Log(u1));
            float theta = 2.0f * MathF.PI * u2;
            _spare = mag * MathF.Sin(theta);
            _hasSpare = true;
            return mag * MathF.Cos(theta);
        }
    }

    public override void _Ready()
    {
        Initialize();
    }

    public void Initialize()
    {
        if (_session != null) return;
        string modelPath = ProjectSettings.GlobalizePath(ModelResourcePath);
        if (!File.Exists(modelPath))
        {
            GD.PushError($"[HyperGAN] ONNX model not found at '{modelPath}'.");
            return;
        }

        var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        };
        if (PreferGpuProvider)
        {
            try { opts.AppendExecutionProvider_DML(0); } catch { /* DirectML unavailable */ }
            try { opts.AppendExecutionProvider_CUDA(0); } catch { /* CUDA unavailable */ }
        }
        opts.AppendExecutionProvider_CPU(0);
        _session = new InferenceSession(modelPath, opts);
        LoadPriorBinIfNeeded();
    }

    private void LoadPriorBinIfNeeded()
    {
        if (UsesInlinePrior || PriorCodeLaw == "fresh_gaussian" || PriorKind == "gaussian" || NumParticles <= 0 || string.IsNullOrEmpty(PriorBinResourcePath))
        {
            return;
        }
        string priorPath = ProjectSettings.GlobalizePath(PriorBinResourcePath);
        if (!File.Exists(priorPath)) return;
        byte[] raw = File.ReadAllBytes(priorPath);
        int count = NumParticles * LatentDim;
        if (raw.Length < count * 2) return;
        _priorCenters = new float[count];
        for (int i = 0; i < count; i++)
        {
            ushort bits = (ushort)(raw[i * 2] | (raw[i * 2 + 1] << 8));
            _priorCenters[i] = (float)BitConverter.UInt16BitsToHalf(bits);
        }
    }

    public float[] SampleLatent(ulong seed, float sigmaScale = 1.0f, int particleOverride = -1)
    {
        var rng = new Pcg32(seed);
        var z = new float[LatentDim];
        if (_priorCenters != null && NumParticles > 0 && PriorCodeLaw != "fresh_gaussian" && PriorKind != "gaussian")
        {
            int idx = particleOverride >= 0
                ? ((particleOverride % NumParticles) + NumParticles) % NumParticles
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

    public float[] RunSample(long seed, float[] conditioning = null, float sigmaScale = 1.0f)
    {
        if (_session == null) Initialize();
        if (_session == null) return Array.Empty<float>();

        var inputs = new List<NamedOnnxValue>();
        if (UsesInlinePrior)
        {
            var rng = new Pcg32((ulong)seed);
            int idx = rng.NextInt(Math.Max(1, NumParticles));
            var eps = new float[LatentDim];
            for (int d = 0; d < LatentDim; d++) eps[d] = rng.NextGaussian() * sigmaScale;
            inputs.Add(NamedOnnxValue.CreateFromTensor("particle_idx", new DenseTensor<int>(new[] { idx }, new[] { 1 })));
            inputs.Add(NamedOnnxValue.CreateFromTensor("eps", new DenseTensor<float>(eps, new[] { 1, LatentDim })));
        }
        else
        {
            float[] z = SampleLatent((ulong)seed, sigmaScale);
            inputs.Add(NamedOnnxValue.CreateFromTensor(LatentInputName, new DenseTensor<float>(z, new[] { 1, LatentDim })));
        }

        if (conditioning != null && conditioning.Length > 0 && !string.IsNullOrEmpty(ConditionerInputName))
        {
            int[] condDims = _session.InputMetadata.TryGetValue(ConditionerInputName, out var meta)
                ? meta.Dimensions.Select(d => d > 0 ? d : 1).ToArray()
                : new[] { 1, conditioning.Length };
            inputs.Add(NamedOnnxValue.CreateFromTensor(ConditionerInputName, new DenseTensor<float>(conditioning, condDims)));
        }

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
        var outVal = results.FirstOrDefault(r => r.Name == OutputTensorName) ?? results.First();
        if (OutputAdapter == "rgba_u8")
        {
            return outVal.AsEnumerable<byte>().Select(b => (float)b).ToArray();
        }
        return outVal.AsEnumerable<float>().ToArray();
    }

    public override void _ExitTree()
    {
        _session?.Dispose();
        _session = null;
    }
}
