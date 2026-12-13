// Auto-parameterized HyperGAN Unreal Engine NNE Runtime Implementation (UE 5.5 - 5.8).
// Artifact: {{MODEL_NAME_C}} | Precision: {{PRECISION}} | Opset: {{OPSET}} | Batch: {{BATCH}}

#include "HyperGANGenerator.h"

#include "Math/Float16.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

UHyperGANGenerator::FPcg32::FPcg32(uint64 InitState, uint64 InitSeq)
{
	State = 0ULL;
	Inc = (InitSeq << 1ULL) | 1ULL;
	NextU32();
	State += InitState;
	NextU32();
}

uint32 UHyperGANGenerator::FPcg32::NextU32()
{
	const uint64 OldState = State;
	State = OldState * 6364136223846793005ULL + Inc;
	const uint32 XorShifted = static_cast<uint32>(((OldState >> 18ULL) ^ OldState) >> 27ULL);
	const uint32 Rot = static_cast<uint32>(OldState >> 59ULL);
	return (XorShifted >> Rot) | (XorShifted << ((~Rot + 1u) & 31u));
}

int32 UHyperGANGenerator::FPcg32::NextInt(int32 Bound)
{
	if (Bound <= 1)
	{
		return 0;
	}
	const uint32 UBound = static_cast<uint32>(Bound);
	const uint32 Threshold = static_cast<uint32>((0x100000000ULL - UBound) % UBound);
	for (;;)
	{
		const uint32 R = NextU32();
		if (R >= Threshold)
		{
			return static_cast<int32>(R % UBound);
		}
	}
}

float UHyperGANGenerator::FPcg32::NextFloat()
{
	return (static_cast<float>(NextU32()) + 1.0f) / 4294967296.0f;
}

float UHyperGANGenerator::FPcg32::NextGaussian()
{
	if (bHasSpare)
	{
		bHasSpare = false;
		return Spare;
	}
	const float U1 = FMath::Max(1e-7f, NextFloat());
	const float U2 = NextFloat();
	const float Mag = FMath::Sqrt(-2.0f * FMath::Loge(U1));
	const float Theta = 2.0f * PI * U2;
	Spare = Mag * FMath::Sin(Theta);
	bHasSpare = true;
	return Mag * FMath::Cos(Theta);
}

UHyperGANGenerator::UHyperGANGenerator()
{
	PrimaryComponentTick.bCanEverTick = false;
	// Prefer NNERuntimeTRT (TensorRT-RTX) and NNERuntimeORT over NNERuntimeRDG for full Opset-20 / Transformer / MoE op support.
	PreferredRuntimes = {
		TEXT("NNERuntimeTRT"),
		TEXT("NNERuntimeORTDml"),
		TEXT("NNERuntimeORTCpu")
	};
	PriorBinContentPath = FString(PriorBinRelPath);
}

void UHyperGANGenerator::BeginPlay()
{
	Super::BeginPlay();
	InitializeRuntime();
}

void UHyperGANGenerator::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	GpuModelInstance.Reset();
	CpuModelInstance.Reset();
	PriorCenters.Reset();
	Super::EndPlay(EndPlayReason);
}

bool UHyperGANGenerator::InitializeRuntime()
{
	if (!ModelData)
	{
		UE_LOG(LogTemp, Error, TEXT("[HyperGAN] ModelData (%s) is not assigned."), PrimaryOnnxRelPath);
		return false;
	}

	// Load FP16 prior.bin when sidecar/both mode is active.
	if (!bUsesInlinePrior && NumParticles > 0 && !PriorBinContentPath.IsEmpty())
	{
		const FString FullPriorPath = FPaths::Combine(FPaths::ProjectContentDir(), PriorBinContentPath);
		LoadPriorBin(FullPriorPath);
	}

	// Try preferred GPU runtimes first (NNERuntimeTRT [TensorRT-RTX], NNERuntimeORTDml), then NNERuntimeORTCpu.
	for (const FString& RuntimeName : PreferredRuntimes)
	{
		if (TWeakInterfacePtr<INNERuntimeGPU> GpuRuntime = UE::NNE::GetRuntime<INNERuntimeGPU>(RuntimeName); GpuRuntime.IsValid())
		{
			if (GpuRuntime->CanCreateModelGPU(ModelData) == INNERuntimeGPU::ECanCreateModelGPUStatus::Ok)
			{
				TSharedPtr<UE::NNE::IModelGPU> Model = GpuRuntime->CreateModelGPU(ModelData);
				if (Model.IsValid())
				{
					GpuModelInstance = Model->CreateModelInstanceGPU();
					if (GpuModelInstance.IsValid())
					{
						ActiveRuntimeName = RuntimeName;
						UE_LOG(LogTemp, Log, TEXT("[HyperGAN] Initialized GPU runtime '%s' for '%s'."), *RuntimeName, ModelName);
						return true;
					}
				}
			}
		}

		if (TWeakInterfacePtr<INNERuntimeCPU> CpuRuntime = UE::NNE::GetRuntime<INNERuntimeCPU>(RuntimeName); CpuRuntime.IsValid())
		{
			if (CpuRuntime->CanCreateModelCPU(ModelData) == INNERuntimeCPU::ECanCreateModelCPUStatus::Ok)
			{
				TSharedPtr<UE::NNE::IModelCPU> Model = CpuRuntime->CreateModelCPU(ModelData);
				if (Model.IsValid())
				{
					CpuModelInstance = Model->CreateModelInstanceCPU();
					if (CpuModelInstance.IsValid())
					{
						ActiveRuntimeName = RuntimeName;
						UE_LOG(LogTemp, Log, TEXT("[HyperGAN] Initialized CPU runtime '%s' for '%s'."), *RuntimeName, ModelName);
						return true;
					}
				}
			}
		}
	}

	UE_LOG(
		LogTemp,
		Error,
		TEXT("[HyperGAN] No compatible NNE runtime found for '%s'. Enable NNERuntimeORT or NNERuntimeTRT (avoid NNERuntimeRDG for Opset-20 Transformer/MoE graphs)."),
		ModelName);
	return false;
}

bool UHyperGANGenerator::LoadPriorBin(const FString& AbsolutePath)
{
	TArray<uint8> RawBytes;
	if (!FFileHelper::LoadFileToArray(RawBytes, *AbsolutePath))
	{
		UE_LOG(LogTemp, Warning, TEXT("[HyperGAN] Could not read FP16 prior file '%s'; using Gaussian fallback."), *AbsolutePath);
		return false;
	}
	const int32 ExpectedElements = NumParticles * LatentDim;
	if (RawBytes.Num() < ExpectedElements * static_cast<int32>(sizeof(uint16)))
	{
		UE_LOG(LogTemp, Warning, TEXT("[HyperGAN] prior.bin truncated (%d bytes < %d expected)."), RawBytes.Num(), ExpectedElements * 2);
		return false;
	}

	PriorCenters.SetNumUninitialized(ExpectedElements);
	const uint16* RawHalf = reinterpret_cast<const uint16*>(RawBytes.GetData());
	for (int32 i = 0; i < ExpectedElements; ++i)
	{
		FFloat16 HalfVal;
		HalfVal.Encoded = RawHalf[i];
		PriorCenters[i] = HalfVal.GetFloat();
	}
	return true;
}

TArray<float> UHyperGANGenerator::SampleLatent(uint64 Seed, float SigmaScale, int32 ParticleOverride) const
{
	FPcg32 Rng(Seed);
	TArray<float> Z;
	Z.SetNumUninitialized(LatentDim);

	const bool bUseParticles =
		(PriorCenters.Num() == NumParticles * LatentDim) &&
		(NumParticles > 0) &&
		(FCString::Strcmp(PriorCodeLaw, TEXT("fresh_gaussian")) != 0) &&
		(FCString::Strcmp(PriorKind, TEXT("gaussian")) != 0);

	if (bUseParticles)
	{
		const int32 Idx = (ParticleOverride >= 0)
			? (ParticleOverride % NumParticles)
			: Rng.NextInt(NumParticles);
		const int32 Offset = Idx * LatentDim;
		const float EffSigma = PriorSigma * SigmaScale;
		for (int32 d = 0; d < LatentDim; ++d)
		{
			Z[d] = PriorCenters[Offset + d] + EffSigma * Rng.NextGaussian();
		}
		return Z;
	}

	const float Std = PriorInitStd * SigmaScale;
	for (int32 d = 0; d < LatentDim; ++d)
	{
		Z[d] = Std * Rng.NextGaussian();
	}
	return Z;
}

TArray<float> UHyperGANGenerator::SlerpLatent(const TArray<float>& A, const TArray<float>& B, float Alpha)
{
	const int32 N = FMath::Min(A.Num(), B.Num());
	const float T = FMath::Clamp(Alpha, 0.0f, 1.0f);
	TArray<float> Out;
	Out.SetNumUninitialized(N);

	double NormA = 0.0, NormB = 0.0, Dot = 0.0;
	for (int32 i = 0; i < N; ++i)
	{
		NormA += static_cast<double>(A[i]) * A[i];
		NormB += static_cast<double>(B[i]) * B[i];
		Dot += static_cast<double>(A[i]) * B[i];
	}
	NormA = FMath::Sqrt(NormA);
	NormB = FMath::Sqrt(NormB);
	if (NormA < 1e-8 || NormB < 1e-8)
	{
		for (int32 i = 0; i < N; ++i) Out[i] = FMath::Lerp(A[i], B[i], T);
		return Out;
	}
	const double CosTheta = FMath::Clamp(Dot / (NormA * NormB), -1.0, 1.0);
	if (FMath::Abs(CosTheta) > 0.9995)
	{
		for (int32 i = 0; i < N; ++i) Out[i] = FMath::Lerp(A[i], B[i], T);
		return Out;
	}
	const double Theta = FMath::Acos(CosTheta);
	const double SinTheta = FMath::Sin(Theta);
	const double WA = FMath::Sin((1.0 - T) * Theta) / SinTheta;
	const double WB = FMath::Sin(T * Theta) / SinTheta;
	const double TargetNorm = (1.0 - T) * NormA + T * NormB;
	for (int32 i = 0; i < N; ++i)
	{
		Out[i] = static_cast<float>((WA * (A[i] / NormA) + WB * (B[i] / NormB)) * TargetNorm);
	}
	return Out;
}

TArray<uint32> UHyperGANGenerator::GetConditionerShape()
{
	return {{CONDITIONER_SHAPE_EXPR}};
}

bool UHyperGANGenerator::RunSample(uint64 Seed, TArray<float>& OutTensor, const TArray<float>* OptionalConditioning, float SigmaScale)
{
	if (!GpuModelInstance.IsValid() && !CpuModelInstance.IsValid())
	{
		if (!InitializeRuntime())
		{
			return false;
		}
	}

	TArray<float> LatentBuf;
	TArray<int32> InlineIdxBuf;
	TArray<float> InlineEpsBuf;
	TArray<UE::NNE::FTensorShape> InputShapes;
	TArray<UE::NNE::FTensorBindingCPU> InputBindings;

	if (bUsesInlinePrior)
	{
		FPcg32 Rng(Seed);
		InlineIdxBuf = { Rng.NextInt(FMath::Max(1, NumParticles)) };
		InlineEpsBuf.SetNumUninitialized(LatentDim);
		for (int32 d = 0; d < LatentDim; ++d) InlineEpsBuf[d] = Rng.NextGaussian() * SigmaScale;

		InputShapes.Add(UE::NNE::FTensorShape::Make({ 1u }));
		InputShapes.Add(UE::NNE::FTensorShape::Make({ 1u, static_cast<uint32>(LatentDim) }));
		InputBindings.Add({ InlineIdxBuf.GetData(), static_cast<uint64>(InlineIdxBuf.Num() * sizeof(int32)) });
		InputBindings.Add({ InlineEpsBuf.GetData(), static_cast<uint64>(InlineEpsBuf.Num() * sizeof(float)) });
	}
	else
	{
		LatentBuf = SampleLatent(Seed, SigmaScale);
		InputShapes.Add(UE::NNE::FTensorShape::Make({ 1u, static_cast<uint32>(LatentDim) }));
		InputBindings.Add({ LatentBuf.GetData(), static_cast<uint64>(LatentBuf.Num() * sizeof(float)) });
	}

	if (OptionalConditioning && OptionalConditioning->Num() > 0)
	{
		TArray<uint32> CondDims = GetConditionerShape();
		if (CondDims.Num() == 0)
		{
			CondDims = { 1u, static_cast<uint32>(OptionalConditioning->Num()) };
		}
		InputShapes.Add(UE::NNE::FTensorShape::Make(CondDims));
		InputBindings.Add({
			const_cast<float*>(OptionalConditioning->GetData()),
			static_cast<uint64>(OptionalConditioning->Num() * sizeof(float))
		});
	}

	const int32 OutCount = bIsImageOutput ? (OutputChannels * OutputHeight * OutputWidth) : OutputChannels;
	const bool bIsOutputU8 = (FCString::Strcmp(OutputAdapter, TEXT("rgba_u8")) == 0);

	TArray<uint8> OutU8Buf;
	TArray<UE::NNE::FTensorBindingCPU> OutputBindings;
	if (bIsOutputU8)
	{
		OutU8Buf.SetNumZeroed(OutCount);
		OutputBindings.Add({ OutU8Buf.GetData(), static_cast<uint64>(OutU8Buf.Num() * sizeof(uint8)) });
	}
	else
	{
		OutTensor.SetNumZeroed(OutCount);
		OutputBindings.Add({ OutTensor.GetData(), static_cast<uint64>(OutTensor.Num() * sizeof(float)) });
	}

	bool bRunOk = false;
	if (GpuModelInstance.IsValid())
	{
		if (GpuModelInstance->SetInputTensorShapes(InputShapes) != UE::NNE::IModelInstanceRunSync::ESetInputTensorShapesStatus::Ok)
		{
			return false;
		}
		bRunOk = (GpuModelInstance->RunSync(InputBindings, OutputBindings) == UE::NNE::IModelInstanceRunSync::ERunSyncStatus::Ok);
	}
	else
	{
		if (CpuModelInstance->SetInputTensorShapes(InputShapes) != UE::NNE::IModelInstanceRunSync::ESetInputTensorShapesStatus::Ok)
		{
			return false;
		}
		bRunOk = (CpuModelInstance->RunSync(InputBindings, OutputBindings) == UE::NNE::IModelInstanceRunSync::ERunSyncStatus::Ok);
	}

	if (bRunOk && bIsOutputU8)
	{
		OutTensor.SetNumUninitialized(OutCount);
		for (int32 i = 0; i < OutCount; ++i)
		{
			OutTensor[i] = static_cast<float>(OutU8Buf[i]);
		}
	}
	return bRunOk;
}

void UHyperGANGenerator::ConvertOutputToBGRA8(const TArray<float>& OutputTensor, TArray<uint8>& OutBGRA8)
{
	if (!bIsImageOutput)
	{
		return;
	}
	const int32 HW = OutputWidth * OutputHeight;
	OutBGRA8.SetNumUninitialized(HW * 4);
	const bool bIsNHWC = (FCString::Strcmp(OutputLayout, TEXT("nhwc")) == 0);
	const bool bIsU8 = (FCString::Strcmp(OutputAdapter, TEXT("rgba_u8")) == 0);
	const bool bIs01 = (FCString::Strcmp(OutputAdapter, TEXT("rgb01")) == 0 || FCString::Strcmp(OutputAdapter, TEXT("rgba01")) == 0);

	auto ToByte = [bIsU8, bIs01](float V) -> uint8
	{
		if (bIsU8) return static_cast<uint8>(FMath::Clamp(FMath::RoundToInt(V), 0, 255));
		if (bIs01) return static_cast<uint8>(FMath::Clamp(FMath::RoundToInt(V * 255.0f), 0, 255));
		return static_cast<uint8>(FMath::Clamp(FMath::RoundToInt((FMath::Clamp(V, -1.0f, 1.0f) * 0.5f + 0.5f) * 255.0f), 0, 255));
	};

	for (int32 p = 0; p < HW; ++p)
	{
		float R, G, B, A = 1.0f;
		if (bIsNHWC)
		{
			const int32 Base = p * OutputChannels;
			R = OutputTensor[Base];
			G = OutputChannels >= 2 ? OutputTensor[Base + 1] : R;
			B = OutputChannels >= 3 ? OutputTensor[Base + 2] : R;
			if (OutputChannels >= 4) A = OutputTensor[Base + 3];
		}
		else
		{
			R = OutputTensor[p];
			G = OutputChannels >= 2 ? OutputTensor[HW + p] : R;
			B = OutputChannels >= 3 ? OutputTensor[2 * HW + p] : R;
			if (OutputChannels >= 4) A = OutputTensor[3 * HW + p];
		}
		OutBGRA8[p * 4 + 0] = ToByte(B);
		OutBGRA8[p * 4 + 1] = ToByte(G);
		OutBGRA8[p * 4 + 2] = ToByte(R);
		OutBGRA8[p * 4 + 3] = OutputChannels >= 4 ? ToByte(A) : 255;
	}
}
