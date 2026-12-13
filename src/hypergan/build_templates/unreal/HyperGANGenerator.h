// Auto-parameterized HyperGAN Unreal Engine NNE Runtime Kit (UE 5.5 - 5.8, ONNX Opset {{OPSET}}).
// Artifact: {{MODEL_NAME_C}} | Precision: {{PRECISION}} | Batch: {{BATCH}}
//
// Runtime recommendation:
//   Use NNERuntimeORT (NNERuntimeORTDml / NNERuntimeORTCpu) or NNERuntimeTRT (TensorRT-RTX).
//   Caveat: NNERuntimeRDG has limited ONNX Opset-20 / Transformer / Attention / MoE op coverage
//   and is NOT recommended as the default backend for HyperGAN Transformer/MoE generators.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNERuntimeGPU.h"
#include "HyperGANGenerator.generated.h"

UCLASS(ClassGroup=(HyperGAN), meta=(BlueprintSpawnableComponent))
class UHyperGANGenerator : public UActorComponent
{
	GENERATED_BODY()

public:
	// Schema-parameterized artifact contract
	static constexpr const TCHAR* ModelName = TEXT("{{MODEL_NAME_C}}");
	static constexpr const TCHAR* PrimaryOnnxRelPath = TEXT("{{PRIMARY_ONNX}}");
	static constexpr const TCHAR* PriorBinRelPath = TEXT("{{PRIOR_BIN}}");
	static constexpr const TCHAR* PriorMode = TEXT("{{PRIOR_MODE}}");
	static constexpr const TCHAR* PriorKind = TEXT("{{PRIOR_KIND}}");
	static constexpr const TCHAR* PriorCodeLaw = TEXT("{{PRIOR_CODE_LAW}}");
	static constexpr bool bUsesInlinePrior = {{USES_INLINE_PRIOR}};
	static constexpr int32 LatentDim = {{Z_DIM}};
	static constexpr int32 NumParticles = {{NUM_PARTICLES}};
	static constexpr float PriorSigma = {{PRIOR_SIGMA}}f;
	static constexpr float PriorInitStd = {{PRIOR_INIT_STD}}f;

	static constexpr const TCHAR* LatentInputName = TEXT("{{LATENT_INPUT_NAME}}");
	static constexpr const TCHAR* OutputTensorName = TEXT("{{OUTPUT_NAME}}");
	static constexpr const TCHAR* OutputLayout = TEXT("{{OUTPUT_LAYOUT}}");
	static constexpr const TCHAR* OutputAdapter = TEXT("{{OUTPUT_ADAPTER}}");
	static constexpr bool bIsImageOutput = {{IS_IMAGE}};
	static constexpr int32 OutputChannels = {{OUT_CHANNELS}};
	static constexpr int32 OutputHeight = {{OUT_HEIGHT}};
	static constexpr int32 OutputWidth = {{OUT_WIDTH}};

	static constexpr const TCHAR* ConditionerKind = TEXT("{{CONDITIONER_KIND}}");
	static constexpr const TCHAR* ConditionerInputName = TEXT("{{CONDITIONER_INPUT_NAME}}");

	/** Schema-parameterized concrete static:1 conditioning shape (e.g. {1, 1, 128, 128} or {1, 768}). */
	static TArray<uint32> GetConditionerShape();

	UHyperGANGenerator();

	/** Imported ONNX model asset (models/generator.onnx). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="HyperGAN")
	TObjectPtr<UNNEModelData> ModelData = nullptr;

	/** Preferred NNE runtime order. Prefer NNERuntimeTRT (TensorRT-RTX) or NNERuntimeORT over NNERuntimeRDG. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="HyperGAN")
	TArray<FString> PreferredRuntimes;

	/** Path relative to ProjectContentDir() for raw little-endian FP16 prior/prior.bin. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="HyperGAN")
	FString PriorBinContentPath;

	/** Initialize NNE model instance and load FP16 prior.bin sidecar if used. */
	UFUNCTION(BlueprintCallable, Category="HyperGAN")
	bool InitializeRuntime();

	/** Load little-endian IEEE-754 FP16 prior.bin centers into float32 memory. */
	UFUNCTION(BlueprintCallable, Category="HyperGAN")
	bool LoadPriorBin(const FString& AbsolutePath);

	/** Deterministically sample a latent vector using PCG32 + Box-Muller + FP16 prior.bin. */
	TArray<float> SampleLatent(uint64 Seed, float SigmaScale = 1.0f, int32 ParticleOverride = -1) const;

	/** Spherical linear interpolation (SLERP) between two equal-length latent vectors. */
	static TArray<float> SlerpLatent(const TArray<float>& A, const TArray<float>& B, float Alpha);

	/** Execute one synchronous inference pass (call from a background task or game thread). */
	bool RunSample(uint64 Seed, TArray<float>& OutTensor, const TArray<float>* OptionalConditioning = nullptr, float SigmaScale = 1.0f);

	/** Convert output float buffer (NCHW/NHWC, [-1,1] / [0,1] / u8) to BGRA8 pixels for UTexture2D upload. */
	static void ConvertOutputToBGRA8(const TArray<float>& OutputTensor, TArray<uint8>& OutBGRA8);

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
	struct FPcg32
	{
		uint64 State = 0ULL;
		uint64 Inc = 0ULL;
		bool bHasSpare = false;
		float Spare = 0.0f;

		explicit FPcg32(uint64 InitState, uint64 InitSeq = 54ULL);
		uint32 NextU32();
		int32 NextInt(int32 Bound);
		float NextFloat();
		float NextGaussian();
	};

	TSharedPtr<UE::NNE::IModelInstanceCPU> CpuModelInstance;
	TSharedPtr<UE::NNE::IModelInstanceGPU> GpuModelInstance;
	FString ActiveRuntimeName;
	TArray<float> PriorCenters;
};
