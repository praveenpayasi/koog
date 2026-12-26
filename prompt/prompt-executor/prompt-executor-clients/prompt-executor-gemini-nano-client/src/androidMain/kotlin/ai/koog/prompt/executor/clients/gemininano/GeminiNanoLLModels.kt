package ai.koog.prompt.executor.clients.gemininano

import ai.koog.prompt.executor.clients.LLModelDefinitions
import ai.koog.prompt.llm.LLMCapability
import ai.koog.prompt.llm.LLMProvider
import ai.koog.prompt.llm.LLModel
import com.google.mlkit.genai.prompt.ModelConfig
import com.google.mlkit.genai.prompt.ModelPreference
import com.google.mlkit.genai.prompt.ModelReleaseStage
import java.util.concurrent.ConcurrentHashMap

/** LLM provider identifier for on-device Gemini Nano inference via Android AICore (ML Kit GenAI Prompt API). */
public data object GeminiNanoLLMProvider : LLMProvider("android-gemini-nano", "Gemini Nano")

/**
 * Catalog of Gemini Nano [LLModel] definitions served by Android AICore through the ML Kit GenAI Prompt API.
 *
 * Gemini Nano is not a downloadable model file: AICore picks the concrete model that is installed on the device.
 * Each definition maps to an ML Kit `ModelConfig` (model preference + release stage) instead of a model file.
 *
 * The context window is shared between input and output tokens and is typically about 4,000 tokens; the exact
 * per-device limit is reported by ML Kit's `GenerativeModel.getTokenLimit()`.
 */
public object GeminiNanoLLModels : LLModelDefinitions {
    private const val CONTEXT_LENGTH: Long = 4_000

    private val nanoCapabilities: List<LLMCapability> = listOf(
        LLMCapability.Completion,
        LLMCapability.Temperature,
        LLMCapability.MultipleChoices,
    )

    /** Stable Gemini Nano model optimized for the fullest capabilities (ML Kit's default model config). */
    public val Full: LLModel = LLModel(
        provider = GeminiNanoLLMProvider,
        id = "gemini-nano-full",
        capabilities = nanoCapabilities,
        contextLength = CONTEXT_LENGTH,
    )

    /** Stable Gemini Nano model optimized for lower latency. */
    public val Fast: LLModel = LLModel(
        provider = GeminiNanoLLMProvider,
        id = "gemini-nano-fast",
        capabilities = nanoCapabilities,
        contextLength = CONTEXT_LENGTH,
    )

    /** Preview-stage Gemini Nano model optimized for the fullest capabilities. Availability depends on the device. */
    public val FullPreview: LLModel = LLModel(
        provider = GeminiNanoLLMProvider,
        id = "gemini-nano-full-preview",
        capabilities = nanoCapabilities,
        contextLength = CONTEXT_LENGTH,
    )

    /** Preview-stage Gemini Nano model optimized for lower latency. Availability depends on the device. */
    public val FastPreview: LLModel = LLModel(
        provider = GeminiNanoLLMProvider,
        id = "gemini-nano-fast-preview",
        capabilities = nanoCapabilities,
        contextLength = CONTEXT_LENGTH,
    )

    private val supportedModels: List<LLModel> = listOf(Full, Fast, FullPreview, FastPreview)

    private val overrides = ConcurrentHashMap<String, LLModel>()

    /** The built-in definitions, each replaced by its override registered via [addCustomModel], if any. */
    override val models: List<LLModel>
        get() = supportedModels.map { overrides[it.id] ?: it }

    /**
     * Overrides the built-in definition that has the same id as [model], e.g. to change its capabilities or
     * context length. Registering another model with the same id replaces the previous override.
     *
     * Because AICore selects the concrete model, [model] must reuse the id of a built-in definition
     * (`gemini-nano-full`, `gemini-nano-fast`, `gemini-nano-full-preview` or `gemini-nano-fast-preview`).
     *
     * @throws IllegalArgumentException if the provider is not [GeminiNanoLLMProvider] or the id is unknown.
     */
    override fun addCustomModel(model: LLModel) {
        require(model.provider == GeminiNanoLLMProvider) { "Model provider must be Gemini Nano" }
        require(model.id in modelConfigSpecs) {
            "Unknown Gemini Nano model id '${model.id}'. Supported ids: ${modelConfigSpecs.keys.joinToString()}"
        }
        overrides[model.id] = model
    }
}

private data class ModelConfigSpec(val preference: Int, val releaseStage: Int)

private val modelConfigSpecs: Map<String, ModelConfigSpec> = mapOf(
    GeminiNanoLLModels.Full.id to ModelConfigSpec(ModelPreference.FULL, ModelReleaseStage.STABLE),
    GeminiNanoLLModels.Fast.id to ModelConfigSpec(ModelPreference.FAST, ModelReleaseStage.STABLE),
    GeminiNanoLLModels.FullPreview.id to ModelConfigSpec(ModelPreference.FULL, ModelReleaseStage.PREVIEW),
    GeminiNanoLLModels.FastPreview.id to ModelConfigSpec(ModelPreference.FAST, ModelReleaseStage.PREVIEW),
)

/**
 * Maps a Gemini Nano [LLModel] to the ML Kit [ModelConfig] that selects the matching on-device model.
 *
 * @throws IllegalArgumentException if the model does not belong to [GeminiNanoLLMProvider] or its id is unknown.
 */
internal fun LLModel.toModelConfig(): ModelConfig {
    require(provider == GeminiNanoLLMProvider) {
        "Model $id is not a Gemini Nano model (provider: ${provider.id})"
    }
    val spec = requireNotNull(modelConfigSpecs[id]) {
        "Unknown Gemini Nano model id '$id'. Supported ids: ${modelConfigSpecs.keys.joinToString()}"
    }
    return ModelConfig.builder().apply {
        preference = spec.preference
        releaseStage = spec.releaseStage
    }.build()
}
