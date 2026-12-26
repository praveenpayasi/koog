package ai.koog.prompt.executor.clients.gemininano

import ai.koog.agents.core.tools.ToolDescriptor
import ai.koog.prompt.Prompt
import ai.koog.prompt.dsl.ModerationResult
import ai.koog.prompt.executor.clients.LLMClient
import ai.koog.prompt.executor.clients.LLMClientException
import ai.koog.prompt.llm.LLMCapability
import ai.koog.prompt.llm.LLMProvider
import ai.koog.prompt.llm.LLModel
import ai.koog.prompt.message.LLMChoice
import ai.koog.prompt.message.Message
import ai.koog.prompt.streaming.StreamFrame
import ai.koog.prompt.streaming.buildStreamFrameFlow
import ai.koog.prompt.streaming.requireEndFrame
import ai.koog.utils.time.KoogClock
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.ModelConfig
import com.google.mlkit.genai.prompt.generationConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.flow
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.time.ExperimentalTime

/**
 * Configuration for [GeminiNanoLLMClient].
 *
 * @property defaultModel The [LLModel] used by [GeminiNanoLLMClient.checkAvailability],
 *   [GeminiNanoLLMClient.download] and [GeminiNanoLLMClient.warmup] when no model is passed.
 *   Defaults to [GeminiNanoLLModels.Full].
 * @property clock Clock instance used for response timestamp metadata.
 */
public data class GeminiNanoClientConfig(
    val defaultModel: LLModel = GeminiNanoLLModels.Full,
    @OptIn(ExperimentalTime::class)
    val clock: KoogClock = KoogClock.System,
)

/**
 * [LLMClient] that runs Gemini Nano on-device through Android AICore, using the
 * [ML Kit GenAI Prompt API](https://developers.google.com/ml-kit/genai/prompt/android).
 *
 * No model file is bundled or managed by the app: AICore owns the model, so before running inference
 * check [checkAvailability] and, if needed, trigger [download].
 *
 * Supported: text prompts (system, user and assistant history), streaming, multiple choices
 * (up to 8 candidates), temperature, max output tokens, and `topK`, `topP`, `seed`, `enableThinking`
 * passed via [ai.koog.prompt.params.LLMParams.additionalProperties] (see [GeminiNanoParamKeys]).
 *
 * Not supported yet: tools, attachments, structured output ([ai.koog.prompt.params.LLMParams.schema])
 * and moderation. Inference is only allowed while the app is in the foreground and is subject to a
 * per-app quota enforced by AICore.
 *
 * Errors reported by ML Kit (e.g. `BUSY`, `NOT_AVAILABLE`, `BACKGROUND_USE_BLOCKED`) are rethrown as
 * [LLMClientException] with the original [GenAiException] as the cause.
 *
 * @param config Client configuration.
 */
public class GeminiNanoLLMClient internal constructor(
    private val config: GeminiNanoClientConfig,
    private val modelFactory: (ModelConfig) -> GeminiNanoModel,
) : LLMClient() {

    /**
     * Creates a client backed by ML Kit's `Generation.getClient`.
     *
     * @param config Client configuration.
     */
    public constructor(config: GeminiNanoClientConfig = GeminiNanoClientConfig()) : this(
        config = config,
        modelFactory = { modelConfig ->
            MlKitGeminiNanoModel(Generation.getClient(generationConfig { this.modelConfig = modelConfig }))
        },
    )

    private val nanoModels = ConcurrentHashMap<String, GeminiNanoModel>()

    private val closed = AtomicBoolean(false)

    @OptIn(ExperimentalTime::class)
    private val clock: KoogClock get() = config.clock

    /**
     * Returns whether [model] can be used on this device right now.
     *
     * [GeminiNanoAvailability.Unavailable] may be temporary (e.g. right after boot, before AICore fetched its
     * configuration), so callers should fall back gracefully and check again later.
     *
     * @throws LLMClientException if AICore reports an error.
     */
    public suspend fun checkAvailability(model: LLModel = config.defaultModel): GeminiNanoAvailability {
        val nano = modelFor(model)
        return GeminiNanoAvailability.fromFeatureStatus(wrapErrors { nano.checkStatus() })
    }

    /**
     * Returns a cold flow that starts (or resumes) the download of [model] by AICore when collected,
     * and reports its progress.
     *
     * Only needed when [checkAvailability] returns [GeminiNanoAvailability.Downloadable] or
     * [GeminiNanoAvailability.Downloading].
     *
     * The flow throws [LLMClientException] (with ML Kit's [GenAiException] as the cause) if the download fails.
     * ML Kit can emit [GeminiNanoDownloadStatus.Completed] even when the model stays unavailable, so call
     * [checkAvailability] after the flow completes.
     */
    public fun download(model: LLModel = config.defaultModel): Flow<GeminiNanoDownloadStatus> = flow {
        modelFor(model).download()
            .catch { throw it.toClientException() }
            .collect { status -> emit(status.toGeminiNanoDownloadStatus()) }
    }

    /**
     * Loads [model] into memory ahead of the first request to reduce first-token latency.
     *
     * @throws LLMClientException if AICore reports an error.
     */
    public suspend fun warmup(model: LLModel = config.defaultModel) {
        val nano = modelFor(model)
        wrapErrors { nano.warmup() }
    }

    /**
     * Runs [prompt] on [model] and returns the first generated candidate.
     *
     * @throws IllegalArgumentException if [model] is not a Gemini Nano model, [tools] are passed,
     *   or the prompt/params are invalid for ML Kit.
     * @throws UnsupportedOperationException if the prompt uses features this client does not support.
     * @throws LLMClientException if generation fails.
     */
    override suspend fun execute(
        prompt: Prompt,
        model: LLModel,
        tools: List<ToolDescriptor>
    ): Message.Assistant {
        validate(model, tools)
        val request = prompt.toGenerateContentRequest(numberOfChoices = null)
        val nano = modelFor(model)
        val response = wrapErrors { nano.generateContent(request) }
        return response.toAssistantMessages(clock, model).firstOrNull()
            ?: throw LLMClientException(clientName, "Empty candidates in Gemini Nano response")
    }

    /**
     * Runs [prompt] on [model] and returns one [Message.Assistant] per candidate.
     *
     * The number of candidates is taken from [ai.koog.prompt.params.LLMParams.numberOfChoices] (1–8);
     * ML Kit may return fewer because duplicate candidates are removed.
     */
    override suspend fun executeMultipleChoices(
        prompt: Prompt,
        model: LLModel,
        tools: List<ToolDescriptor>
    ): LLMChoice {
        validate(model, tools)
        require(model.supports(LLMCapability.MultipleChoices)) {
            "Model ${model.id} does not support multiple choices"
        }
        val request = prompt.toGenerateContentRequest()
        val nano = modelFor(model)
        val response = wrapErrors { nano.generateContent(request) }
        return response.toAssistantMessages(clock, model).ifEmpty {
            throw LLMClientException(clientName, "Empty candidates in Gemini Nano response")
        }
    }

    /**
     * Streams the response for [prompt] from [model].
     *
     * Emits reasoning deltas (when thinking is enabled), text deltas and a final [StreamFrame.End]
     * carrying the finish reason and token usage reported by ML Kit. If ML Kit completes the stream without
     * reporting a finish reason, the flow fails with [ai.koog.prompt.streaming.IncompleteStreamException].
     */
    override fun executeStreaming(
        prompt: Prompt,
        model: LLModel,
        tools: List<ToolDescriptor>
    ): Flow<StreamFrame> = buildStreamFrameFlow {
        validate(model, tools)
        val request = prompt.toGenerateContentRequest(numberOfChoices = null)
        val nano = modelFor(model)

        var finishReason: Int? = null
        var usage: GeminiNanoUsage? = null
        nano.generateContentStream(request)
            .catch { throw it.toClientException() }
            .collect { chunk ->
                chunk.thoughts.forEach { thought ->
                    if (thought.isNotEmpty()) emitReasoningDelta(text = thought)
                }
                chunk.candidates.firstOrNull()?.let { candidate ->
                    if (candidate.text.isNotEmpty()) emitTextDelta(candidate.text)
                    candidate.finishReason?.let { finishReason = it }
                }
                chunk.usage?.let { usage = it }
            }
        finishReason?.let { emitEnd(it.toFinishReason(), usage.toResponseMetaInfo(clock, model)) }
    }.requireEndFrame()

    /**
     * Not supported — content moderation is unavailable for Gemini Nano.
     *
     * @throws UnsupportedOperationException always.
     */
    override suspend fun moderate(prompt: Prompt, model: LLModel): ModerationResult {
        throw UnsupportedOperationException("Moderation is not supported by Gemini Nano client")
    }

    /** Returns the built-in Gemini Nano model definitions, with any overrides registered via [GeminiNanoLLModels.addCustomModel]. */
    override suspend fun models(): List<LLModel> = GeminiNanoLLModels.models

    /** Returns [GeminiNanoLLMProvider] as the provider for all models served by this client. */
    override fun llmProvider(): LLMProvider = GeminiNanoLLMProvider

    /**
     * Releases all ML Kit model instances created by this client. The client cannot be used afterwards;
     * calling [close] again has no effect.
     */
    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        var failure: Exception? = null
        nanoModels.keys.toList().forEach { key ->
            try {
                nanoModels.remove(key)?.close()
            } catch (e: Exception) {
                val first = failure
                if (first == null) failure = e else first.addSuppressed(e)
            }
        }
        failure?.let { throw it }
    }

    private fun validate(model: LLModel, tools: List<ToolDescriptor>) {
        require(model.provider == GeminiNanoLLMProvider) {
            "Model ${model.id} is not a Gemini Nano model (provider: ${model.provider.id})"
        }
        require(model.supports(LLMCapability.Completion)) {
            "Model ${model.id} does not support chat completions"
        }
        require(tools.isEmpty()) { "Tools are not supported by Gemini Nano client" }
    }

    private fun modelFor(model: LLModel): GeminiNanoModel {
        check(!closed.get()) { "GeminiNanoLLMClient is closed" }
        val modelConfig = model.toModelConfig()
        val nano = nanoModels.computeIfAbsent(model.id) { wrapErrors { modelFactory(modelConfig) } }
        // close() may have taken its snapshot before this insert; release the model so it does not leak.
        if (closed.get()) {
            nanoModels.remove(model.id)?.close()
            throw IllegalStateException("GeminiNanoLLMClient is closed")
        }
        return nano
    }

    private fun DownloadStatus.toGeminiNanoDownloadStatus(): GeminiNanoDownloadStatus = when (this) {
        is DownloadStatus.DownloadStarted -> GeminiNanoDownloadStatus.Started(bytesToDownload)
        is DownloadStatus.DownloadProgress -> GeminiNanoDownloadStatus.Progress(totalBytesDownloaded)
        is DownloadStatus.DownloadCompleted -> GeminiNanoDownloadStatus.Completed
        is DownloadStatus.DownloadFailed -> throw e.toClientException()
    }

    private inline fun <T> wrapErrors(block: () -> T): T = try {
        block()
    } catch (e: CancellationException) {
        throw e
    } catch (e: LLMClientException) {
        throw e
    } catch (e: Exception) {
        throw e.toClientException()
    }

    private fun Throwable.toClientException(): Throwable = when (this) {
        is CancellationException, is LLMClientException -> this
        is GenAiException -> LLMClientException(
            clientName = clientName,
            message = "Gemini Nano request failed with ML Kit error code $errorCode: $message",
            cause = this,
        )
        is Exception -> LLMClientException(clientName = clientName, message = message, cause = this)
        else -> this
    }
}
