package ai.koog.prompt.executor.clients.gemininano

import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.GenerateContentResponse
import com.google.mlkit.genai.prompt.GenerativeModel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

/**
 * Minimal view of an ML Kit [GenerativeModel] used by [GeminiNanoLLMClient].
 *
 * Keeps the client decoupled from ML Kit's response classes (which cannot be constructed outside ML Kit),
 * so request/response handling can be unit-tested on the JVM with a fake implementation.
 */
internal interface GeminiNanoModel : AutoCloseable {
    suspend fun checkStatus(): Int

    fun download(): Flow<DownloadStatus>

    suspend fun warmup()

    suspend fun generateContent(request: GenerateContentRequest): GeminiNanoResponse

    fun generateContentStream(request: GenerateContentRequest): Flow<GeminiNanoResponse>
}

/** Provider-neutral snapshot of an ML Kit [GenerateContentResponse] (or a single streamed chunk of it). */
internal data class GeminiNanoResponse(
    val candidates: List<GeminiNanoCandidate>,
    val thoughts: List<String> = emptyList(),
    val usage: GeminiNanoUsage? = null,
)

/** A single generated candidate; [finishReason] holds ML Kit's `Candidate.FinishReason` value, if any. */
internal data class GeminiNanoCandidate(
    val text: String,
    val finishReason: Int? = null,
)

/** Token usage reported by ML Kit's `UsageMetadata`. */
internal data class GeminiNanoUsage(
    val promptTokenCount: Int,
    val candidatesTokenCount: Int,
    val totalTokenCount: Int,
)

/** [GeminiNanoModel] backed by a real ML Kit [GenerativeModel] that talks to Android AICore. */
internal class MlKitGeminiNanoModel(private val delegate: GenerativeModel) : GeminiNanoModel {
    override suspend fun checkStatus(): Int = delegate.checkStatus()

    override fun download(): Flow<DownloadStatus> = delegate.download()

    override suspend fun warmup() = delegate.warmup()

    override suspend fun generateContent(request: GenerateContentRequest): GeminiNanoResponse =
        delegate.generateContent(request).toGeminiNanoResponse()

    override fun generateContentStream(request: GenerateContentRequest): Flow<GeminiNanoResponse> =
        delegate.generateContentStream(request).map { it.toGeminiNanoResponse() }

    override fun close() = delegate.close()
}

private fun GenerateContentResponse.toGeminiNanoResponse(): GeminiNanoResponse = GeminiNanoResponse(
    candidates = candidates.map { GeminiNanoCandidate(text = it.text, finishReason = it.finishReason) },
    thoughts = thoughtProcess.map { it.text },
    usage = usageMetadata?.let {
        GeminiNanoUsage(
            promptTokenCount = it.promptTokenCount,
            candidatesTokenCount = it.candidatesTokenCount,
            totalTokenCount = it.totalTokenCount,
        )
    },
)
