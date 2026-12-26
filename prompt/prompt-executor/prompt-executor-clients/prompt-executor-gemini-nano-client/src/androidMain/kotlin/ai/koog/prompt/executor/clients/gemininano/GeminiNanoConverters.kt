package ai.koog.prompt.executor.clients.gemininano

import ai.koog.prompt.Prompt
import ai.koog.prompt.llm.LLModel
import ai.koog.prompt.message.Message
import ai.koog.prompt.message.MessagePart
import ai.koog.prompt.message.ResponseMetaInfo
import ai.koog.prompt.params.LLMParams
import ai.koog.utils.time.KoogClock
import com.google.mlkit.genai.prompt.Candidate
import com.google.mlkit.genai.prompt.Content
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.SystemInstruction
import com.google.mlkit.genai.prompt.TextPart
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonPrimitive
import kotlin.time.ExperimentalTime

/**
 * Keys of [LLMParams.additionalProperties] that [GeminiNanoLLMClient] forwards to ML Kit's `GenerateContentRequest`.
 *
 * `topK`, `topP` and `seed` use the same keys as the LiteRT client so params can be shared between on-device clients.
 * Out-of-range values are rejected by ML Kit with an [IllegalArgumentException].
 */
public object GeminiNanoParamKeys {
    /** Number of highest-probability tokens to sample from; JSON integer greater than 0. */
    public const val TOP_K: String = "topK"

    /** Cumulative probability threshold for nucleus sampling; JSON number in `0.0..1.0`. */
    public const val TOP_P: String = "topP"

    /** Random seed for reproducible sampling; non-negative JSON integer. */
    public const val SEED: String = "seed"

    /** Whether the model should produce reasoning ("thinking") before answering; JSON boolean. */
    public const val ENABLE_THINKING: String = "enableThinking"
}

private data class PendingContent(val role: Int, val texts: MutableList<String>)

/**
 * Converts a Koog [Prompt] into an ML Kit [GenerateContentRequest].
 *
 * - All [Message.System] messages are joined into a single ML Kit `SystemInstruction`.
 * - [Message.User] and [Message.Assistant] text parts become `USER` / `MODEL` contents;
 *   consecutive messages with the same role are merged into one content.
 * - Assistant [MessagePart.Reasoning] parts are dropped (they are model output, not context).
 *
 * @param numberOfChoices Overrides [LLMParams.numberOfChoices] when set (used by multiple-choice execution).
 * @throws UnsupportedOperationException if the prompt contains attachments, tool calls or tool results,
 *   or requests structured output via [LLMParams.schema].
 * @throws IllegalArgumentException if the prompt has no user/assistant text or a parameter is out of the range
 *   accepted by ML Kit.
 */
internal fun Prompt.toGenerateContentRequest(numberOfChoices: Int? = params.numberOfChoices): GenerateContentRequest {
    if (params.schema != null) {
        throw UnsupportedOperationException("Structured output (LLMParams.schema) is not supported by Gemini Nano client")
    }

    val systemTexts = mutableListOf<String>()
    val contents = mutableListOf<PendingContent>()

    fun append(role: Int, text: String) {
        val last = contents.lastOrNull()
        if (last != null && last.role == role) {
            last.texts += text
        } else {
            contents += PendingContent(role, mutableListOf(text))
        }
    }

    messages.forEach { message ->
        when (message) {
            is Message.System -> message.parts.mapTo(systemTexts) { it.text }

            is Message.User -> message.parts.forEach { part ->
                when (part) {
                    is MessagePart.Text -> append(Content.Role.USER, part.text)
                    is MessagePart.Attachment -> unsupported("Attachments")
                    is MessagePart.Tool.Result -> unsupported("Tool results")
                }
            }

            is Message.Assistant -> message.parts.forEach { part ->
                when (part) {
                    is MessagePart.Text -> append(Content.Role.MODEL, part.text)
                    is MessagePart.Reasoning -> Unit
                    is MessagePart.Attachment -> unsupported("Attachments")
                    is MessagePart.Tool.Call -> unsupported("Tool calls")
                }
            }
        }
    }

    require(contents.isNotEmpty()) { "Prompt must contain at least one user or assistant text message" }

    val mlKitContents = contents.map { pending ->
        Content.Builder().apply {
            role = pending.role
            pending.texts.forEach { addPart(TextPart(it)) }
        }.build()
    }

    val properties = params.additionalProperties
    return GenerateContentRequest.Builder(mlKitContents).apply {
        if (systemTexts.isNotEmpty()) {
            systemInstruction = SystemInstruction(systemTexts.joinToString("\n"))
        }
        temperature = params.temperature?.toFloat()
        maxOutputTokens = params.maxTokens
        candidateCount = numberOfChoices
        topK = properties.readParam(GeminiNanoParamKeys.TOP_K, "an Int") { it.int }
        topP = properties.readParam(GeminiNanoParamKeys.TOP_P, "a number") { it.double.toFloat() }
        seed = properties.readParam(GeminiNanoParamKeys.SEED, "an Int") { it.int }
        properties.readParam(GeminiNanoParamKeys.ENABLE_THINKING, "a Boolean") { it.boolean }
            ?.let { enableThinking = it }
    }.build()
}

private inline fun <T> Map<String, JsonElement>?.readParam(key: String, expected: String, read: (JsonPrimitive) -> T): T? {
    val element = this?.get(key) ?: return null
    if (element is JsonNull) return null
    return try {
        read(element.jsonPrimitive)
    } catch (e: RuntimeException) {
        // kotlinx.serialization reports type mismatches as IllegalArgumentException or IllegalStateException
        throw IllegalArgumentException("additionalProperties['$key'] must be $expected, but was $element", e)
    }
}

private fun unsupported(what: String): Nothing =
    throw UnsupportedOperationException("$what are not supported by Gemini Nano client")

/** Maps ML Kit's `Candidate.FinishReason` value to Koog's finish reason string. */
internal fun Int?.toFinishReason(): String? = when (this) {
    null -> null
    Candidate.FinishReason.STOP -> "STOP"
    Candidate.FinishReason.MAX_TOKENS -> "MAX_TOKENS"
    Candidate.FinishReason.OTHER -> "OTHER"
    else -> "UNKNOWN($this)"
}

@OptIn(ExperimentalTime::class)
internal fun GeminiNanoUsage?.toResponseMetaInfo(clock: KoogClock, model: LLModel): ResponseMetaInfo =
    ResponseMetaInfo.create(
        clock = clock,
        totalTokensCount = this?.totalTokenCount,
        inputTokensCount = this?.promptTokenCount,
        outputTokensCount = this?.candidatesTokenCount,
        modelId = model.id,
    )

/**
 * Converts a complete (non-streaming) [GeminiNanoResponse] into one [Message.Assistant] per candidate.
 *
 * When thinking is enabled, the thought for candidate `i` (if present) is emitted as a [MessagePart.Reasoning]
 * part before the candidate's text.
 */
@OptIn(ExperimentalTime::class)
internal fun GeminiNanoResponse.toAssistantMessages(clock: KoogClock, model: LLModel): List<Message.Assistant> {
    val metaInfo = usage.toResponseMetaInfo(clock, model)
    return candidates.mapIndexed { index, candidate ->
        val parts = buildList<MessagePart.ResponsePart> {
            thoughts.getOrNull(index)?.takeIf { it.isNotEmpty() }?.let { add(MessagePart.Reasoning(it)) }
            add(MessagePart.Text(candidate.text))
        }
        Message.Assistant(
            parts = parts,
            metaInfo = metaInfo,
            finishReason = candidate.finishReason.toFinishReason(),
        )
    }
}
