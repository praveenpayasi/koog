package ai.koog.prompt.executor.clients.gemininano

import ai.koog.prompt.dsl.prompt
import ai.koog.prompt.message.AttachmentContent
import ai.koog.prompt.message.AttachmentSource
import ai.koog.prompt.message.Message
import ai.koog.prompt.message.MessagePart
import ai.koog.prompt.message.RequestMetaInfo
import ai.koog.prompt.message.ResponseMetaInfo
import ai.koog.prompt.params.LLMParams
import ai.koog.utils.time.KoogClock
import com.google.mlkit.genai.prompt.Candidate
import com.google.mlkit.genai.prompt.Content
import com.google.mlkit.genai.prompt.TextPart
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.ExperimentalTime

@OptIn(ExperimentalTime::class)
class GeminiNanoConvertersTest {

    private fun Content.texts(): List<String> = parts.map { (it as TextPart).textString }

    @Test
    fun testSystemUserAndAssistantMessagesMapToRequest() {
        val prompt = prompt("p") {
            system("You are helpful.")
            user("Hi")
            assistant("Hello!")
            user("Summarize this")
        }

        val request = prompt.toGenerateContentRequest()

        assertEquals("You are helpful.", request.systemInstruction?.textString)
        assertEquals(listOf(Content.Role.USER, Content.Role.MODEL, Content.Role.USER), request.contents.map { it.role })
        assertEquals(listOf("Hi"), request.contents[0].texts())
        assertEquals(listOf("Hello!"), request.contents[1].texts())
        assertEquals(listOf("Summarize this"), request.contents[2].texts())
    }

    @Test
    fun testMultipleSystemMessagesAreJoinedAndConsecutiveRolesAreMerged() {
        val prompt = prompt("p") {
            system("Rule 1")
            user("first")
            system("Rule 2")
            user("second")
        }

        val request = prompt.toGenerateContentRequest()

        assertEquals("Rule 1\nRule 2", request.systemInstruction?.textString)
        val content = request.contents.single()
        assertEquals(Content.Role.USER, content.role)
        assertEquals(listOf("first", "second"), content.texts())
    }

    @Test
    fun testAssistantReasoningIsDroppedFromHistory() {
        val prompt = prompt("p") {
            user("q")
            message(
                Message.Assistant(
                    parts = listOf(MessagePart.Reasoning("thinking..."), MessagePart.Text("answer")),
                    metaInfo = ResponseMetaInfo.Empty,
                )
            )
            user("follow-up")
        }

        val request = prompt.toGenerateContentRequest()

        assertEquals(listOf("answer"), request.contents[1].texts())
    }

    @Test
    fun testPromptWithoutUserContentIsRejected() {
        val prompt = prompt("p") { system("only system") }

        assertFailsWith<IllegalArgumentException> { prompt.toGenerateContentRequest() }
    }

    @Test
    fun testAttachmentsAreRejected() {
        val prompt = prompt("p") {
            message(
                Message.User(
                    part = MessagePart.Attachment(AttachmentSource.Image(AttachmentContent.URL("https://example.com/cat.png"), "png")),
                    metaInfo = RequestMetaInfo.Empty,
                )
            )
        }

        assertFailsWith<UnsupportedOperationException> { prompt.toGenerateContentRequest() }
    }

    @Test
    fun testToolCallsInHistoryAreRejected() {
        val prompt = prompt("p") {
            user("weather?")
            message(
                Message.Assistant(
                    part = MessagePart.Tool.Call(id = "1", tool = "weather", args = "{}"),
                    metaInfo = ResponseMetaInfo.Empty,
                )
            )
        }

        assertFailsWith<UnsupportedOperationException> { prompt.toGenerateContentRequest() }
    }

    @Test
    fun testParamsAreForwarded() {
        val params = LLMParams(
            temperature = 0.3,
            maxTokens = 128,
            numberOfChoices = 3,
            additionalProperties = buildJsonObject {
                put(GeminiNanoParamKeys.TOP_K, JsonPrimitive(5))
                put(GeminiNanoParamKeys.TOP_P, JsonPrimitive(0.9))
                put(GeminiNanoParamKeys.SEED, JsonPrimitive(42))
                put(GeminiNanoParamKeys.ENABLE_THINKING, JsonPrimitive(true))
            },
        )
        val prompt = prompt("p", params) { user("hi") }

        val request = prompt.toGenerateContentRequest()

        assertEquals(0.3f, request.temperature)
        assertEquals(128, request.maxOutputTokens)
        assertEquals(3, request.candidateCount)
        assertEquals(5, request.topK)
        assertEquals(0.9f, request.topP)
        assertEquals(42, request.seed)
        assertTrue(request.enableThinking)
    }

    @Test
    fun testNumberOfChoicesOverrideAndDefaults() {
        val prompt = prompt("p", LLMParams(numberOfChoices = 4)) { user("hi") }

        val request = prompt.toGenerateContentRequest(numberOfChoices = null)

        assertEquals(1, request.candidateCount)
        assertFalse(request.enableThinking)
        assertNull(request.systemInstruction)
    }

    @Test
    fun testTemperatureAboveMlKitRangeIsRejected() {
        val prompt = prompt("p", LLMParams(temperature = 1.5)) { user("hi") }

        assertFailsWith<IllegalArgumentException> { prompt.toGenerateContentRequest() }
    }

    @Test
    fun testMistypedAdditionalPropertyIsRejectedWithItsKey() {
        val invalidValues = mapOf(
            GeminiNanoParamKeys.TOP_K to JsonPrimitive("many"),
            GeminiNanoParamKeys.TOP_P to buildJsonObject { put("value", JsonPrimitive(0.5)) },
            GeminiNanoParamKeys.SEED to JsonPrimitive(1.5),
            GeminiNanoParamKeys.ENABLE_THINKING to JsonPrimitive("maybe"),
        )

        invalidValues.forEach { (key, value) ->
            val params = LLMParams(additionalProperties = buildJsonObject { put(key, value) })
            val prompt = prompt("p", params) { user("hi") }

            val error = assertFailsWith<IllegalArgumentException> { prompt.toGenerateContentRequest() }
            assertTrue(error.message!!.startsWith("additionalProperties['$key']"), error.message)
        }
    }

    @Test
    fun testStructuredOutputIsRejected() {
        val schema = LLMParams.Schema.JSON.Basic("answer", buildJsonObject { put("type", JsonPrimitive("object")) })
        val prompt = prompt("p", LLMParams(schema = schema)) { user("hi") }

        assertFailsWith<UnsupportedOperationException> { prompt.toGenerateContentRequest() }
    }

    @Test
    fun testFinishReasonMapping() {
        assertEquals("STOP", Candidate.FinishReason.STOP.toFinishReason())
        assertEquals("MAX_TOKENS", Candidate.FinishReason.MAX_TOKENS.toFinishReason())
        assertEquals("OTHER", Candidate.FinishReason.OTHER.toFinishReason())
        assertEquals("UNKNOWN(42)", 42.toFinishReason())
        assertNull((null as Int?).toFinishReason())
    }

    @Test
    fun testResponseMapsCandidatesThoughtsAndUsage() {
        val response = GeminiNanoResponse(
            candidates = listOf(
                GeminiNanoCandidate("first", Candidate.FinishReason.STOP),
                GeminiNanoCandidate("second", Candidate.FinishReason.MAX_TOKENS),
            ),
            thoughts = listOf("because"),
            usage = GeminiNanoUsage(promptTokenCount = 10, candidatesTokenCount = 5, totalTokenCount = 15),
        )

        val messages = response.toAssistantMessages(KoogClock.System, GeminiNanoLLModels.Fast)

        assertEquals(2, messages.size)
        val first = messages[0]
        assertIs<MessagePart.Reasoning>(first.parts[0])
        assertEquals("first", first.textContent())
        assertEquals("STOP", first.finishReason)
        assertEquals(10, first.metaInfo.inputTokensCount)
        assertEquals(5, first.metaInfo.outputTokensCount)
        assertEquals(15, first.metaInfo.totalTokensCount)
        assertEquals(GeminiNanoLLModels.Fast.id, first.metaInfo.modelId)
        assertEquals(listOf(MessagePart.Text("second")), messages[1].parts)
        assertEquals("MAX_TOKENS", messages[1].finishReason)
    }

    @Test
    fun testResponseWithoutUsageHasNullTokenCounts() {
        val response = GeminiNanoResponse(candidates = listOf(GeminiNanoCandidate("ok")))

        val message = response.toAssistantMessages(KoogClock.System, GeminiNanoLLModels.Full).single()

        assertNull(message.metaInfo.totalTokensCount)
        assertNull(message.finishReason)
    }
}
