package ai.koog.prompt.executor.clients.gemininano

import ai.koog.agents.core.tools.ToolDescriptor
import ai.koog.prompt.dsl.prompt
import ai.koog.prompt.executor.clients.LLMClientException
import ai.koog.prompt.llm.LLMCapability
import ai.koog.prompt.llm.LLMProvider
import ai.koog.prompt.params.LLMParams
import ai.koog.prompt.streaming.IncompleteStreamException
import ai.koog.prompt.streaming.StreamFrame
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.Candidate
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.ModelConfig
import com.google.mlkit.genai.prompt.ModelPreference
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertSame
import kotlin.test.assertTrue

class GeminiNanoLLMClientTest {

    private class FakeGeminiNanoModel(
        var status: Int = FeatureStatus.AVAILABLE,
        var response: GeminiNanoResponse = GeminiNanoResponse(listOf(GeminiNanoCandidate("ok", Candidate.FinishReason.STOP))),
        var chunks: List<GeminiNanoResponse> = emptyList(),
        var error: Exception? = null,
        var downloadFailure: GenAiException? = null,
        var hang: Boolean = false,
        val closeError: Exception? = null,
    ) : GeminiNanoModel {
        val requests = mutableListOf<GenerateContentRequest>()
        var warmedUp = false
        var closeCount = 0

        override suspend fun checkStatus(): Int {
            error?.let { throw it }
            return status
        }

        override fun download(): Flow<DownloadStatus> = flow {
            emit(DownloadStatus.DownloadStarted(100))
            error?.let { throw it }
            emit(DownloadStatus.DownloadProgress(50))
            downloadFailure?.let {
                emit(DownloadStatus.DownloadFailed(it))
                return@flow
            }
            emit(DownloadStatus.DownloadCompleted)
        }

        override suspend fun warmup() {
            error?.let { throw it }
            warmedUp = true
        }

        override suspend fun generateContent(request: GenerateContentRequest): GeminiNanoResponse {
            requests += request
            if (hang) awaitCancellation()
            error?.let { throw it }
            return response
        }

        override fun generateContentStream(request: GenerateContentRequest): Flow<GeminiNanoResponse> = flow {
            requests += request
            chunks.forEach { emit(it) }
            error?.let { throw it }
        }

        override fun close() {
            closeCount++
            closeError?.let { throw it }
        }
    }

    private val fake = FakeGeminiNanoModel()
    private val requestedConfigs = mutableListOf<ModelConfig>()
    private val client = GeminiNanoLLMClient(GeminiNanoClientConfig()) { config ->
        requestedConfigs += config
        fake
    }

    private val simplePrompt = prompt("p") { user("hi") }
    private val busy = GenAiException("AICore is busy", null, GenAiException.ErrorCode.BUSY)

    @Test
    fun testExecuteReturnsFirstCandidate() = runTest {
        fake.response = GeminiNanoResponse(
            candidates = listOf(GeminiNanoCandidate("hello", Candidate.FinishReason.STOP), GeminiNanoCandidate("other")),
            usage = GeminiNanoUsage(promptTokenCount = 3, candidatesTokenCount = 2, totalTokenCount = 5),
        )

        val result = client.execute(simplePrompt, GeminiNanoLLModels.Full)

        assertEquals("hello", result.textContent())
        assertEquals("STOP", result.finishReason)
        assertEquals(5, result.metaInfo.totalTokensCount)
        assertEquals(1, fake.requests.single().candidateCount)
    }

    @Test
    fun testExecuteMultipleChoicesReturnsAllCandidates() = runTest {
        fake.response = GeminiNanoResponse(listOf(GeminiNanoCandidate("a"), GeminiNanoCandidate("b")))
        val multiPrompt = prompt("p", LLMParams(numberOfChoices = 2)) { user("hi") }

        val result = client.executeMultipleChoices(multiPrompt, GeminiNanoLLModels.Fast)

        assertEquals(listOf("a", "b"), result.map { it.textContent() })
        assertEquals(2, fake.requests.single().candidateCount)
    }

    @Test
    fun testExecuteMultipleChoicesRequiresCapability() = runTest {
        val singleChoiceModel = GeminiNanoLLModels.Full.copy(capabilities = listOf(LLMCapability.Completion))

        assertFailsWith<IllegalArgumentException> { client.executeMultipleChoices(simplePrompt, singleChoiceModel) }
        assertTrue(fake.requests.isEmpty())
    }

    @Test
    fun testEmptyCandidatesFailWithClientException() = runTest {
        fake.response = GeminiNanoResponse(emptyList())

        assertFailsWith<LLMClientException> { client.execute(simplePrompt, GeminiNanoLLModels.Full) }
    }

    @Test
    fun testStreamingEmitsDeltasAndEndFrame() = runTest {
        fake.chunks = listOf(
            GeminiNanoResponse(listOf(GeminiNanoCandidate("Hel")), thoughts = listOf("plan")),
            GeminiNanoResponse(listOf(GeminiNanoCandidate("lo"))),
            GeminiNanoResponse(
                candidates = listOf(GeminiNanoCandidate("", Candidate.FinishReason.MAX_TOKENS)),
                usage = GeminiNanoUsage(promptTokenCount = 1, candidatesTokenCount = 2, totalTokenCount = 3),
            ),
        )

        val frames = client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full).toList()

        assertEquals(StreamFrame.ReasoningDelta(text = "plan"), frames[0])
        assertEquals(listOf("Hel", "lo"), frames.filterIsInstance<StreamFrame.TextDelta>().map { it.text })
        assertEquals("Hello", frames.filterIsInstance<StreamFrame.TextComplete>().single().text)
        val end = assertIs<StreamFrame.End>(frames.last())
        assertEquals("MAX_TOKENS", end.finishReason)
        assertEquals(3, end.metaInfo.totalTokensCount)
    }

    @Test
    fun testStreamingWithoutFinishReasonFailsAsIncomplete() = runTest {
        fake.chunks = listOf(GeminiNanoResponse(listOf(GeminiNanoCandidate("partial"))))

        assertFailsWith<IncompleteStreamException> {
            client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full).toList()
        }
    }

    @Test
    fun testStreamingDoesNotWrapCollectorExceptions() = runTest {
        fake.chunks = listOf(GeminiNanoResponse(listOf(GeminiNanoCandidate("Hel"))))

        val error = assertFailsWith<IllegalStateException> {
            client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full).collect { error("collector failed") }
        }
        assertEquals("collector failed", error.message)
    }

    @Test
    fun testMlKitErrorsAreWrappedInClientException() = runTest {
        fake.error = busy

        val errors = listOf(
            assertFailsWith<LLMClientException> { client.execute(simplePrompt, GeminiNanoLLModels.Full) },
            assertFailsWith<LLMClientException> { client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full).toList() },
            assertFailsWith<LLMClientException> { client.download().toList() },
            assertFailsWith<LLMClientException> { client.checkAvailability() },
            assertFailsWith<LLMClientException> { client.warmup() },
        )

        errors.forEach { error ->
            assertSame(busy, error.cause)
            assertTrue(error.message!!.contains("error code ${GenAiException.ErrorCode.BUSY}"), error.message)
        }
    }

    @Test
    fun testOtherExceptionsAreWrappedInClientException() = runTest {
        val cause = RuntimeException("boom")
        fake.error = cause

        assertSame(cause, assertFailsWith<LLMClientException> { client.execute(simplePrompt, GeminiNanoLLModels.Full) }.cause)

        val factoryError = RuntimeException("no AICore")
        val failingClient = GeminiNanoLLMClient(GeminiNanoClientConfig()) { throw factoryError }
        assertSame(factoryError, assertFailsWith<LLMClientException> { failingClient.warmup() }.cause)
    }

    @Test
    fun testCancellationIsNotWrapped() = runTest {
        fake.hang = true
        var thrown: Throwable? = null
        val job = launch {
            try {
                client.execute(simplePrompt, GeminiNanoLLModels.Full)
            } catch (e: Throwable) {
                thrown = e
                throw e
            }
        }
        testScheduler.runCurrent()

        job.cancelAndJoin()

        assertIs<CancellationException>(thrown)
    }

    @Test
    fun testToolsAndForeignModelsAreRejected() = runTest {
        val tool = ToolDescriptor(name = "weather", description = "Gets the weather")
        val toolsModel = GeminiNanoLLModels.Full.copy(capabilities = GeminiNanoLLModels.Full.capabilities.orEmpty() + LLMCapability.Tools)
        val foreignModel = GeminiNanoLLModels.Full.copy(provider = LLMProvider.Google)

        assertFailsWith<IllegalArgumentException> { client.execute(simplePrompt, toolsModel, listOf(tool)) }
        assertFailsWith<IllegalArgumentException> { client.execute(simplePrompt, foreignModel) }
        assertFailsWith<IllegalArgumentException> { client.executeStreaming(simplePrompt, toolsModel, listOf(tool)).toList() }
        assertFailsWith<IllegalArgumentException> { client.executeStreaming(simplePrompt, foreignModel).toList() }
        assertTrue(fake.requests.isEmpty())
    }

    @Test
    fun testModerationIsNotSupported() = runTest {
        assertFailsWith<UnsupportedOperationException> { client.moderate(simplePrompt, GeminiNanoLLModels.Full) }
    }

    @Test
    fun testAvailabilityDownloadAndWarmupUseDefaultModel() = runTest {
        fake.status = FeatureStatus.DOWNLOADABLE

        assertEquals(GeminiNanoAvailability.Downloadable, client.checkAvailability())
        assertEquals(
            listOf(
                GeminiNanoDownloadStatus.Started(100),
                GeminiNanoDownloadStatus.Progress(50),
                GeminiNanoDownloadStatus.Completed,
            ),
            client.download().toList(),
        )
        client.warmup()

        assertTrue(fake.warmedUp)
        assertEquals(ModelPreference.FULL, requestedConfigs.single().preference)
    }

    @Test
    fun testDownloadIsLazyAndFailureIsThrown() = runTest {
        fake.downloadFailure = busy

        val download = client.download(GeminiNanoLLModels.Fast)
        assertTrue(requestedConfigs.isEmpty())

        val received = mutableListOf<GeminiNanoDownloadStatus>()
        val error = assertFailsWith<LLMClientException> { download.collect { received += it } }

        assertSame(busy, error.cause)
        assertEquals(listOf(GeminiNanoDownloadStatus.Started(100), GeminiNanoDownloadStatus.Progress(50)), received)
    }

    @Test
    fun testCloseReleasesEveryCachedModelOnce() = runTest {
        val createdModels = mutableListOf<FakeGeminiNanoModel>()
        val cachingClient = GeminiNanoLLMClient(GeminiNanoClientConfig()) {
            FakeGeminiNanoModel(closeError = if (createdModels.isEmpty()) RuntimeException("close failed") else null)
                .also { createdModels += it }
        }
        cachingClient.execute(simplePrompt, GeminiNanoLLModels.Full)
        cachingClient.execute(simplePrompt, GeminiNanoLLModels.Full)
        cachingClient.execute(simplePrompt, GeminiNanoLLModels.Fast)
        assertEquals(2, createdModels.size)

        assertFailsWith<RuntimeException> { cachingClient.close() }
        cachingClient.close()

        assertEquals(listOf(1, 1), createdModels.map { it.closeCount })
        assertFailsWith<IllegalStateException> { cachingClient.execute(simplePrompt, GeminiNanoLLModels.Full) }
    }

    @Test
    fun testModelsAndProvider() = runTest {
        assertEquals(GeminiNanoLLMProvider, client.llmProvider())
        assertTrue(client.models().containsAll(listOf(GeminiNanoLLModels.Full, GeminiNanoLLModels.Fast)))
    }
}
