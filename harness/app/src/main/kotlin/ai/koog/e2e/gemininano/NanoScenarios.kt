@file:OptIn(ExperimentalTime::class)

package ai.koog.e2e.gemininano

import ai.koog.agents.core.agent.AIAgent
import ai.koog.agents.core.tools.ToolDescriptor
import ai.koog.prompt.Prompt
import ai.koog.prompt.dsl.ModerationResult
import ai.koog.prompt.dsl.prompt
import ai.koog.prompt.executor.clients.LLMClient
import ai.koog.prompt.executor.clients.LLMClientException
import ai.koog.prompt.executor.clients.gemininano.GeminiNanoAvailability
import ai.koog.prompt.executor.clients.gemininano.GeminiNanoDownloadStatus
import ai.koog.prompt.executor.clients.gemininano.GeminiNanoLLMClient
import ai.koog.prompt.executor.clients.gemininano.GeminiNanoLLMProvider
import ai.koog.prompt.executor.clients.gemininano.GeminiNanoLLModels
import ai.koog.prompt.executor.clients.gemininano.GeminiNanoParamKeys
import ai.koog.prompt.executor.llms.MultiLLMPromptExecutor
import ai.koog.prompt.llm.LLMCapability
import ai.koog.prompt.llm.LLMProvider
import ai.koog.prompt.llm.LLModel
import ai.koog.prompt.message.AttachmentContent
import ai.koog.prompt.message.AttachmentSource
import ai.koog.prompt.message.Message
import ai.koog.prompt.message.MessagePart
import ai.koog.prompt.message.RequestMetaInfo
import ai.koog.prompt.message.ResponseMetaInfo
import ai.koog.prompt.params.LLMParams
import ai.koog.prompt.streaming.StreamFrame
import ai.koog.utils.time.KoogClock
import android.os.SystemClock
import android.util.Log
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.GenerativeModel
import com.google.mlkit.genai.prompt.ModelConfig
import com.google.mlkit.genai.prompt.ModelPreference
import com.google.mlkit.genai.prompt.ModelReleaseStage
import com.google.mlkit.genai.prompt.generationConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import java.lang.reflect.Modifier
import kotlin.time.ExperimentalTime

enum class Status { PASS, FAIL, BLOCKED }

enum class PathKind(val label: String) {
    STATIC("no AICore call"),
    AICORE_CALL("real AICore call"),
    AICORE_ERROR("real AICore call → error path"),
    HAPPY("happy path"),
    VALIDATION("fail-fast before AICore"),
    LIFECYCLE("lifecycle"),
    CONTROL("raw ML Kit, no Koog"),
}

data class Verdict(val status: Status, val path: PathKind, val detail: String)

data class ScenarioResult(
    val id: String,
    val group: String,
    val title: String,
    val status: Status,
    val path: PathKind,
    val detail: String,
    val durationMs: Long,
)

class Scenario(
    val id: String,
    val group: String,
    val title: String,
    val block: suspend NanoE2eEnv.() -> Verdict,
)

/** Shared state for one run: the availability of [GeminiNanoLLModels.Full] decides which paths are reachable. */
class NanoE2eEnv {
    private val mutex = Mutex()
    private var fullAvailability: Result<GeminiNanoAvailability>? = null

    suspend fun fullAvailability(): Result<GeminiNanoAvailability> = mutex.withLock {
        fullAvailability ?: GeminiNanoLLMClient().use { client ->
            catchingNonCancellation { client.checkAvailability(GeminiNanoLLModels.Full) }
        }.also { fullAvailability = it }
    }

    suspend fun nanoReady(): Boolean = fullAvailability().getOrNull() == GeminiNanoAvailability.Available

    suspend fun availabilitySummary(): String =
        fullAvailability().fold({ it.name }, { "error → ${it.describe().lineSequence().first()}" })
}

const val TAG = "KoogNanoE2E"

private const val ISSUE = "Issue #2066 — use the AICore shared model"
private const val REAL = "Real AICore calls — error contract"
private const val CONTROL_GROUP = "Control — raw ML Kit, no Koog"
private const val HAPPY_GROUP = "Happy path — needs an AICore device"
private const val VALIDATION_GROUP = "Fail-fast validation — before AICore"
private const val LIFECYCLE_GROUP = "Models & lifecycle"

private val simplePrompt: Prompt = prompt("e2e-simple") {
    system("You are a concise assistant.")
    user("Reply with the single word: pong")
}

private object CannedFallbackProvider : LLMProvider("e2e-canned-fallback", "Canned fallback")

private val cannedFallbackModel = LLModel(
    provider = CannedFallbackProvider,
    id = "canned-fallback",
    capabilities = listOf(LLMCapability.Completion),
    contextLength = 1_000,
)

/** Stand-in for a cloud or LiteRT client in the graceful-fallback scenario. */
private class CannedFallbackClient : LLMClient() {
    override suspend fun execute(prompt: Prompt, model: LLModel, tools: List<ToolDescriptor>): Message.Assistant =
        Message.Assistant("pong (from fallback client)", ResponseMetaInfo.create(KoogClock.System))

    override suspend fun moderate(prompt: Prompt, model: LLModel): ModerationResult =
        throw UnsupportedOperationException()

    override fun llmProvider(): LLMProvider = CannedFallbackProvider

    override fun close() = Unit
}

object NanoScenarios {

    val all: List<Scenario> = listOf(
        Scenario("I1", ISSUE, "Client needs no model file or path") {
            GeminiNanoLLMClient().use { client ->
                val ids = client.models().map { it.id }
                check(client.llmProvider() == GeminiNanoLLMProvider) { "Unexpected provider ${client.llmProvider().id}" }
                check(ids == listOf("gemini-nano-full", "gemini-nano-fast", "gemini-nano-full-preview", "gemini-nano-fast-preview")) {
                    "Unexpected models $ids"
                }
                pass(
                    PathKind.STATIC,
                    "GeminiNanoLLMClient() built with the default config: no model path, no file.\n" +
                        "provider=${client.llmProvider().id}, models=$ids",
                )
            }
        },
        Scenario("I2", ISSUE, "checkAvailability() asks AICore for all 4 models") {
            GeminiNanoLLMClient().use { client ->
                var leaked = false
                val lines = GeminiNanoLLModels.models.map { model ->
                    try {
                        "${model.id} → ${client.checkAvailability(model)}"
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: LLMClientException) {
                        if (e.cause == null) leaked = true
                        "${model.id} → LLMClientException, cause ${e.cause?.describe()}"
                    } catch (t: Throwable) {
                        leaked = true
                        "${model.id} → LEAKED ${t.describe()}"
                    }
                }
                Verdict(if (leaked) Status.FAIL else Status.PASS, PathKind.AICORE_CALL, lines.joinToString("\n"))
            }
        },
        Scenario("I3", ISSUE, "Graceful fallback when Nano is not ready") {
            val nano = GeminiNanoLLMClient()
            val fallback = CannedFallbackClient()
            val executor = MultiLLMPromptExecutor(nano, fallback)
            try {
                val availability = try {
                    nano.checkAvailability()
                } catch (e: LLMClientException) {
                    null
                }
                val nanoReady = availability == GeminiNanoAvailability.Available
                val model = if (nanoReady) GeminiNanoLLModels.Full else cannedFallbackModel
                val answer = executor.execute(simplePrompt, model)
                pass(
                    if (nanoReady) PathKind.HAPPY else PathKind.AICORE_CALL,
                    "checkAvailability() → ${availability ?: "LLMClientException"} → routed to " +
                        "${model.provider.display} (${model.id})\nanswer=\"${answer.textContent()}\"",
                )
            } finally {
                executor.close()
                nano.close()
            }
        },
        Scenario("I4", ISSUE, "AIAgent with MultiLLMPromptExecutor on Nano Full") {
            val nano = GeminiNanoLLMClient()
            try {
                val agent = AIAgent(
                    promptExecutor = MultiLLMPromptExecutor(nano),
                    llmModel = GeminiNanoLLModels.Full,
                    systemPrompt = "You are a concise assistant.",
                )
                realAiCoreCall(
                    env = this,
                    call = { agent.run("Reply with the single word: pong") },
                    clientError = { error -> error.causeChain().filterIsInstance<LLMClientException>().firstOrNull() },
                ) { output ->
                    if (output.isBlank()) fail(PathKind.HAPPY, "Agent returned blank output") else pass(PathKind.HAPPY, "agent output=\"$output\"")
                }
            } finally {
                nano.close()
            }
        },

        Scenario("R1", REAL, "warmup()") {
            GeminiNanoLLMClient().use { client ->
                realAiCoreCall(this, { client.warmup() }) { pass(PathKind.HAPPY, "warmup() completed") }
            }
        },
        Scenario("R2", REAL, "execute()") {
            GeminiNanoLLMClient().use { client ->
                realAiCoreCall(this, { client.execute(simplePrompt, GeminiNanoLLModels.Full) }) { it.describeAnswer() }
            }
        },
        Scenario("R3", REAL, "executeStreaming()") {
            GeminiNanoLLMClient().use { client ->
                realAiCoreCall(this, { client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full).toList() }) { frames ->
                    pass(PathKind.HAPPY, "${frames.size} frames, last=${frames.lastOrNull()}")
                }
            }
        },
        Scenario("R4", REAL, "executeMultipleChoices(numberOfChoices = 2)") {
            val choicesPrompt = prompt("e2e-choices", LLMParams(numberOfChoices = 2, temperature = 0.9)) {
                user("Suggest a name for a cat. One word.")
            }
            GeminiNanoLLMClient().use { client ->
                realAiCoreCall(this, { client.executeMultipleChoices(choicesPrompt, GeminiNanoLLModels.Full, emptyList()) }) { choices ->
                    pass(PathKind.HAPPY, "${choices.size} candidates: ${choices.map { it.textContent() }}")
                }
            }
        },
        Scenario("R5", REAL, "All params + enableThinking reach AICore") {
            val paramsPrompt = prompt("e2e-params", allParams()) { user("What is 17 + 25? Answer with the number only.") }
            GeminiNanoLLMClient().use { client ->
                realAiCoreCall(this, { client.execute(paramsPrompt, GeminiNanoLLModels.Full) }) { it.describeAnswer() }
                    .prefixed("Request built by ML Kit with temperature=0.2, maxTokens=256, topK=10, topP=0.9, seed=42, enableThinking=true.\n")
            }
        },
        Scenario("R6", REAL, "download() mirrors AICore; re-check availability after Completed") {
            GeminiNanoLLMClient().use { client ->
                val before = client.checkAvailability()
                val flow = client.download()
                val statuses = mutableListOf<GeminiNanoDownloadStatus>()
                realAiCoreCall(this, {
                    withTimeoutOrNull(120_000) { flow.collect { statuses += it } }
                        ?: error("download() did not finish within 120 s; statuses=$statuses")
                    client.checkAvailability()
                }) { after ->
                    val trace = "availability before=$before → download() emitted $statuses → availability after=$after"
                    when {
                        statuses.lastOrNull() != GeminiNanoDownloadStatus.Completed ->
                            fail(PathKind.AICORE_CALL, "Flow ended without Completed: $trace")
                        after != GeminiNanoAvailability.Available -> pass(
                            PathKind.AICORE_CALL,
                            "$trace\nML Kit reports Completed while the model stays $after → callers must re-check (see KDoc).",
                        )
                        else -> pass(PathKind.HAPPY, trace)
                    }
                }
            }
        },

        Scenario("C1", CONTROL_GROUP, "Raw ML Kit status + generateContent match the client") {
            val raw = rawFullModel()
            try {
                val rawStatus = raw.checkStatus()
                val rawError = catchingNonCancellation { raw.generateContent("Reply with the single word: pong") }
                    .exceptionOrNull()
                val koog = GeminiNanoLLMClient().use { client ->
                    client.checkAvailability() to catchingNonCancellation {
                        client.execute(simplePrompt, GeminiNanoLLModels.Full)
                    }.exceptionOrNull()
                }
                val rawCode = (rawError as? GenAiException)?.errorCode
                val koogCode = (koog.second?.cause as? GenAiException)?.errorCode
                val sameStatus = featureStatusName(rawStatus).equals(koog.first.name, ignoreCase = true) ||
                    (rawStatus !in FeatureStatus.UNAVAILABLE..FeatureStatus.AVAILABLE && koog.first == GeminiNanoAvailability.Unavailable)
                val sameOutcome = (rawError == null && koog.second == null) || (rawCode != null && rawCode == koogCode)
                Verdict(
                    if (sameStatus && sameOutcome) Status.PASS else Status.FAIL,
                    PathKind.CONTROL,
                    "raw checkStatus()=$rawStatus (${featureStatusName(rawStatus)}) vs client ${koog.first}\n" +
                        "raw generateContent → ${rawError?.describe()?.lineSequence()?.first() ?: "success"}\n" +
                        "client execute → cause errorCode=${koogCode ?: "none (success)"}",
                )
            } finally {
                raw.close()
            }
        },
        Scenario("C2", CONTROL_GROUP, "Raw ML Kit download() matches the client's statuses") {
            val raw = rawFullModel()
            try {
                val rawStatuses = withTimeoutOrNull(120_000) { catchingNonCancellation { raw.download().toList() } }
                val koogStatuses = GeminiNanoLLMClient().use { client ->
                    withTimeoutOrNull(120_000) { catchingNonCancellation { client.download().toList() } }
                }
                val rawNames = rawStatuses?.getOrNull()?.map { it.javaClass.simpleName }
                val koogNames = koogStatuses?.getOrNull()?.map { it.javaClass.simpleName }
                val expected = rawNames?.map {
                    when (it) {
                        "DownloadStarted" -> "Started"
                        "DownloadProgress" -> "Progress"
                        "DownloadCompleted" -> "Completed"
                        else -> it
                    }
                }
                val bothFailed = rawStatuses?.isFailure == true && koogStatuses?.exceptionOrNull() is LLMClientException
                Verdict(
                    if (bothFailed || (expected != null && expected == koogNames)) Status.PASS else Status.FAIL,
                    PathKind.CONTROL,
                    "raw ML Kit download() → ${rawNames ?: rawStatuses?.exceptionOrNull()?.describe() ?: "timeout"}\n" +
                        "client download() → ${koogNames ?: koogStatuses?.exceptionOrNull()?.describe() ?: "timeout"}\n" +
                        "Status after download: ${featureStatusName(raw.checkStatus())}",
                )
            } finally {
                raw.close()
            }
        },

        Scenario("H1", HAPPY_GROUP, "Generation returns text, finish reason, usage") {
            happyOnly {
                GeminiNanoLLMClient().use { client ->
                    val answer = client.execute(simplePrompt, GeminiNanoLLModels.Full)
                    check(answer.textContent().isNotBlank()) { "Blank answer" }
                    check(answer.finishReason != null) { "Missing finish reason" }
                    answer.describeAnswer()
                }
            }
        },
        Scenario("H2", HAPPY_GROUP, "Streaming emits text deltas then End") {
            happyOnly {
                GeminiNanoLLMClient().use { client ->
                    val frames = client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full).toList()
                    val text = frames.filterIsInstance<StreamFrame.TextDelta>().joinToString("") { it.text }
                    val end = frames.last() as? StreamFrame.End
                    check(text.isNotBlank() && end?.finishReason != null) { "Unexpected frames $frames" }
                    pass(PathKind.HAPPY, "${frames.size} frames, text=\"$text\", finishReason=${end.finishReason}")
                }
            }
        },
        Scenario("H3", HAPPY_GROUP, "Multiple candidates (numberOfChoices = 3)") {
            happyOnly {
                GeminiNanoLLMClient().use { client ->
                    val p = prompt("e2e-h3", LLMParams(numberOfChoices = 3, temperature = 1.0)) { user("Name a colour. One word.") }
                    val choices = client.executeMultipleChoices(p, GeminiNanoLLModels.Full, emptyList())
                    check(choices.size in 1..3) { "Unexpected candidate count ${choices.size}" }
                    pass(PathKind.HAPPY, "${choices.size} candidates: ${choices.map { it.textContent() }}")
                }
            }
        },
        Scenario("H4", HAPPY_GROUP, "Thinking mode returns MessagePart.Reasoning") {
            happyOnly {
                GeminiNanoLLMClient().use { client ->
                    val answer = client.execute(prompt("e2e-h4", allParams()) { user("What is 17 + 25?") }, GeminiNanoLLModels.Full)
                    val reasoning = answer.parts.filterIsInstance<MessagePart.Reasoning>()
                    pass(PathKind.HAPPY, "reasoning parts=${reasoning.size}, text=\"${answer.textContent()}\"")
                }
            }
        },
        Scenario("H5", HAPPY_GROUP, "Download progress Started → Progress → Completed") {
            val availability = fullAvailability().getOrNull()
            if (availability != GeminiNanoAvailability.Downloadable && availability != GeminiNanoAvailability.Downloading) {
                Verdict(Status.BLOCKED, PathKind.HAPPY, "Needs Gemini Nano in Downloadable/Downloading state; this device reports ${availabilitySummary()}.")
            } else {
                GeminiNanoLLMClient().use { client ->
                    val statuses = client.download().toList()
                    check(statuses.lastOrNull() == GeminiNanoDownloadStatus.Completed) { "Download did not complete: $statuses" }
                    pass(PathKind.HAPPY, "statuses=$statuses")
                }
            }
        },

        Scenario("V1", VALIDATION_GROUP, "Tools are rejected (execute + streaming)") {
            GeminiNanoLLMClient().use { client ->
                val tool = ToolDescriptor(name = "weather", description = "Gets the weather")
                val viaExecute = expectThrows<IllegalArgumentException>("Tools are not supported") {
                    client.execute(simplePrompt, GeminiNanoLLModels.Full, listOf(tool))
                }
                val viaStream = expectThrows<IllegalArgumentException>("Tools are not supported") {
                    client.executeStreaming(simplePrompt, GeminiNanoLLModels.Full, listOf(tool)).toList()
                }
                combine(viaExecute, viaStream)
            }
        },
        Scenario("V2", VALIDATION_GROUP, "Model from another provider is rejected") {
            GeminiNanoLLMClient().use { client ->
                expectThrows<IllegalArgumentException>("is not a Gemini Nano model") {
                    client.execute(simplePrompt, GeminiNanoLLModels.Full.copy(provider = LLMProvider.OpenAI))
                }
            }
        },
        Scenario("V3", VALIDATION_GROUP, "Image attachment is rejected") {
            val withImage = prompt("e2e-v3") {
                message(
                    Message.User(
                        part = MessagePart.Attachment(AttachmentSource.Image(AttachmentContent.URL("https://example.com/cat.png"), "png")),
                        metaInfo = RequestMetaInfo.Empty,
                    )
                )
            }
            GeminiNanoLLMClient().use { client ->
                expectThrows<UnsupportedOperationException>("Attachments are not supported") {
                    client.execute(withImage, GeminiNanoLLModels.Full)
                }
            }
        },
        Scenario("V4", VALIDATION_GROUP, "Tool call in history is rejected") {
            val withToolCall = prompt("e2e-v4") {
                user("weather?")
                message(Message.Assistant(part = MessagePart.Tool.Call(id = "1", tool = "weather", args = "{}"), metaInfo = ResponseMetaInfo.Empty))
            }
            GeminiNanoLLMClient().use { client ->
                expectThrows<UnsupportedOperationException>("Tool calls are not supported") {
                    client.execute(withToolCall, GeminiNanoLLModels.Full)
                }
            }
        },
        Scenario("V5", VALIDATION_GROUP, "Structured output (schema) is rejected") {
            val schema = LLMParams.Schema.JSON.Basic("answer", buildJsonObject { put("type", JsonPrimitive("object")) })
            GeminiNanoLLMClient().use { client ->
                expectThrows<UnsupportedOperationException>("Structured output") {
                    client.execute(prompt("e2e-v5", LLMParams(schema = schema)) { user("hi") }, GeminiNanoLLModels.Full)
                }
            }
        },
        Scenario("V6", VALIDATION_GROUP, "System-only prompt is rejected") {
            GeminiNanoLLMClient().use { client ->
                expectThrows<IllegalArgumentException>("at least one user or assistant") {
                    client.execute(prompt("e2e-v6") { system("Only a system message") }, GeminiNanoLLModels.Full)
                }
            }
        },
        Scenario("V7", VALIDATION_GROUP, "Mistyped param names its key") {
            GeminiNanoLLMClient().use { client ->
                expectThrows<IllegalArgumentException>("additionalProperties['topK']") {
                    val params = LLMParams(additionalProperties = mapOf(GeminiNanoParamKeys.TOP_K to JsonPrimitive("high")))
                    client.execute(prompt("e2e-v7", params) { user("hi") }, GeminiNanoLLModels.Full)
                }
            }
        },
        Scenario("V8", VALIDATION_GROUP, "Out-of-range topP rejected by ML Kit builder") {
            GeminiNanoLLMClient().use { client ->
                expectThrows<IllegalArgumentException>(null) {
                    val params = LLMParams(additionalProperties = mapOf(GeminiNanoParamKeys.TOP_P to JsonPrimitive(2.0)))
                    client.execute(prompt("e2e-v8", params) { user("hi") }, GeminiNanoLLModels.Full)
                }
            }
        },
        Scenario("V9", VALIDATION_GROUP, "numberOfChoices = 9 rejected by ML Kit builder") {
            GeminiNanoLLMClient().use { client ->
                expectThrows<IllegalArgumentException>(null) {
                    client.executeMultipleChoices(prompt("e2e-v9", LLMParams(numberOfChoices = 9)) { user("hi") }, GeminiNanoLLModels.Full, emptyList())
                }
            }
        },
        Scenario("V10", VALIDATION_GROUP, "Multiple choices need the capability") {
            GeminiNanoLLMClient().use { client ->
                val noChoices = GeminiNanoLLModels.Full.copy(capabilities = listOf(LLMCapability.Completion))
                expectThrows<IllegalArgumentException>("does not support multiple choices") {
                    client.executeMultipleChoices(simplePrompt, noChoices, emptyList())
                }
            }
        },
        Scenario("V11", VALIDATION_GROUP, "moderate() is unsupported") {
            GeminiNanoLLMClient().use { client ->
                expectThrows<UnsupportedOperationException>("Moderation is not supported") {
                    client.moderate(simplePrompt, GeminiNanoLLModels.Full)
                }
            }
        },

        Scenario("L1", LIFECYCLE_GROUP, "addCustomModel overrides by id, rejects unknown ids") {
            val original = GeminiNanoLLModels.Fast
            val unknown = expectThrows<IllegalArgumentException>("Unknown Gemini Nano model id") {
                GeminiNanoLLModels.addCustomModel(original.copy(id = "gemini-nano-xl"))
            }
            GeminiNanoLLModels.addCustomModel(original.copy(contextLength = 2_048))
            val overridden = GeminiNanoLLModels.models.first { it.id == original.id }.contextLength
            GeminiNanoLLModels.addCustomModel(original)
            val restored = GeminiNanoLLModels.models.first { it.id == original.id }.contextLength
            if (unknown.status == Status.FAIL || overridden != 2_048L || restored != original.contextLength) {
                fail(PathKind.LIFECYCLE, "unknown=${unknown.detail}, overridden=$overridden, restored=$restored")
            } else {
                pass(PathKind.LIFECYCLE, "unknown id: ${unknown.detail}\noverride ${original.id} → contextLength=$overridden; restored → $restored")
            }
        },
        Scenario("L2", LIFECYCLE_GROUP, "close() is idempotent; use after close fails") {
            val client = GeminiNanoLLMClient()
            val first = try {
                client.checkAvailability().name
            } catch (e: LLMClientException) {
                "LLMClientException(cause=${e.cause?.javaClass?.simpleName})"
            }
            client.close()
            client.close()
            expectThrows<IllegalStateException>("GeminiNanoLLMClient is closed") { client.checkAvailability() }
                .prefixed("checkAvailability() created the ML Kit model (→ $first); close() twice without error; then:\n")
        },
    )

    suspend fun run(scenario: Scenario, env: NanoE2eEnv): ScenarioResult {
        val start = SystemClock.elapsedRealtime()
        val verdict = try {
            scenario.block(env)
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            Verdict(Status.FAIL, PathKind.STATIC, "Assertion failed: ${t.describe()}")
        }
        val result = ScenarioResult(
            id = scenario.id,
            group = scenario.group,
            title = scenario.title,
            status = verdict.status,
            path = verdict.path,
            detail = verdict.detail,
            durationMs = SystemClock.elapsedRealtime() - start,
        )
        Log.println(
            if (result.status == Status.FAIL) Log.ERROR else Log.INFO,
            TAG,
            "[${result.status}] ${result.id} ${result.title} | ${result.path.label} | ${result.durationMs} ms | " +
                result.detail.replace("\n", " ⏎ "),
        )
        return result
    }
}

private fun allParams() = LLMParams(
    temperature = 0.2,
    maxTokens = 256,
    additionalProperties = mapOf(
        GeminiNanoParamKeys.TOP_K to JsonPrimitive(10),
        GeminiNanoParamKeys.TOP_P to JsonPrimitive(0.9),
        GeminiNanoParamKeys.SEED to JsonPrimitive(42),
        GeminiNanoParamKeys.ENABLE_THINKING to JsonPrimitive(true),
    ),
)

private fun pass(path: PathKind, detail: String) = Verdict(Status.PASS, path, detail)

private fun fail(path: PathKind, detail: String) = Verdict(Status.FAIL, path, detail)

private fun Verdict.prefixed(prefix: String) = copy(detail = prefix + detail)

private fun combine(vararg verdicts: Verdict) = Verdict(
    status = if (verdicts.any { it.status == Status.FAIL }) Status.FAIL else Status.PASS,
    path = verdicts.first().path,
    detail = verdicts.joinToString("\n") { it.detail },
)

private fun Message.Assistant.describeAnswer() = pass(
    PathKind.HAPPY,
    "text=\"${textContent()}\", finishReason=$finishReason, tokens(in/out/total)=" +
        "${metaInfo.inputTokensCount}/${metaInfo.outputTokensCount}/${metaInfo.totalTokensCount}, model=${metaInfo.modelId}",
)

private suspend inline fun <reified E : Throwable> expectThrows(mustContain: String?, block: () -> Unit): Verdict {
    val start = SystemClock.elapsedRealtimeNanos()
    val thrown = try {
        block()
        null
    } catch (e: CancellationException) {
        throw e
    } catch (t: Throwable) {
        t
    }
    val micros = (SystemClock.elapsedRealtimeNanos() - start) / 1_000
    val expected = E::class.java.simpleName
    return when {
        thrown == null -> fail(PathKind.VALIDATION, "Expected $expected but the call succeeded")
        thrown !is E -> fail(PathKind.VALIDATION, "Expected $expected but got ${thrown.describe()}")
        mustContain != null && thrown.message?.contains(mustContain) != true ->
            fail(PathKind.VALIDATION, "Expected message containing '$mustContain' but got ${thrown.describe()}")
        else -> pass(PathKind.VALIDATION, "${thrown.describe()} (in $micros µs)")
    }
}

/**
 * Runs a call that reaches AICore. When Gemini Nano is not ready the call must fail with an [LLMClientException]
 * that keeps ML Kit's cause; when it is ready the call must succeed and pass [onSuccess].
 */
private suspend fun <T> realAiCoreCall(
    env: NanoE2eEnv,
    call: suspend () -> T,
    clientError: (Throwable) -> LLMClientException? = { it as? LLMClientException },
    onSuccess: (T) -> Verdict,
): Verdict {
    val ready = env.nanoReady()
    val error = try {
        return onSuccess(call())
    } catch (e: CancellationException) {
        throw e
    } catch (t: Throwable) {
        t
    }
    val wrapped = clientError(error)
    val outer = if (wrapped === error) "" else "thrown as ${error.javaClass.simpleName}; "
    return when {
        wrapped == null -> fail(PathKind.AICORE_ERROR, "Unwrapped exception reached the caller: ${error.describe()}")
        wrapped.cause == null -> fail(PathKind.AICORE_ERROR, "LLMClientException lost its cause: ${error.describe()}")
        ready -> fail(PathKind.AICORE_ERROR, "Nano reported Available but the call failed: ${error.describe()}")
        else -> pass(
            PathKind.AICORE_ERROR,
            "Nano Full = ${env.availabilitySummary()}; ${outer}error surfaced as LLMClientException with ML Kit cause:\n" +
                wrapped.describe(),
        )
    }
}

private suspend fun NanoE2eEnv.happyOnly(block: suspend () -> Verdict): Verdict =
    if (nanoReady()) {
        block()
    } else {
        Verdict(
            Status.BLOCKED,
            PathKind.HAPPY,
            "Needs Gemini Nano = Available; this device reports ${availabilitySummary()}. Run on an AICore device (e.g. Pixel 9+ / Galaxy S25+).",
        )
    }

private suspend fun <T> catchingNonCancellation(block: suspend () -> T): Result<T> = try {
    Result.success(block())
} catch (e: CancellationException) {
    throw e
} catch (t: Throwable) {
    Result.failure(t)
}

/** Same ML Kit config the client uses for [GeminiNanoLLModels.Full], built without Koog. */
private fun rawFullModel(): GenerativeModel = Generation.getClient(
    generationConfig {
        modelConfig = ModelConfig.builder().apply {
            preference = ModelPreference.FULL
            releaseStage = ModelReleaseStage.STABLE
        }.build()
    },
)

private fun featureStatusName(status: Int): String = when (status) {
    FeatureStatus.UNAVAILABLE -> "UNAVAILABLE"
    FeatureStatus.DOWNLOADABLE -> "DOWNLOADABLE"
    FeatureStatus.DOWNLOADING -> "DOWNLOADING"
    FeatureStatus.AVAILABLE -> "AVAILABLE"
    else -> "UNKNOWN($status)"
}

private val errorCodeNames: Map<Int, String> by lazy {
    GenAiException.ErrorCode::class.java.fields
        .filter { Modifier.isStatic(it.modifiers) && it.type == Int::class.javaPrimitiveType }
        .associate { it.getInt(null) to it.name }
}

fun Throwable.causeChain(): Sequence<Throwable> = generateSequence(this) { it.cause }.take(6)

fun Throwable.describe(): String = causeChain().mapIndexed { index, t ->
    val code = (t as? GenAiException)?.let {
        "[errorCode=${it.errorCode} ${errorCodeNames[it.errorCode] ?: "?"}, aiCoreErrorCode=${it.aiCoreErrorCode}, retryDelay=${it.retryDelay}]"
    }.orEmpty()
    val message = t.message?.lines()?.filter { it.isNotBlank() }?.joinToString(" / ")?.take(260).orEmpty()
    (if (index == 0) "" else "  caused by ") + t.javaClass.simpleName + code + ": " + message
}.joinToString("\n")
