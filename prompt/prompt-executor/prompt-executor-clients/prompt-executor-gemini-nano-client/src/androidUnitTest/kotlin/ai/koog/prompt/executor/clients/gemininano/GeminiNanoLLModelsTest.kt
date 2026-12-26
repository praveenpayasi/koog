package ai.koog.prompt.executor.clients.gemininano

import ai.koog.prompt.llm.LLMCapability
import ai.koog.prompt.llm.LLMProvider
import ai.koog.prompt.llm.LLModel
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.prompt.ModelPreference
import com.google.mlkit.genai.prompt.ModelReleaseStage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class GeminiNanoLLModelsTest {

    @Test
    fun testBuiltInModelsMapToModelConfig() {
        val expected = mapOf(
            GeminiNanoLLModels.Full to (ModelPreference.FULL to ModelReleaseStage.STABLE),
            GeminiNanoLLModels.Fast to (ModelPreference.FAST to ModelReleaseStage.STABLE),
            GeminiNanoLLModels.FullPreview to (ModelPreference.FULL to ModelReleaseStage.PREVIEW),
            GeminiNanoLLModels.FastPreview to (ModelPreference.FAST to ModelReleaseStage.PREVIEW),
        )

        expected.forEach { (model, spec) ->
            val config = model.toModelConfig()
            assertEquals(spec.first, config.preference, "preference of ${model.id}")
            assertEquals(spec.second, config.releaseStage, "release stage of ${model.id}")
        }
    }

    @Test
    fun testUnknownModelIdOrProviderIsRejected() {
        val unknownId = LLModel(GeminiNanoLLMProvider, "gemini-nano-xl", listOf(LLMCapability.Completion))
        val otherProvider = LLModel(LLMProvider.Google, GeminiNanoLLModels.Full.id, listOf(LLMCapability.Completion))

        assertFailsWith<IllegalArgumentException> { unknownId.toModelConfig() }
        assertFailsWith<IllegalArgumentException> { otherProvider.toModelConfig() }
    }

    @Test
    fun testAddCustomModelReplacesBuiltInDefinitionById() {
        val first = GeminiNanoLLModels.Fast.copy(contextLength = 2_000)
        val second = GeminiNanoLLModels.Fast.copy(contextLength = 3_000)
        try {
            GeminiNanoLLModels.addCustomModel(first)
            GeminiNanoLLModels.addCustomModel(second)

            val fastModels = GeminiNanoLLModels.models.filter { it.id == GeminiNanoLLModels.Fast.id }
            assertEquals(listOf(second), fastModels)
            assertEquals(4, GeminiNanoLLModels.models.size)
        } finally {
            GeminiNanoLLModels.addCustomModel(GeminiNanoLLModels.Fast)
        }

        assertFailsWith<IllegalArgumentException> {
            GeminiNanoLLModels.addCustomModel(LLModel(GeminiNanoLLMProvider, "gemini-nano-xl"))
        }
        assertFailsWith<IllegalArgumentException> {
            GeminiNanoLLModels.addCustomModel(GeminiNanoLLModels.Full.copy(provider = LLMProvider.Google))
        }
    }

    @Test
    fun testAvailabilityMapping() {
        assertEquals(GeminiNanoAvailability.Available, GeminiNanoAvailability.fromFeatureStatus(FeatureStatus.AVAILABLE))
        assertEquals(GeminiNanoAvailability.Downloading, GeminiNanoAvailability.fromFeatureStatus(FeatureStatus.DOWNLOADING))
        assertEquals(GeminiNanoAvailability.Downloadable, GeminiNanoAvailability.fromFeatureStatus(FeatureStatus.DOWNLOADABLE))
        assertEquals(GeminiNanoAvailability.Unavailable, GeminiNanoAvailability.fromFeatureStatus(FeatureStatus.UNAVAILABLE))
        assertEquals(GeminiNanoAvailability.Unavailable, GeminiNanoAvailability.fromFeatureStatus(99))
    }
}
