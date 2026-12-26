package ai.koog.e2e.gemininano

import android.content.Intent
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.rules.ActivityScenarioRule
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertNotEquals
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.Parameterized

/**
 * Runs every scenario on the connected device while [MainActivity] is in the foreground,
 * because AICore rejects background inference with BACKGROUND_USE_BLOCKED.
 */
@RunWith(Parameterized::class)
class GeminiNanoDeviceE2ETest(private val id: String, @Suppress("unused") private val title: String) {

    @get:Rule
    val activityRule = ActivityScenarioRule<MainActivity>(
        Intent(ApplicationProvider.getApplicationContext(), MainActivity::class.java)
            .putExtra(MainActivity.EXTRA_AUTORUN, false)
    )

    @Test
    fun scenario() {
        val scenario = NanoScenarios.all.single { it.id == id }
        val result = runBlocking { NanoScenarios.run(scenario, env) }
        assumeTrue("BLOCKED: ${result.detail}", result.status != Status.BLOCKED)
        assertNotEquals(result.detail, Status.FAIL, result.status)
    }

    companion object {
        private val env = NanoE2eEnv()

        @JvmStatic
        @Parameterized.Parameters(name = "{0} {1}")
        fun data(): List<Array<String>> = NanoScenarios.all.map { arrayOf(it.id, it.title) }
    }
}
