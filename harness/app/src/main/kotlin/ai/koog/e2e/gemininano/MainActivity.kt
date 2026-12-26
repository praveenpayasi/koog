package ai.koog.e2e.gemininano

import android.app.Application
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class DeviceInfo(val device: String, val os: String, val soc: String, val aiCore: String)

data class UiState(
    val device: DeviceInfo,
    val running: Boolean = false,
    val nanoFull: String = "not checked yet",
    val results: List<ScenarioResult> = emptyList(),
) {
    val total: Int get() = NanoScenarios.all.size
    fun count(status: Status): Int = results.count { it.status == status }
}

class E2eViewModel(application: Application) : AndroidViewModel(application) {

    private val _state = MutableStateFlow(UiState(device = readDeviceInfo(application)))
    val state: StateFlow<UiState> = _state.asStateFlow()

    fun runAll() {
        if (_state.value.running) return
        viewModelScope.launch {
            _state.update { it.copy(running = true, results = emptyList()) }
            val env = NanoE2eEnv()
            Log.i(TAG, "=== Run started on ${_state.value.device} ===")
            for (scenario in NanoScenarios.all) {
                val result = NanoScenarios.run(scenario, env)
                _state.update { it.copy(results = it.results + result, nanoFull = env.availabilitySummary()) }
            }
            val done = _state.updateAndGet { it.copy(running = false) }
            Log.i(TAG, "=== Summary: PASS=${done.count(Status.PASS)} FAIL=${done.count(Status.FAIL)} BLOCKED=${done.count(Status.BLOCKED)} of ${done.total} ===")
            writeReport(done)
        }
    }

    private suspend fun writeReport(state: UiState) = withContext(Dispatchers.IO) {
        val report = buildString {
            appendLine("device\t${state.device}")
            appendLine("nanoFull\t${state.nanoFull}")
            state.results.forEach { r ->
                appendLine(listOf(r.id, r.status, r.path.label, "${r.durationMs} ms", r.title, r.detail.replace("\n", " ⏎ ")).joinToString("\t"))
            }
        }
        File(getApplication<Application>().filesDir, "e2e-report.tsv").writeText(report)
    }

    private fun MutableStateFlow<UiState>.updateAndGet(transform: (UiState) -> UiState): UiState {
        update(transform)
        return value
    }
}

private fun readDeviceInfo(app: Application): DeviceInfo {
    val aiCore = try {
        val info = app.packageManager.getPackageInfo("com.google.android.aicore", 0)
        "installed (${info.versionName})"
    } catch (e: PackageManager.NameNotFoundException) {
        "NOT installed"
    }
    val soc = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE
    return DeviceInfo(
        device = "${Build.MANUFACTURER} ${Build.MODEL}",
        os = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
        soc = soc,
        aiCore = aiCore,
    )
}

class MainActivity : ComponentActivity() {

    private val viewModel: E2eViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null && intent.getBooleanExtra(EXTRA_AUTORUN, true)) viewModel.runAll()
        setContent {
            MaterialTheme {
                Surface(Modifier.fillMaxSize()) {
                    val state by viewModel.state.collectAsStateWithLifecycle()
                    E2eScreen(state, onRun = viewModel::runAll)
                }
            }
        }
    }

    companion object {
        const val EXTRA_AUTORUN = "autorun"
    }
}

private val PassGreen = Color(0xFF1B873F)
private val FailRed = Color(0xFFC62828)
private val BlockedAmber = Color(0xFF9A6700)

private fun Status.color() = when (this) {
    Status.PASS -> PassGreen
    Status.FAIL -> FailRed
    Status.BLOCKED -> BlockedAmber
}

@Composable
private fun E2eScreen(state: UiState, onRun: () -> Unit) {
    LazyColumn(
        modifier = Modifier.fillMaxSize().safeDrawingPadding().testTag("results"),
        verticalArrangement = Arrangement.spacedBy(6.dp),
        contentPadding = androidx.compose.foundation.layout.PaddingValues(10.dp),
    ) {
        item { Header(state, onRun) }
        state.results.groupBy { it.group }.forEach { (group, results) ->
            item(key = group) {
                Text(group, fontWeight = FontWeight.Bold, fontSize = 13.sp, modifier = Modifier.padding(top = 6.dp))
            }
            items(results, key = { it.id }) { ResultCard(it) }
        }
    }
}

@Composable
private fun Header(state: UiState, onRun: () -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFEFF3FA))) {
        Column(Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text("Koog × Gemini Nano — device E2E", fontWeight = FontWeight.Bold, fontSize = 16.sp)
            Text("prompt-executor-gemini-nano-client 1.5.0-beta-SNAPSHOT · ML Kit genai-prompt 1.0.0", fontSize = 11.sp)
            Text("${state.device.device} · ${state.device.os}", fontSize = 12.sp)
            Text("SoC ${state.device.soc} · AICore: ${state.device.aiCore}", fontSize = 12.sp)
            Text("checkAvailability(Full): ${state.nanoFull}", fontSize = 12.sp, fontWeight = FontWeight.Medium)
            Row(verticalAlignment = Alignment.CenterVertically) {
                StatusCount("PASS", state.count(Status.PASS), PassGreen)
                StatusCount("FAIL", state.count(Status.FAIL), FailRed)
                StatusCount("BLOCKED", state.count(Status.BLOCKED), BlockedAmber)
                Text("${state.results.size}/${state.total} run", fontSize = 12.sp)
                Spacer(Modifier.weight(1f))
                Button(onClick = onRun, enabled = !state.running) { Text(if (state.running) "Running…" else "Run all") }
            }
            if (state.running) LinearProgressIndicator(progress = { state.results.size / state.total.toFloat() }, modifier = Modifier.fillMaxWidth())
        }
    }
}

@Composable
private fun StatusCount(label: String, count: Int, color: Color) {
    Text(
        "$label $count",
        color = Color.White,
        fontSize = 12.sp,
        fontWeight = FontWeight.Bold,
        modifier = Modifier.padding(end = 6.dp).background(color, RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp),
    )
}

@Composable
private fun ResultCard(result: ScenarioResult) {
    Card(colors = CardDefaults.cardColors(containerColor = Color.White), elevation = CardDefaults.cardElevation(1.dp)) {
        Column(Modifier.padding(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    result.status.name,
                    color = Color.White,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.background(result.status.color(), RoundedCornerShape(4.dp)).padding(horizontal = 5.dp, vertical = 1.dp),
                )
                Spacer(Modifier.width(6.dp))
                Text("${result.id} · ${result.title}", fontWeight = FontWeight.SemiBold, fontSize = 13.sp, modifier = Modifier.weight(1f))
            }
            Text("${result.path.label} · ${result.durationMs} ms", fontSize = 10.sp, color = Color.Gray)
            Text(result.detail, fontFamily = FontFamily.Monospace, fontSize = 10.sp, lineHeight = 13.sp)
        }
    }
}
