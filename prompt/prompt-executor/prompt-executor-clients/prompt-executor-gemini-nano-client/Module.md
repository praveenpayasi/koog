# Module prompt-executor-gemini-nano-client

## Gemini Nano on Android (AICore)

Provides an `LLMClient` that runs Gemini Nano on-device through Android AICore, using the
[ML Kit GenAI Prompt API](https://developers.google.com/ml-kit/genai/prompt/android).

Unlike the LiteRT client, no model file is bundled or pushed to the device: AICore owns, downloads and
updates the model. Inference runs on-device, so prompts are not sent to a cloud LLM API.

### Prerequisites

- Android `minSdk` 26 or higher.
- A device supported by AICore (see the
  [ML Kit GenAI device list](https://developers.google.com/ml-kit/genai#prompt-device)). Emulators and devices with an
  unlocked bootloader are not supported.
- Use of ML Kit GenAI APIs is subject to the
  [ML Kit GenAI terms](https://developers.google.com/ml-kit/genai/terms) and
  [Generative AI Prohibited Use Policy](https://policies.google.com/terms/generative-ai/use-policy).

---

### 1. Pick a model

| Model                             | ML Kit config            |
|-----------------------------------|--------------------------|
| `GeminiNanoLLModels.Full`         | Stable release, `FULL`   |
| `GeminiNanoLLModels.Fast`         | Stable release, `FAST`   |
| `GeminiNanoLLModels.FullPreview`  | Preview release, `FULL`  |
| `GeminiNanoLLModels.FastPreview`  | Preview release, `FAST`  |

The concrete model is selected by AICore. Input and output share a small context window (typically about 4,000
tokens).

---

### 2. Check availability and download the model

```kotlin
val client = GeminiNanoLLMClient(GeminiNanoClientConfig(defaultModel = GeminiNanoLLModels.Full))

val nanoReady = when (client.checkAvailability()) {
    GeminiNanoAvailability.Available -> true
    GeminiNanoAvailability.Downloadable,
    GeminiNanoAvailability.Downloading -> try {
        client.download().collect { status ->
            when (status) {
                is GeminiNanoDownloadStatus.Started -> println("Downloading ${status.bytesToDownload} bytes")
                is GeminiNanoDownloadStatus.Progress -> println("Downloaded ${status.totalBytesDownloaded} bytes")
                GeminiNanoDownloadStatus.Completed -> println("Download finished")
            }
        }
        client.checkAvailability() == GeminiNanoAvailability.Available
    } catch (e: LLMClientException) {
        false // e.cause is ML Kit's GenAiException
    }
    // May be temporary (e.g. right after boot): use another client for now and check again later
    GeminiNanoAvailability.Unavailable -> false
}

// Optional: load the model ahead of the first request to reduce latency
if (nanoReady) client.warmup()
```

`download()` returns a cold flow: the download starts when it is collected, and a failed download is thrown as
`LLMClientException`. ML Kit can emit `Completed` even when the model stays unavailable (seen on a device without
AICore), so check availability again after the download.

---

### 3. Run the client

```kotlin
val executor = MultiLLMPromptExecutor(client)

val agent = AIAgent(
    promptExecutor = executor,
    llmModel = GeminiNanoLLModels.Full,
    // ... your agent configuration (without tools)
)

agent.run("Your prompt here")
```

Or call the executor directly, including streaming:

```kotlin
val prompt = prompt("summary") {
    system("Summarize the text in one sentence.")
    user(longText)
}

executor.executeStreaming(prompt, GeminiNanoLLModels.Full).collect { frame -> /* ... */ }
```

---

### Parameters

`LLMParams.temperature` (0.0–1.0), `LLMParams.maxTokens` and `LLMParams.numberOfChoices` (1–8, used by
`executeMultipleChoices`) are mapped to the ML Kit request. Additional sampling options are read from
`LLMParams.additionalProperties` (keys are available as constants in `GeminiNanoParamKeys`):

| Key              | Type    | Description                                        |
|------------------|---------|----------------------------------------------------|
| `topK`           | Int     | Number of top tokens to sample from (> 0)          |
| `topP`           | Double  | Nucleus-sampling threshold (0.0–1.0)               |
| `seed`           | Int     | Random seed (>= 0, `0` means random)               |
| `enableThinking` | Boolean | Enables thinking mode on models that support it    |

Thoughts returned in thinking mode are exposed as `MessagePart.Reasoning` (or reasoning stream frames). Reasoning
tokens count toward `maxTokens`: if it is too low, reasoning can use up the limit and the response finishes with
`MAX_TOKENS` before any visible text is produced.

---

### Limitations

- Tools, attachments, structured output (`LLMParams.schema`) and moderation are not supported yet. Passing tools or
  a prompt that contains tool calls, tool results or attachments fails before any request is sent to AICore.
- Inference is only allowed while the app is in the foreground, and AICore applies a per-app quota.
- ML Kit errors (for example `BUSY`, `BACKGROUND_USE_BLOCKED` or `PER_APP_BATTERY_USE_QUOTA_EXCEEDED`) are rethrown as
  `LLMClientException`; the original `GenAiException` (with `errorCode` and `retryDelay`) is available as the cause.
