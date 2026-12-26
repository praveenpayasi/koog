package ai.koog.prompt.executor.clients.gemininano

/**
 * Progress of a Gemini Nano model download started with [GeminiNanoLLMClient.download].
 *
 * A failed download is not reported as a status: the download flow throws
 * [ai.koog.prompt.executor.clients.LLMClientException] with ML Kit's `GenAiException` as the cause.
 */
public sealed interface GeminiNanoDownloadStatus {
    /** AICore started downloading [bytesToDownload] bytes. */
    public data class Started(val bytesToDownload: Long) : GeminiNanoDownloadStatus

    /** [totalBytesDownloaded] bytes have been downloaded so far. */
    public data class Progress(val totalBytesDownloaded: Long) : GeminiNanoDownloadStatus

    /** The model is downloaded and ready for inference. */
    public data object Completed : GeminiNanoDownloadStatus
}
