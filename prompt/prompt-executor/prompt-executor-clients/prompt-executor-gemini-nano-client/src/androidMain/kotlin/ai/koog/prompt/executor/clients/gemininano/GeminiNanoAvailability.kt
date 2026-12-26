package ai.koog.prompt.executor.clients.gemininano

import com.google.mlkit.genai.common.FeatureStatus

/**
 * Availability of a Gemini Nano model on the current device, as reported by Android AICore.
 */
public enum class GeminiNanoAvailability {
    /**
     * The model cannot be used right now (e.g. unsupported hardware, emulator, unlocked bootloader).
     *
     * This may be temporary — for example right after boot, before AICore fetched its configuration —
     * so fall back gracefully and check again later instead of treating it as permanent.
     */
    Unavailable,

    /** The device supports the model but it must be downloaded first (see [GeminiNanoLLMClient.download]). */
    Downloadable,

    /** The model is currently being downloaded by AICore. */
    Downloading,

    /** The model is ready for inference. */
    Available,
    ;

    internal companion object {
        /** Maps ML Kit's `FeatureStatus` value; unknown values are treated as [Unavailable]. */
        fun fromFeatureStatus(status: Int): GeminiNanoAvailability = when (status) {
            FeatureStatus.AVAILABLE -> Available
            FeatureStatus.DOWNLOADING -> Downloading
            FeatureStatus.DOWNLOADABLE -> Downloadable
            else -> Unavailable
        }
    }
}
