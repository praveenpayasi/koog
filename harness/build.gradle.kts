// Same toolchain as the Koog repository (AGP 8.12.3, Kotlin 2.4.21) so Koog 1.5.0 metadata is read by the same compiler.
plugins {
    id("com.android.application") version "8.12.3" apply false
    id("org.jetbrains.kotlin.android") version "2.4.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
}
