import ai.koog.gradle.publish.maven.Publishing.publishToMaven

val isBeta by extra(true)

plugins {
    id("ai.kotlin.multiplatform")
}

group = rootProject.group
version = rootProject.version

kotlin {
    sourceSets {
        androidMain {
            dependencies {
                api(project(":prompt:prompt-executor:prompt-executor-clients"))
                api(project(":prompt:prompt-llm"))
                // GenAiException (with errorCode and retryDelay) is exposed as the cause of LLMClientException.
                api(libs.android.mlkit.genai.prompt)
                implementation(libs.kotlinx.serialization.json)
            }
        }

        androidUnitTest {
            dependencies {
                implementation(project(":test-utils"))
            }
        }
    }

    explicitApi()
}

android {
    defaultConfig {
        // ML Kit GenAI Prompt API requires API level 26+.
        minSdk = 26
    }
}

publishToMaven()
