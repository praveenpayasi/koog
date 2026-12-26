import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "ai.koog.e2e.gemininano"
    compileSdk = 36

    defaultConfig {
        applicationId = "ai.koog.e2e.gemininano"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildFeatures.compose = true

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging.resources.excludes += setOf(
        "META-INF/INDEX.LIST",
        "META-INF/DEPENDENCIES",
        "META-INF/LICENSE*",
        "META-INF/NOTICE*",
        "META-INF/AL2.0",
        "META-INF/LGPL2.1",
        "META-INF/io.netty.versions.properties",
    )
}

kotlin {
    compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
}

configurations.configureEach {
    resolutionStrategy.eachDependency {
        // The locally published module points at 1.5.0-SNAPSHOT siblings; the released 1.5.0 sources are identical.
        if (requested.group == "ai.koog" && requested.version == "1.5.0-SNAPSHOT") {
            useVersion("1.5.0")
            because("Branch base is source-identical to the 1.5.0 release")
        }
    }
}

dependencies {
    implementation("ai.koog:prompt-executor-gemini-nano-client-android:1.5.0-beta-SNAPSHOT")
    implementation("ai.koog:agents-core:1.5.0")
    implementation("ai.koog:prompt-executor-model:1.5.0")

    implementation(platform("androidx.compose:compose-bom:2025.08.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.2")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.2")

    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test:core:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
}
