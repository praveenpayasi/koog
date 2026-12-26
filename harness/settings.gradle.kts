rootProject.name = "koog-nano-e2e"

pluginManagement {
    repositories {
        google()
        gradlePluginPortal()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        // Only the locally built Gemini Nano module comes from mavenLocal; everything else is a released artifact.
        mavenLocal {
            content { includeModuleByRegex("ai\\.koog", "prompt-executor-gemini-nano-client.*") }
        }
        google()
        mavenCentral()
    }
}

include(":app")
