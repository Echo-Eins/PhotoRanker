// Приложение PhotoRanker для Android (docs/ANDROID.md): ядро на чистом Kotlin (:core) и
// оболочка на Compose (:app). Сборка — Gradle wrapper, Android SDK — local.properties.
pluginManagement {
    repositories {
        google {
            content {
                includeGroupByRegex("com\\.android.*")
                includeGroupByRegex("com\\.google.*")
                includeGroupByRegex("androidx.*")
            }
        }
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "photoranker-android"

include(":core", ":app")
