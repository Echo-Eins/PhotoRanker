// Версии плагинов — в gradle/libs.versions.toml. Kotlin для Android компилирует сам AGP 9
// (built-in Kotlin): плагин org.jetbrains.kotlin.android не применяется; версию компилятора
// задаёт объявленный здесь org.jetbrains.kotlin.jvm (он же собирает :core).
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.jvm) apply false
    alias(libs.plugins.kotlin.serialization) apply false
    alias(libs.plugins.kotlin.compose) apply false
}
