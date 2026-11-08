package org.photoranker.app.data

import android.content.Context
import androidx.core.content.edit
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** Режим разработчика: журнал решений в кадре и в съёмке (ANDROID.md, раздел 5в). Один на
 *  приложение; включается на экране «Сервер». */
class DevMode(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val _on = MutableStateFlow(prefs.getBoolean("dev", false))
    val on: StateFlow<Boolean> = _on

    fun set(value: Boolean) {
        prefs.edit { putBoolean("dev", value) }
        _on.value = value
    }
}
