package org.photoranker.app

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.CompositionLocalProvider
import kotlinx.coroutines.flow.MutableStateFlow
import org.photoranker.app.ui.AppNav
import org.photoranker.app.ui.theme.PhotoRankerTheme
import org.photoranker.core.pair.PairLink

class MainActivity : ComponentActivity() {
    /** Ссылка сопряжения, пришедшая намерением (QR-сканер системы, другая программа). */
    private val pairLinks = MutableStateFlow<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        // ссылка из намерения — один раз: при пересоздании (поворот, смена языка) Android
        // отдаёт то же намерение снова, а код сопряжения уже использован
        if (savedInstanceState == null) pairLinks.value = linkOf(intent)
        val graph = PhotoRankerApp.graph(this)
        setContent {
            CompositionLocalProvider(LocalGraph provides graph) {
                PhotoRankerTheme {
                    AppNav(pairLinks = pairLinks)
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        PhotoRankerApp.graph(this).uploads.start()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        linkOf(intent)?.let { pairLinks.value = it }
    }

    private fun linkOf(intent: Intent?): String? {
        val data = intent?.dataString ?: return null
        return if (PairLink.isPairLink(data)) data else null
    }
}
