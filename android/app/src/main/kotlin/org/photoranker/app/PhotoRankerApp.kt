package org.photoranker.app

import android.app.Application
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import androidx.compose.runtime.staticCompositionLocalOf

class PhotoRankerApp : Application() {
    lateinit var graph: Graph
        private set

    override fun onCreate() {
        super.onCreate()
        graph = Graph(this)
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_UPLOADS, getString(R.string.channel_uploads), NotificationManager.IMPORTANCE_LOW).apply {
                description = getString(R.string.channel_uploads_description)
                setShowBadge(false)
            },
        )
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_DONE, getString(R.string.channel_done), NotificationManager.IMPORTANCE_DEFAULT).apply {
                description = getString(R.string.channel_done_description)
            },
        )
    }

    companion object {
        const val CHANNEL_UPLOADS = "uploads"
        const val CHANNEL_DONE = "done"

        fun graph(context: Context): Graph = (context.applicationContext as PhotoRankerApp).graph
    }
}

val LocalGraph = staticCompositionLocalOf<Graph> { error("Graph не предоставлен") }
