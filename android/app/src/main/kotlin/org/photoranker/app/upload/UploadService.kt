package org.photoranker.app.upload

import android.app.Notification
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.lifecycle.LifecycleService
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import org.photoranker.app.MainActivity
import org.photoranker.app.PhotoRankerApp
import org.photoranker.app.R
import org.photoranker.app.data.ImportRecord
import org.photoranker.app.util.Format
import org.photoranker.core.upload.Phase
import org.photoranker.core.upload.Progress

/**
 * Служба переднего плана: отправка идёт часами, система не должна её убить; уведомление
 * показывает ход (не чаще раза в секунду), по окончании — отдельное «готово».
 */
class UploadService : LifecycleService() {
    private var work: Job? = null
    private var lastNotified = 0L

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        startForeground(notification(getString(R.string.upload_preparing), null, 0f, false))
        if (work?.isActive != true) {
            work = lifecycleScope.launch {
                val graph = PhotoRankerApp.graph(this@UploadService)
                try {
                    graph.uploads.runAll { record, p -> onProgress(record, p) }
                } finally {
                    ServiceCompat.stopForeground(this@UploadService, ServiceCompat.STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun startForeground(n: Notification) {
        if (Build.VERSION.SDK_INT >= 34) {
            ServiceCompat.startForeground(this, ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(ID, n)
        }
    }

    private fun onProgress(record: ImportRecord, p: Progress) {
        val now = System.currentTimeMillis()
        if (!p.finished && now - lastNotified < 1000) return
        lastNotified = now
        val nm = getSystemService(NotificationManager::class.java)
        if (p.finished) {
            val text = when (p.phase) {
                Phase.DONE -> getString(R.string.upload_done_text, p.declared, p.errors.size)
                Phase.CANCELLED -> getString(R.string.upload_cancelled)
                else -> p.message ?: getString(R.string.upload_failed)
            }
            nm.notify(
                DONE_ID_BASE + record.id.hashCode().and(0xffff),
                NotificationCompat.Builder(this, PhotoRankerApp.CHANNEL_DONE)
                    .setSmallIcon(R.drawable.ic_stat_upload)
                    .setContentTitle(record.spec.shootName)
                    .setContentText(text)
                    .setContentIntent(openApp())
                    .setAutoCancel(true)
                    .build(),
            )
            return
        }
        val title = record.spec.shootName
        val line = when (p.phase) {
            Phase.HASHING -> getString(R.string.upload_hashing, p.hashed, p.files)
            Phase.PAUSED -> getString(R.string.upload_paused)
            Phase.WAITING -> p.message ?: getString(R.string.upload_waiting)
            else -> buildString {
                append(Format.bytes(p.bytesSent)).append(" / ").append(Format.bytes(p.bytesTotal - p.bytesPresent))
                if (p.speed > 0) append(" · ").append(Format.speed(p.speed))
                Format.eta(this@UploadService, p.etaSeconds)?.let { append(" · ").append(it) }
            }
        }
        nm.notify(ID, notification(title, line, p.fraction, p.phase == Phase.HASHING && p.bytesTotal == 0L))
    }

    private fun notification(title: String, text: String?, fraction: Float, indeterminate: Boolean): Notification =
        NotificationCompat.Builder(this, PhotoRankerApp.CHANNEL_UPLOADS)
            .setSmallIcon(R.drawable.ic_stat_upload)
            .setContentTitle(title)
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(1000, (fraction * 1000).toInt(), indeterminate)
            .setContentIntent(openApp())
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()

    private fun openApp(): PendingIntent = PendingIntent.getActivity(
        this,
        0,
        Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )

    private companion object {
        const val ID = 1
        const val DONE_ID_BASE = 1000
    }
}
