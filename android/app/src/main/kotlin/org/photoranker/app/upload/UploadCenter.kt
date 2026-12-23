package org.photoranker.app.upload

import android.content.Context
import android.content.Intent
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.photoranker.app.Graph
import org.photoranker.app.data.ImportRecord
import org.photoranker.app.data.ImportSpec
import org.photoranker.app.data.ImportState
import org.photoranker.app.source.ContentFile
import org.photoranker.core.api.ShootRef
import org.photoranker.core.upload.Phase
import org.photoranker.core.upload.Progress
import org.photoranker.core.upload.Uploader
import java.time.OffsetDateTime

/**
 * Очередь отправок: по одной за раз (связь одна, и сервер считает съёмку порциями по мере
 * прихода), ход — в [progress], исполнение — в службе переднего плана [UploadService].
 */
class UploadCenter(private val context: Context, private val graph: Graph) {
    private val _progress = MutableStateFlow<Map<String, Progress>>(emptyMap())

    /** Ход текущей отправки по id; очередь и итоги — в `graph.imports`. */
    val progress: StateFlow<Map<String, Progress>> = _progress

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val lock = Mutex()
    private var current: Uploader? = null
    private var currentId: String? = null

    @Volatile
    var worker: Job? = null
        private set

    fun enqueue(spec: ImportSpec) {
        graph.imports.add(spec)
        start()
    }

    /** Поднять службу, если есть что делать (и после перезапуска приложения). */
    fun start() {
        if (graph.imports.pending().isEmpty()) return
        ContextCompat.startForegroundService(context, Intent(context, UploadService::class.java))
    }

    fun pause(id: String) {
        if (currentId == id) current?.control?.pause()
    }

    fun resume(id: String) {
        if (currentId == id) current?.control?.resume()
        else if (graph.imports.get(id)?.state == ImportState.QUEUED) start()
    }

    fun cancel(id: String) {
        if (currentId == id) {
            current?.control?.cancel()
        } else {
            graph.imports.update(id) { it.copy(state = ImportState.CANCELLED, finishedAt = now()) }
        }
    }

    fun isPaused(id: String): Boolean = currentId == id && current?.control?.isPaused == true

    /** Исполнить всю очередь; возвращается, когда она пуста. Зовёт служба. */
    suspend fun runAll(onProgress: (ImportRecord, Progress) -> Unit) {
        lock.withLock {
            while (true) {
                val next = graph.imports.pending().firstOrNull() ?: break
                runOne(next, onProgress)
            }
        }
    }

    private suspend fun runOne(record: ImportRecord, onProgress: (ImportRecord, Progress) -> Unit) {
        val spec = record.spec
        val server = graph.servers.get(spec.serverId)
        if (server == null) {
            graph.imports.update(spec.id) { it.copy(state = ImportState.FAILED, message = "сервер забыт", finishedAt = now()) }
            return
        }
        val api = graph.api(server)
        val resolver = context.contentResolver
        val files = spec.items.map { ContentFile(resolver, it) }
        val shoot = spec.shootId?.let { ShootRef(id = it) } ?: ShootRef(name = spec.shootName)
        val uploader = Uploader(api, files, shoot, graph.hashCache)
        current = uploader
        currentId = spec.id
        graph.imports.update(spec.id) { it.copy(state = ImportState.RUNNING) }
        val watcher = scope.launch {
            uploader.progress.collect { p ->
                _progress.update { it + (spec.id to p) }
                onProgress(record, p)
            }
        }
        try {
            // незакрытые пакеты прошлого запуска: закрыть готовые, бросить прочие
            runCatching { Uploader.settleOpenBatches(api) }
            val report = uploader.run()
            val state = when {
                report.cancelled -> ImportState.CANCELLED
                uploader.progress.value.phase == Phase.FAILED -> ImportState.FAILED
                else -> ImportState.DONE
            }
            graph.imports.update(spec.id) {
                it.copy(state = state, report = report, message = uploader.progress.value.message, finishedAt = now())
            }
        } finally {
            watcher.cancel()
            _progress.update { it + (spec.id to uploader.progress.value) }
            current = null
            currentId = null
        }
    }

    private fun now(): String = OffsetDateTime.now().toString()
}
