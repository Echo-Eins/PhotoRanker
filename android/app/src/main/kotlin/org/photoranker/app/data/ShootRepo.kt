package org.photoranker.app.data

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.DecisionIn
import org.photoranker.core.api.Job as ServerJob
import org.photoranker.core.api.ServerEvent
import org.photoranker.core.api.events
import org.photoranker.core.manifest.Manifest
import org.photoranker.core.manifest.apply
import org.photoranker.core.manifest.withUserChoice
import java.time.OffsetDateTime

/**
 * Съёмка на телефоне: манифест с разницей по ревизии, решения с немедленным применением и
 * задания сервера по событиям. Один на (сервер, съёмка): сетка и просмотр кадра делят его.
 */
class ShootRepo(private val api: Api, val shootId: String) {
    data class State(
        val manifest: Manifest? = null,
        val loading: Boolean = false,
        val error: String? = null,
        /** Токен отозван: нужно сопряжение заново. */
        val unauthorized: Boolean = false,
        /** Незаконченные задания этой съёмки: анализ, пересчёт. */
        val jobs: Map<Long, ServerJob> = emptyMap(),
        val connected: Boolean = false,
    ) {
        val analyzing: ServerJob? get() = jobs.values.firstOrNull { it.kind == "analyze" && !it.finished }
            ?: jobs.values.firstOrNull { !it.finished }
    }

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val lock = Mutex()
    private var etag: String? = null
    private var listener: Job? = null
    private var subscribers = 0

    /** Пока экран открыт: события сервера → разница манифеста и ход заданий. */
    @Synchronized
    fun attach() {
        subscribers++
        if (listener?.isActive != true) listener = scope.launch { listen() }
        if (_state.value.manifest == null) refresh()
    }

    @Synchronized
    fun detach() {
        subscribers--
        if (subscribers <= 0) {
            subscribers = 0
            listener?.cancel()
            listener = null
        }
    }

    fun refresh(full: Boolean = false) {
        scope.launch { load(full) }
    }

    private suspend fun load(full: Boolean) = lock.withLock {
        val have = _state.value.manifest
        _state.update { it.copy(loading = true, error = null) }
        try {
            val since = if (full) null else have?.revision
            val fetch = api.manifest(shootId, since, if (since == null) etag else null)
            val m = fetch.manifest
            if (m != null) {
                val merged = if (have != null && m.isDelta) {
                    runCatching { have.apply(m) }.getOrElse { api.manifest(shootId).manifest!! }
                } else {
                    m
                }
                if (!m.isDelta) etag = fetch.etag
                _state.update { it.copy(manifest = merged, loading = false, unauthorized = false) }
            } else {
                _state.update { it.copy(loading = false) }
            }
        } catch (e: ApiError) {
            _state.update { it.copy(loading = false, error = e.message, unauthorized = e.unauthorized) }
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            _state.update { it.copy(loading = false, error = e.message ?: e.javaClass.simpleName) }
        }
    }

    private suspend fun listen() {
        try {
            api.events().collect { e -> onEvent(e) }
        } catch (e: ApiError) {
            _state.update { it.copy(error = e.message, unauthorized = e.unauthorized, connected = false) }
        }
    }

    private suspend fun onEvent(e: ServerEvent) {
        when (e.type) {
            ServerEvent.CONNECTED -> {
                _state.update { it.copy(connected = true) }
                load(false) // сверить состояние на каждом подключении
                runCatching { api.jobs() }.getOrNull()?.let { jobs -> _state.update { s -> s.copy(jobs = jobs.filter { it.shootId == shootId && !it.finished }.associateBy { it.id }) } }
            }
            ServerEvent.DISCONNECTED -> _state.update { it.copy(connected = false) }
            ServerEvent.RESET -> load(true)
            "revision" -> {
                val o = e.data.jsonObject
                if (o["shoot_id"]?.jsonPrimitive?.content == shootId) {
                    val rev = o["revision"]?.jsonPrimitive?.longOrNull
                    if (rev == null || rev != _state.value.manifest?.revision) {
                        delay(300) // несколько ревизий подряд — одна разница
                        load(false)
                    }
                }
            }
            "job" -> {
                val job = runCatching { org.photoranker.core.api.JSON.decodeFromJsonElement(ServerJob.serializer(), e.data) }.getOrNull() ?: return
                if (job.shootId != shootId) return
                _state.update { s ->
                    val jobs = s.jobs.toMutableMap()
                    if (job.finished) jobs.remove(job.id) else jobs[job.id] = job
                    s.copy(jobs = jobs)
                }
                if (job.finished) load(false)
            }
        }
    }

    /** Решение пользователя: на экране сразу, на сервер следом; ошибка — откат разницей. */
    fun decide(photoId: String, choice: String?, clear: Boolean, rating: Int?) {
        val at = OffsetDateTime.now().toString()
        _state.update { s -> s.copy(manifest = s.manifest?.withUserChoice(photoId, choice, rating, at)) }
        scope.launch {
            try {
                api.decide(shootId, listOf(DecisionIn(photoId, choice = choice, clearChoice = clear, rating = rating)))
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message, unauthorized = e.unauthorized) }
                load(true)
            }
        }
    }

    /** Цветная метка: null — снять. */
    fun setColor(photoId: String, color: String?) {
        _state.update { s ->
            s.copy(manifest = s.manifest?.let { m -> m.copy(photos = m.photos.map { p -> if (p.photoId == photoId) p.copy(decision = p.decision.copy(color = color)) else p }) })
        }
        scope.launch {
            try {
                api.decide(shootId, listOf(DecisionIn(photoId, color = color, clearColor = color == null)))
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message, unauthorized = e.unauthorized) }
                load(true)
            }
        }
    }

    fun setKeywords(photoId: String, keywords: List<String>) {
        _state.update { s ->
            s.copy(manifest = s.manifest?.let { m -> m.copy(photos = m.photos.map { p -> if (p.photoId == photoId) p.copy(keywords = keywords) else p }) })
        }
        scope.launch {
            try {
                api.setKeywords(shootId, photoId, keywords)
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message, unauthorized = e.unauthorized) }
                load(true)
            }
        }
    }

    /** Правка серий; возвращает номера правок для отмены. Пересчёт — заданием сервера, по событию. */
    suspend fun mergeSeries(seriesId: String, into: String): List<Long> = api.mergeGroups(seriesId, into)

    suspend fun splitSeries(seriesId: String, photos: List<String>): List<Long> = api.splitGroup(seriesId, photos)

    suspend fun undo(edits: List<Long>) {
        for (id in edits) api.undoEdit(id)
    }

    fun clearError() = _state.update { it.copy(error = null) }
}
