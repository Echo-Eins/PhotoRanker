package org.photoranker.app.ui.library

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.photoranker.app.Graph
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.JSON
import org.photoranker.core.api.ServerEvent
import org.photoranker.core.api.ShootSummary
import org.photoranker.core.api.events
import org.photoranker.core.pair.PairedServer
import org.photoranker.core.api.Job as ServerJob

class LibraryViewModel(private val graph: Graph, serverId: String) : ViewModel() {
    data class State(
        val server: PairedServer? = null,
        val shoots: List<ShootSummary> = emptyList(),
        val loading: Boolean = true,
        val error: String? = null,
        val unauthorized: Boolean = false,
        val connected: Boolean = false,
        /** Незаконченные задания по съёмкам. */
        val jobs: Map<Long, ServerJob> = emptyMap(),
    ) {
        fun jobOf(shootId: String): ServerJob? = jobs.values.filter { it.shootId == shootId && !it.finished }
            .sortedByDescending { it.state == "running" }.firstOrNull()
    }

    private val server = graph.servers.get(serverId)
    private val api: Api? = server?.let { graph.api(it) }
    private val _state = MutableStateFlow(State(server = server))
    val state: StateFlow<State> = _state
    private val lock = Mutex()
    private var pendingRefresh: Job? = null

    init {
        refresh()
        listen()
    }

    fun refresh() {
        val api = api ?: return
        viewModelScope.launch(Dispatchers.IO) {
            lock.withLock {
                _state.update { it.copy(loading = true) }
                try {
                    val shoots = api.shoots()
                    val jobs = api.jobs().filter { !it.finished }.associateBy { it.id }
                    _state.update { it.copy(shoots = shoots, jobs = jobs, loading = false, error = null, unauthorized = false) }
                } catch (e: ApiError) {
                    _state.update { it.copy(loading = false, error = e.message, unauthorized = e.unauthorized) }
                } catch (e: kotlinx.coroutines.CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update { it.copy(loading = false, error = e.message ?: e.javaClass.simpleName) }
                }
            }
        }
    }

    fun analyze(shootId: String) {
        val api = api ?: return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                api.analyze(shootId)
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message, unauthorized = e.unauthorized) }
            }
        }
    }

    fun clearError() = _state.update { it.copy(error = null) }

    fun updateLibrary(id: String, pinned: Boolean? = null, archived: Boolean? = null) {
        val api = api ?: return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                api.updateLibrary(id, pinned, archived)
                refresh()
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message, unauthorized = e.unauthorized) }
            } catch (e: java.io.IOException) {
                _state.update { it.copy(error = e.message ?: e.javaClass.simpleName) }
            }
        }
    }

    private fun listen() {
        val api = api ?: return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                api.events().collect { e ->
                    when (e.type) {
                        ServerEvent.CONNECTED -> {
                            _state.update { it.copy(connected = true) }
                            refreshSoon()
                        }
                        ServerEvent.DISCONNECTED -> _state.update { it.copy(connected = false) }
                        ServerEvent.RESET, "revision", "batch" -> refreshSoon()
                        "job" -> {
                            val job = runCatching { JSON.decodeFromJsonElement(ServerJob.serializer(), e.data) }.getOrNull() ?: return@collect
                            _state.update { s ->
                                val jobs = s.jobs.toMutableMap()
                                if (job.finished) jobs.remove(job.id) else jobs[job.id] = job
                                s.copy(jobs = jobs)
                            }
                            if (job.finished) refreshSoon()
                        }
                    }
                }
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message, unauthorized = e.unauthorized, connected = false) }
            }
        }
    }

    /** Несколько событий подряд — одно обновление списка. */
    private fun refreshSoon() {
        pendingRefresh?.cancel()
        pendingRefresh = viewModelScope.launch {
            delay(400)
            refresh()
        }
    }
}
