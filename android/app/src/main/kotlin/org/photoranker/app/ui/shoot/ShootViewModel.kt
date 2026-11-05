package org.photoranker.app.ui.shoot

import androidx.lifecycle.ViewModel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.photoranker.app.Graph
import org.photoranker.app.data.ShootRepo
import org.photoranker.core.manifest.Filter
import org.photoranker.core.pair.PairedServer

/** Экран съёмки держит общий [ShootRepo] подключённым, пока открыт. */
class ShootViewModel(graph: Graph, serverId: String, shootId: String) : ViewModel() {
    val server: PairedServer? = graph.servers.get(serverId)
    val repo: ShootRepo? = server?.let { graph.shoot(it, shootId) }
    val state: StateFlow<ShootRepo.State>? get() = repo?.state

    private val _filter = MutableStateFlow(Filter.ALL)
    val filter: StateFlow<Filter> = _filter

    init {
        repo?.attach()
    }

    fun setFilter(f: Filter) {
        _filter.value = f
    }

    /** Переключатель: тот же выбор второй раз — снять. */
    fun choose(photoId: String, current: String?, choice: String) {
        if (current == choice) repo?.decide(photoId, null, clear = true, rating = null) else repo?.decide(photoId, choice, clear = false, rating = null)
    }

    fun rate(photoId: String, stars: Int) {
        repo?.decide(photoId, null, clear = false, rating = stars)
    }

    override fun onCleared() {
        repo?.detach()
    }
}
