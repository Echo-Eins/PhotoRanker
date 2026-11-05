package org.photoranker.app.data

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.photoranker.core.pair.PairedServer
import java.io.File

/** Сопряжённые серверы и последний открытый — файл JSON в папке приложения. */
class ServerStore(context: Context) {
    @Serializable
    data class State(val servers: List<PairedServer> = emptyList(), val current: String? = null)

    private val file = File(context.applicationContext.filesDir, "servers.json")
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = true }
    private val _state = MutableStateFlow(load())
    val state: StateFlow<State> = _state

    fun get(id: String): PairedServer? = _state.value.servers.firstOrNull { it.id == id }

    fun current(): PairedServer? = _state.value.let { s -> s.servers.firstOrNull { it.id == s.current } ?: s.servers.firstOrNull() }

    fun put(server: PairedServer) {
        _state.update { s ->
            val others = s.servers.filterNot { it.id == server.id }
            s.copy(servers = listOf(server) + others, current = server.id)
        }
        save()
    }

    fun setCurrent(id: String) {
        _state.update { it.copy(current = id) }
        save()
    }

    fun remove(id: String) {
        _state.update { s ->
            val left = s.servers.filterNot { it.id == id }
            s.copy(servers = left, current = if (s.current == id) left.firstOrNull()?.id else s.current)
        }
        save()
    }

    /** Сервер сменил адрес (нашёлся по mDNS с тем же id и отпечатком). */
    fun moved(id: String, url: String) {
        _state.update { s -> s.copy(servers = s.servers.map { if (it.id == id) it.copy(url = url) else it }) }
        save()
    }

    private fun load(): State = runCatching {
        if (file.exists()) json.decodeFromString(State.serializer(), file.readText()) else State()
    }.getOrDefault(State())

    @Synchronized
    private fun save() {
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(json.encodeToString(State.serializer(), _state.value))
        if (!tmp.renameTo(file)) {
            file.delete()
            tmp.renameTo(file)
        }
    }
}
