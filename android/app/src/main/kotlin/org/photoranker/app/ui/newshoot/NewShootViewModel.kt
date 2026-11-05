package org.photoranker.app.ui.newshoot

import android.content.ContentResolver
import android.content.Intent
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.photoranker.app.Graph
import org.photoranker.app.data.ImportSpec
import org.photoranker.app.data.SourceItem
import org.photoranker.app.source.MediaSource
import org.photoranker.app.source.TreeSource
import java.time.LocalDate
import java.time.OffsetDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.UUID

enum class SourceMode { GALLERY, FOLDER }

class NewShootViewModel(private val graph: Graph, private val serverId: String, private val addToShootId: String?) : ViewModel() {
    data class State(
        val mode: SourceMode = SourceMode.GALLERY,
        val permitted: Boolean = false,
        val albums: List<MediaSource.Album> = emptyList(),
        val albumsLoaded: Boolean = false,
        val selected: Set<String> = emptySet(),
        val from: LocalDate? = null,
        val to: LocalDate? = null,
        val treeUri: Uri? = null,
        val treeName: String? = null,
        val items: List<SourceItem> = emptyList(),
        val counting: Boolean = false,
        val name: String = "",
        val nameEdited: Boolean = false,
        val error: String? = null,
        val started: Boolean = false,
    ) {
        val bytes: Long get() = items.sumOf { it.size }
        val canSubmit: Boolean get() = items.isNotEmpty() && !counting && (addTo || name.isNotBlank())
        val addTo: Boolean = false
    }

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state
    private var counter: Job? = null

    fun setMode(mode: SourceMode) {
        _state.update { it.copy(mode = mode, items = emptyList(), error = null) }
        recount()
    }

    fun permissionGranted(resolver: ContentResolver) {
        _state.update { it.copy(permitted = true) }
        loadAlbums(resolver)
    }

    fun loadAlbums(resolver: ContentResolver) {
        viewModelScope.launch {
            val albums = runCatching { MediaSource.albums(resolver) }.getOrElse {
                _state.update { s -> s.copy(error = it.message) }
                emptyList()
            }
            _state.update { it.copy(albums = albums, albumsLoaded = true) }
            // по умолчанию — камера, если есть; иначе первый альбом
            if (_state.value.selected.isEmpty() && albums.isNotEmpty()) {
                val camera = albums.firstOrNull { it.name.equals("Camera", true) || it.name.equals("Камера", true) } ?: albums.first()
                _state.update { it.copy(selected = setOf(camera.bucketId)) }
            }
            recount(resolver)
        }
    }

    fun toggleAlbum(resolver: ContentResolver, bucketId: String) {
        _state.update { s -> s.copy(selected = if (bucketId in s.selected) s.selected - bucketId else s.selected + bucketId) }
        recount(resolver)
    }

    fun setRange(resolver: ContentResolver, from: LocalDate?, to: LocalDate?) {
        _state.update { it.copy(from = from, to = to) }
        recount(resolver)
    }

    fun pickTree(resolver: ContentResolver, uri: Uri) {
        runCatching {
            resolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        _state.update { it.copy(treeUri = uri, treeName = null, items = emptyList(), counting = true, error = null) }
        viewModelScope.launch {
            try {
                val scan = TreeSource.scan(resolver, uri)
                _state.update { s ->
                    s.copy(items = scan.items, treeName = scan.name, counting = false, name = if (s.nameEdited) s.name else defaultName(scan.name))
                }
            } catch (e: Exception) {
                _state.update { it.copy(counting = false, error = e.message ?: e.javaClass.simpleName) }
            }
        }
    }

    fun setName(name: String) = _state.update { it.copy(name = name, nameEdited = true) }

    private fun recount(resolver: ContentResolver? = null) {
        counter?.cancel()
        val s = _state.value
        if (s.mode != SourceMode.GALLERY || resolver == null) return
        counter = viewModelScope.launch {
            _state.update { it.copy(counting = true) }
            delay(150)
            val zone = ZoneId.systemDefault()
            val fromMs = s.from?.atStartOfDay(zone)?.toInstant()?.toEpochMilli()
            val toMs = s.to?.plusDays(1)?.atStartOfDay(zone)?.toInstant()?.toEpochMilli()
            val items = runCatching { MediaSource.items(resolver, s.selected.takeIf { it.isNotEmpty() }, fromMs, toMs) }
                .getOrElse { emptyList() }
            _state.update { st ->
                val album = st.albums.filter { it.bucketId in st.selected }
                val base = if (album.size == 1) album[0].name else "Галерея"
                st.copy(items = items, counting = false, name = if (st.nameEdited) st.name else defaultName(base))
            }
        }
    }

    private fun defaultName(base: String): String =
        "$base · " + LocalDate.now().format(DateTimeFormatter.ofPattern("d MMM yyyy"))

    /** В очередь отправок; служба подхватит сама. */
    fun submit() {
        val s = _state.value
        if (s.items.isEmpty()) return
        val label = when (s.mode) {
            SourceMode.GALLERY -> "Галерея · " + s.albums.filter { it.bucketId in s.selected }.joinToString { it.name }.ifEmpty { "все" }
            SourceMode.FOLDER -> "Папка · " + (s.treeName ?: "")
        }
        val spec = ImportSpec(
            id = UUID.randomUUID().toString(),
            serverId = serverId,
            shootName = s.name.trim().ifEmpty { defaultName("Съёмка") },
            shootId = addToShootId,
            sourceLabel = label,
            items = s.items,
            createdAt = OffsetDateTime.now().toString(),
        )
        graph.uploads.enqueue(spec)
        _state.update { it.copy(started = true) }
    }
}
