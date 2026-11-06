package org.photoranker.app.ui.atlas

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.LruCache
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import coil3.ImageLoader
import coil3.request.ImageRequest
import coil3.request.SuccessResult
import coil3.request.allowHardware
import coil3.size.Size
import coil3.toBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.photoranker.app.Graph
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.DecisionIn
import org.photoranker.core.api.ServerEvent
import org.photoranker.core.api.events
import org.photoranker.core.atlas.AtlasModel
import org.photoranker.core.atlas.AtlasPage
import org.photoranker.core.atlas.AtlasTexture
import org.photoranker.core.atlas.GraphLayout
import org.photoranker.core.atlas.place
import org.photoranker.core.pair.PairedServer
import java.io.File
import java.time.OffsetDateTime
import java.time.ZoneId

/**
 * Страницы миниатюр Атласа (ATLAS.md, раздел 2): сначала уменьшенные (1024², клетка 16 px),
 * полные — следом, раскодированные вдвое (2048², клетка 32 px, RGB-565: 8 МБ на страницу).
 * Файлы на диске — по версии страницы (навсегда); в памяти — не больше [MAX_FULL] полных.
 */
class PageCache(private val api: Api, private val dir: File, val texture: AtlasTexture) {
    class Page(val image: ImageBitmap, val cellPx: Int, val fitScale: Float)

    private val small = HashMap<Int, Page>()
    private val full = LinkedHashMap<Int, Page>(8, 0.75f, true)
    private val loading = HashSet<String>()
    private val lock = Mutex()
    private val _version = MutableStateFlow(0)

    /** Растёт с каждой пришедшей страницей — холст перерисовывается. */
    val version: StateFlow<Int> = _version

    fun smallPage(page: Int): Page? = synchronized(small) { small[page] }

    fun fullPage(page: Int): Page? = synchronized(full) { full[page] }

    /** Лучшее из загруженного: полная, если клетка на экране крупнее клетки уменьшенной. */
    fun best(page: Int, cellOnScreen: Float): Page? {
        if (cellOnScreen > texture.small * 1.2f) fullPage(page)?.let { return it }
        return smallPage(page) ?: fullPage(page)
    }

    suspend fun ensure(pages: List<AtlasPage>, wantFull: Set<Int>) {
        for (p in pages) {
            if (!p.ready) continue
            if (smallPage(p.page) == null) load(p, small = true)
        }
        for (p in pages) {
            if (!p.ready || p.page !in wantFull) continue
            if (fullPage(p.page) == null) load(p, small = false)
        }
    }

    private suspend fun load(p: AtlasPage, small: Boolean) {
        val key = "${p.page}-${p.version}-$small"
        lock.withLock { if (!loading.add(key)) return }
        try {
            val file = File(dir, "$key.jpg")
            if (!file.exists() || file.length() == 0L) {
                val bytes = api.bytes(api.atlasPageUrl(p.page, p.version, small))
                dir.mkdirs()
                val tmp = File(dir, "$key.part")
                tmp.writeBytes(bytes)
                tmp.renameTo(file)
            }
            val bmp = withContext(Dispatchers.IO) {
                BitmapFactory.decodeFile(
                    file.path,
                    BitmapFactory.Options().apply {
                        inSampleSize = if (small) 1 else 2
                        inPreferredConfig = Bitmap.Config.RGB_565
                    },
                )
            } ?: run {
                file.delete()
                return
            }
            val cellPx = bmp.width / texture.perRow
            val page = Page(bmp.asImageBitmap(), cellPx, cellPx.toFloat() / texture.cell)
            if (small) {
                synchronized(this.small) { this.small[p.page] = page }
            } else {
                synchronized(full) {
                    full[p.page] = page
                    while (full.size > MAX_FULL) full.remove(full.keys.first())
                }
            }
            _version.update { it + 1 }
        } catch (_: ApiError) {
            // страница ещё строится или сеть: следующий запрос попробует снова
        } catch (_: java.io.IOException) {
        } finally {
            lock.withLock { loading.remove(key) }
        }
    }

    /** Сколько страниц пропало с диска из прежних версий — чистка кэша. */
    fun prune(current: List<AtlasPage>) {
        val keep = current.flatMap { listOf("${it.page}-${it.version}-true.jpg", "${it.page}-${it.version}-false.jpg") }.toSet()
        dir.listFiles()?.forEach { if (it.name !in keep && it.name.endsWith(".jpg")) it.delete() }
    }

    companion object {
        const val MAX_FULL = 6
    }
}

/** Превью кадров для крупных клеток: не больше [BYTES] байт, не больше [PARALLEL] запросов разом. */
class PreviewCache(private val context: Context, private val loader: ImageLoader, private val api: Api) {
    class Entry(val image: ImageBitmap, val width: Int, val height: Int)

    private val cache = object : LruCache<String, Entry>(BYTES) {
        override fun sizeOf(key: String, value: Entry): Int = value.width * value.height * 4
    }
    private val inFlight = HashSet<String>()
    private val gate = Semaphore(PARALLEL)
    private val _version = MutableStateFlow(0)
    val version: StateFlow<Int> = _version

    fun get(photoId: String, size: Int): Entry? = cache.get("$photoId@$size")

    fun any(photoId: String): Entry? = cache.get("$photoId@640") ?: cache.get("$photoId@256")

    suspend fun load(photoId: String, size: Int) {
        val key = "$photoId@$size"
        synchronized(inFlight) { if (cache.get(key) != null || !inFlight.add(key)) return }
        try {
            gate.withPermit {
                val request = ImageRequest.Builder(context)
                    .data(api.previewUrl(photoId, size))
                    .size(Size(size, size))
                    .allowHardware(false)
                    .build()
                val result = loader.execute(request)
                if (result is SuccessResult) {
                    val bmp = result.image.toBitmap()
                    cache.put(key, Entry(bmp.asImageBitmap(), bmp.width, bmp.height))
                    _version.update { it + 1 }
                }
            }
        } finally {
            synchronized(inFlight) { inFlight.remove(key) }
        }
    }

    companion object {
        const val BYTES = 48 shl 20
        const val PARALLEL = 4
    }
}

/**
 * Атлас на телефоне: снимок области, раскладки (граф и вид группы), страницы и превью,
 * выбранный кадр, решения. Один на (сервер, область); экраны графа и башни делят его.
 */
class AtlasViewModel(private val graph: Graph, val server: PairedServer, val scope: String, context: Context) : ViewModel() {
    data class State(
        val model: AtlasModel? = null,
        val loading: Boolean = true,
        val error: String? = null,
        val mode: String = "similarity",
        val layout: GraphLayout.Result? = null,
        /** номер узла, в который вошли (вид группы); null — карта */
        val focus: Int? = null,
        val focusName: String = "",
        val order: String = "defects",
        val selected: Int = -1,
        val layoutBusy: Boolean = false,
        val title: String = "",
    ) {
        val available: List<org.photoranker.core.atlas.AtlasLayoutInfo> get() = model?.snapshot?.layouts ?: emptyList()
    }

    val api: Api = graph.api(server)
    val loader: ImageLoader = graph.imageLoader(server)
    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state
    val pages = PageCache(api, File(context.cacheDir, "atlas/${server.id}"), AtlasTexture())
    val previews = PreviewCache(context, loader, api)

    private var etag: String? = null
    private var simFor: String? = null
    private var listener: Job? = null
    private var layoutJob: Job? = null
    private var graphCache: Pair<String, GraphLayout.Result>? = null

    init {
        load()
        listen()
    }

    fun load() {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val (snap, tag) = api.atlas(scope, etag)
                if (snap == null) {
                    _state.update { it.copy(loading = false) }
                    return@launch
                }
                etag = tag
                var model = AtlasModel(snap)
                val key = "${snap.base}:${snap.seq}"
                val sim = if (snap.layouts.any { it.name == "similarity" && it.available }) api.atlasLayout("similarity", scope) else null
                if (sim != null && sim.size >= model.n * 3) {
                    model = model.withSim(sim)
                    simFor = key
                }
                graphCache = null
                _state.update { s ->
                    val mode = if (snap.layouts.any { it.name == s.mode && it.available }) s.mode else snap.layouts.firstOrNull { it.available }?.name ?: "quality"
                    s.copy(model = model, loading = false, error = null, mode = mode, title = titleOf(snap))
                }
                relayout()
                pages.prune(snap.pages)
                pages.ensure(snap.pages, emptySet())
            } catch (e: ApiError) {
                _state.update { it.copy(loading = false, error = e.message) }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                // сервер новее и ответил не тем, что ждём, — экран с ошибкой, а не падение
                _state.update { it.copy(loading = false, error = e.message ?: e.javaClass.simpleName) }
            }
        }
    }

    private fun titleOf(snap: org.photoranker.core.atlas.AtlasSnapshot): String =
        if (snap.shoots.size == 1) snap.shoots[0].name else ""

    fun setMode(mode: String) {
        if (_state.value.mode == mode) return
        _state.update { it.copy(mode = mode, selected = -1) }
        relayout()
    }

    fun setOrder(order: String) {
        if (_state.value.order == order) return
        _state.update { it.copy(order = order) }
        relayout()
    }

    /** Войти в узел: вид группы блоками по порядку. */
    fun enter(hub: Int) {
        val layout = _state.value.layout ?: return
        val h = layout.hubs.getOrNull(hub) ?: return
        focusMembers = h.members
        _state.update { it.copy(focus = hub, focusName = h.name, selected = -1) }
        relayout()
    }

    fun leave() {
        focusMembers = null
        _state.update { it.copy(focus = null, focusName = "", selected = -1) }
        relayout()
    }

    private var focusMembers: IntArray? = null

    fun focusMembers(): IntArray? = focusMembers

    fun select(i: Int) = _state.update { it.copy(selected = i) }

    /** Раскладка — в фоне; прежняя остаётся на экране, пока не готова новая. */
    private fun relayout() {
        val s = _state.value
        val model = s.model ?: return
        layoutJob?.cancel()
        _state.update { it.copy(layoutBusy = true) }
        layoutJob = viewModelScope.launch(Dispatchers.Default) {
            val zone = ZoneId.systemDefault().rules.getOffset(java.time.Instant.now()).totalSeconds
            val result = try {
                val members = focusMembers
                if (members != null) {
                    GraphLayout.focusLayout(model, members, s.order, 0.62, zone)
                } else {
                    val cached = graphCache
                    if (cached != null && cached.first == s.mode) cached.second
                    else GraphLayout.layout(model, s.mode).also { graphCache = s.mode to it }
                }
            } catch (e: IllegalArgumentException) {
                _state.update { it.copy(layoutBusy = false, error = e.message) }
                return@launch
            }
            _state.update { it.copy(layout = result, layoutBusy = false) }
        }
    }

    /** Съёмка кадра для решений: столбец `shoot` снимка — номер в списке съёмок области. */
    fun shootIdOf(i: Int): String? {
        val model = _state.value.model ?: return null
        val k = model.snapshot.photos.shoot.getOrNull(i)
        val fromList = k?.let { model.snapshot.shoots.getOrNull(it)?.id }
        if (fromList != null) return fromList
        return if (scope.startsWith("shoot:") && !scope.contains(',')) scope.removePrefix("shoot:") else null
    }

    fun decide(i: Int, choice: String?, clear: Boolean, rating: Int?) {
        val model = _state.value.model ?: return
        val shootId = shootIdOf(i) ?: return
        val photoId = model.ids[i]
        // на экране — сразу: решение меняет столбец decision снимка
        val names = model.decisionNames
        val value = choice ?: return
        val k = names.indexOf(value)
        if (k >= 0) model.decision[i] = k
        _state.update { it.copy(selected = it.selected) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                api.decide(shootId, listOf(DecisionIn(photoId, choice = choice, clearChoice = clear, rating = rating)))
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message) }
            }
        }
    }

    fun clearError() = _state.update { it.copy(error = null) }

    private fun listen() {
        listener = viewModelScope.launch(Dispatchers.IO) {
            try {
                api.events().collect { e ->
                    when (e.type) {
                        ServerEvent.CONNECTED, ServerEvent.RESET -> load()
                        "atlas" -> {
                            val sc = runCatching { e.data.jsonObject["scope"]?.jsonPrimitive?.content }.getOrNull()
                            if (sc == null || sc == scope || scope == "library") {
                                delay(500)
                                load()
                            }
                        }
                        "revision" -> if (scope != "library") {
                            val id = runCatching { e.data.jsonObject["shoot_id"]?.jsonPrimitive?.content }.getOrNull()
                            if (id != null && scope.contains("shoot:$id")) {
                                delay(1500) // снимок собирается не чаще раза в 3 с
                                load()
                            }
                        }
                    }
                }
            } catch (_: ApiError) {
            }
        }
    }

    fun now(): String = OffsetDateTime.now().toString()
}
