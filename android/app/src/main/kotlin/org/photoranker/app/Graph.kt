package org.photoranker.app

import android.app.Application
import android.os.Build
import coil3.ImageLoader
import coil3.disk.DiskCache
import coil3.disk.directory
import coil3.memory.MemoryCache
import coil3.network.okhttp.OkHttpNetworkFetcherFactory
import coil3.request.crossfade
import org.photoranker.app.data.DevMode
import org.photoranker.app.data.HashCacheDb
import org.photoranker.app.data.ImportStore
import org.photoranker.app.data.ServerStore
import org.photoranker.app.data.ShootRepo
import org.photoranker.app.data.TokenStore
import org.photoranker.app.discovery.Discovery
import org.photoranker.app.upload.UploadCenter
import org.photoranker.core.api.Api
import org.photoranker.core.pair.PairedServer

/** Зависимости приложения — одним объектом, без каркаса внедрения: их десяток. */
class Graph(val app: Application) {
    val servers = ServerStore(app)
    val tokens = TokenStore(app)
    val hashCache: HashCacheDb by lazy { HashCacheDb(app) }
    val imports: ImportStore by lazy { ImportStore(app) }
    val uploads: UploadCenter by lazy { UploadCenter(app, this) }
    val discovery: Discovery by lazy { Discovery(app) }
    val dev = DevMode(app)

    val versionName: String by lazy {
        runCatching { app.packageManager.getPackageInfo(app.packageName, 0).versionName }.getOrNull() ?: "0"
    }

    /** Имя устройства для сервера: «Pixel 8» — так его видно в списке устройств. */
    val deviceName: String
        get() {
            val model = Build.MODEL.orEmpty()
            val maker = Build.MANUFACTURER.orEmpty()
            return if (model.startsWith(maker, ignoreCase = true)) model else "$maker $model".trim().ifEmpty { "Android" }
        }

    private val apis = HashMap<String, Api>()
    private val loaders = HashMap<String, ImageLoader>()
    private val repos = HashMap<String, ShootRepo>()

    init {
        // первый клиент HTTPS строит индекс доверенных корней (сотни миллисекунд) — не в
        // главном потоке и не при первом экране, а заранее
        servers.current()?.let { s -> Thread({ runCatching { api(s); imageLoader(s) } }, "api-warmup").start() }
    }

    /** Состояние съёмки, общее для сетки и просмотра кадра. */
    @Synchronized
    fun shoot(server: PairedServer, shootId: String): ShootRepo =
        repos.getOrPut("${server.id}|$shootId") { ShootRepo(api(server), shootId) }

    /** Клиент сервера с его токеном и приколотым сертификатом; один на сервер. */
    @Synchronized
    fun api(server: PairedServer): Api {
        val key = "${server.id}|${server.url}|${server.fingerprint}"
        return apis.getOrPut(key) {
            Api(server.endpoint, tokens.get(server.id), userAgent = "photoranker-android/$versionName")
        }
    }

    /** Загрузчик изображений сервера: тот же OkHttp (токен, сертификат), свой дисковый кэш. */
    @Synchronized
    fun imageLoader(server: PairedServer): ImageLoader = loaders.getOrPut(server.id) {
        val api = api(server)
        ImageLoader.Builder(app)
            .components { add(OkHttpNetworkFetcherFactory(callFactory = { api.http })) }
            .memoryCache { MemoryCache.Builder().maxSizePercent(app, 0.2).build() }
            .diskCache {
                DiskCache.Builder()
                    .directory(app.cacheDir.resolve("images/${server.id}"))
                    .maxSizeBytes(768L shl 20)
                    .build()
            }
            .crossfade(true)
            .build()
    }

    @Synchronized
    fun forget(server: PairedServer) {
        apis.keys.filter { it.startsWith(server.id + "|") }.forEach { apis.remove(it) }
        loaders.remove(server.id)
        tokens.remove(server.id)
        servers.remove(server.id)
    }

    /** После смены адреса или повторного сопряжения — новый клиент. */
    @Synchronized
    fun invalidate(serverId: String) {
        apis.keys.filter { it.startsWith("$serverId|") }.forEach { apis.remove(it) }
        loaders.remove(serverId)
        repos.keys.filter { it.startsWith("$serverId|") }.forEach { repos.remove(it) }
    }
}
