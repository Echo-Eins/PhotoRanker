package org.photoranker.app.export

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.IntentSender
import android.net.Uri
import android.os.Build
import android.provider.DocumentsContract
import android.provider.MediaStore
import androidx.core.content.FileProvider
import androidx.core.net.toUri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import okhttp3.Request
import org.photoranker.app.Graph
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.export.Obsidian
import org.photoranker.core.manifest.Manifest
import org.photoranker.core.manifest.Photo
import org.photoranker.core.pair.PairedServer
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import kotlin.coroutines.coroutineContext

/**
 * Экспорт с телефона (ANDROID.md, раздел 5): поделиться кадрами, альбом в галерее, брак в
 * корзину системы, таблица CSV, заметка Obsidian. Файл кадра берётся с телефона, если съёмка
 * отправлена с него (по `client.files` и очереди отправок), иначе — оригинал с сервера.
 */
class Exporter(private val context: Context, private val graph: Graph) {
    /** Какие кадры: лучшие или лучшие и «оставить». */
    enum class Which(val values: Set<String>) {
        BEST(setOf("best")),
        PICKS(setOf("best", "keep")),
        ;

        fun of(m: Manifest): List<Photo> = m.photos.filter { it.decision.value in values }
    }

    fun interface OnProgress {
        fun report(done: Int, total: Int, text: String)
    }

    private val resolver get() = context.contentResolver

    /** Адреса файлов этой съёмки на телефоне: путь клиента → content://. */
    fun localUris(serverId: String, shootId: String): Map<String, Uri> {
        val out = HashMap<String, Uri>()
        for (r in graph.imports.state.value) {
            if (r.spec.serverId != serverId || r.shootId != shootId) continue
            for (i in r.spec.items) out.putIfAbsent(i.clientPath, i.uri.toUri())
        }
        return out
    }

    fun localUri(local: Map<String, Uri>, p: Photo): Uri? {
        val files = p.client?.files ?: return null
        for (f in files) local[f.path]?.let { return it }
        return null
    }

    // -- поделиться --

    suspend fun share(server: PairedServer, shootId: String, photos: List<Photo>, progress: OnProgress): Intent = withContext(Dispatchers.IO) {
        val local = localUris(server.id, shootId)
        val api = graph.api(server)
        val uris = ArrayList<Uri>()
        photos.forEachIndexed { k, p ->
            coroutineContext.ensureActive()
            progress.report(k, photos.size, p.fileName)
            val mine = localUri(local, p)
            if (mine != null && exists(mine)) {
                uris.add(mine)
            } else {
                uris.add(FileProvider.getUriForFile(context, AUTHORITY, download(api, api.originalUrl(p.photoId), shareFile(p))))
            }
        }
        progress.report(photos.size, photos.size, "")
        Intent(Intent.ACTION_SEND_MULTIPLE).apply {
            type = "image/*"
            putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    // -- альбом в галерее --

    /** Копии в Pictures/PhotoRanker/<альбом>; уже лежащие там (по имени) не дублируются. */
    suspend fun saveAlbum(server: PairedServer, shootId: String, album: String, photos: List<Photo>, progress: OnProgress): Int = withContext(Dispatchers.IO) {
        val local = localUris(server.id, shootId)
        val api = graph.api(server)
        val relPath = "Pictures/PhotoRanker/${Obsidian.safeName(album)}/"
        var saved = 0
        photos.forEachIndexed { k, p ->
            coroutineContext.ensureActive()
            progress.report(k, photos.size, p.fileName)
            val name = p.fileName
            if (existsInGallery(relPath, name)) return@forEachIndexed
            val mine = localUri(local, p)
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, mimeOf(name))
                put(MediaStore.Images.Media.RELATIVE_PATH, relPath)
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val target = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: throw IOException("галерея не приняла $name")
            try {
                resolver.openOutputStream(target)!!.use { out ->
                    if (mine != null && exists(mine)) resolver.openInputStream(mine)!!.use { it.copyTo(out) }
                    else stream(api, api.originalUrl(p.photoId)) { it.copyTo(out) }
                }
                resolver.update(target, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
                saved++
            } catch (e: Exception) {
                resolver.delete(target, null, null)
                throw e
            }
        }
        progress.report(photos.size, photos.size, "")
        saved
    }

    /** Брак, лежащий на телефоне, — в корзину системы (подтверждение Android, 30+). */
    fun trashRequest(server: PairedServer, shootId: String, manifest: Manifest): Pair<IntentSender, Int>? {
        if (Build.VERSION.SDK_INT < 30) return null
        val local = localUris(server.id, shootId)
        val uris = manifest.photos.filter { it.decision.value == "reject" }.mapNotNull { localUri(local, it) }.filter { exists(it) }
        if (uris.isEmpty()) return null
        return MediaStore.createTrashRequest(resolver, uris, true).intentSender to uris.size
    }

    /** Сколько кадров брака лежит на телефоне сейчас (уже убранные в корзину не считаются). */
    fun localRejects(server: PairedServer, shootId: String, manifest: Manifest): Int {
        val local = localUris(server.id, shootId)
        return manifest.photos.count { it.decision.value == "reject" && localUri(local, it)?.let(::exists) == true }
    }

    // -- таблица CSV --

    /** CSV в «Загрузки» телефона; возвращает адрес файла и намерение «поделиться». */
    suspend fun saveCsv(server: PairedServer, shootId: String, shootName: String): Pair<Uri, Intent> = withContext(Dispatchers.IO) {
        val bytes = graph.api(server).manifestCsv(shootId)
        val name = Obsidian.safeName(shootName) + ".csv"
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, name)
            put(MediaStore.Downloads.MIME_TYPE, "text/csv")
            put(MediaStore.Downloads.RELATIVE_PATH, "Download/PhotoRanker/")
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: throw IOException("не удалось создать файл в «Загрузках»")
        resolver.openOutputStream(uri)!!.use { it.write(bytes) }
        resolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
        val file = File(shareDir(), name).also { it.writeBytes(bytes) }
        val shared = FileProvider.getUriForFile(context, AUTHORITY, file)
        uri to Intent(Intent.ACTION_SEND).apply {
            type = "text/csv"
            putExtra(Intent.EXTRA_STREAM, shared)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    // -- Obsidian --

    /** Заметка и вложения в выбранную папку хранилища (дерево SAF). Возвращает число файлов. */
    suspend fun obsidian(server: PairedServer, manifest: Manifest, tree: Uri, attach: Obsidian.Attach, progress: OnProgress): Int = withContext(Dispatchers.IO) {
        val api = graph.api(server)
        val folderName = Obsidian.safeName(manifest.shoot.name)
        val note = Obsidian.note(manifest, Obsidian.Options(attach = attach, folder = folderName, serverName = server.name))
        val rootId = DocumentsContract.getTreeDocumentId(tree)
        val root = DocumentsContract.buildDocumentUriUsingTree(tree, rootId)
        var written = 0
        progress.report(0, note.attachments.size + 1, note.fileName)
        writeDocument(root, "text/markdown", note.fileName) { out -> out.write(note.markdown.toByteArray(Charsets.UTF_8)) }
        written++
        if (note.attachments.isNotEmpty()) {
            val folder = findChild(root, folderName) ?: DocumentsContract.createDocument(resolver, root, DocumentsContract.Document.MIME_TYPE_DIR, folderName)
                ?: throw IOException("не удалось создать папку $folderName")
            note.attachments.forEachIndexed { k, a ->
                coroutineContext.ensureActive()
                progress.report(k + 1, note.attachments.size + 1, a.fileName)
                writeDocument(folder, "image/jpeg", a.fileName) { out -> stream(api, api.previewUrl(a.photoId, 640)) { it.copyTo(out) } }
                written++
            }
        }
        progress.report(note.attachments.size + 1, note.attachments.size + 1, "")
        written
    }

    private fun findChild(parent: Uri, name: String): Uri? {
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(parent, DocumentsContract.getDocumentId(parent))
        resolver.query(children, arrayOf(DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME), null, null, null)?.use { c ->
            while (c.moveToNext()) if (c.getString(1) == name) return DocumentsContract.buildDocumentUriUsingTree(parent, c.getString(0))
        }
        return null
    }

    private fun writeDocument(parent: Uri, mime: String, name: String, write: (OutputStream) -> Unit) {
        val existing = findChild(parent, name)
        val target = existing ?: DocumentsContract.createDocument(resolver, parent, mime, name) ?: throw IOException("не удалось создать $name")
        resolver.openOutputStream(target, "wt")!!.use(write)
    }

    // -- общее --

    private fun exists(uri: Uri): Boolean = runCatching { resolver.openFileDescriptor(uri, "r")?.use { true } ?: false }.getOrDefault(false)

    private fun existsInGallery(relPath: String, name: String): Boolean {
        resolver.query(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            arrayOf(MediaStore.Images.Media._ID),
            "${MediaStore.Images.Media.RELATIVE_PATH} = ? AND ${MediaStore.Images.Media.DISPLAY_NAME} = ?",
            arrayOf(relPath, name),
            null,
        )?.use { c -> return c.moveToFirst() }
        return false
    }

    private fun shareDir(): File = File(context.cacheDir, "share").also { it.mkdirs() }

    private fun shareFile(p: Photo): File {
        val ext = p.fileName.substringAfterLast('.', "jpg").lowercase().let { if (it in setOf("jpg", "jpeg", "png", "avif")) it else "jpg" }
        return File(shareDir(), "${p.fileName.substringBeforeLast('.')}-${p.photoId.take(6)}.$ext")
    }

    private fun download(api: Api, url: String, into: File): File {
        if (into.exists() && into.length() > 0) return into
        val tmp = File(into.path + ".part")
        stream(api, url) { input -> tmp.outputStream().use { input.copyTo(it) } }
        if (!tmp.renameTo(into)) throw IOException("не удалось сохранить ${into.name}")
        return into
    }

    private fun <T> stream(api: Api, url: String, read: (InputStream) -> T): T {
        val response = api.http.newCall(Request.Builder().url(url).build()).execute()
        response.use { r ->
            if (!r.isSuccessful) throw Api.httpError(r)
            return read(r.body.byteStream())
        }
    }

    private fun mimeOf(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
        "png" -> "image/png"
        "heic", "heif", "hif" -> "image/heic"
        "avif" -> "image/avif"
        "dng" -> "image/x-adobe-dng"
        else -> "image/jpeg"
    }

    /** Старые файлы «поделиться» — долой (кэш приложения). */
    fun pruneShareCache(maxBytes: Long = 512L shl 20) {
        val files = shareDir().listFiles()?.sortedBy { it.lastModified() } ?: return
        var total = files.sumOf { it.length() }
        for (f in files) {
            if (total <= maxBytes) break
            total -= f.length()
            f.delete()
        }
    }

    companion object {
        const val AUTHORITY = "org.photoranker.app.files"

        fun contentUri(id: Long): Uri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id)

        fun mapError(e: Exception): String = when (e) {
            is ApiError -> e.message ?: "ошибка сервера"
            is IOException -> e.message ?: "ошибка записи"
            is SecurityException -> "нет доступа к папке"
            else -> e.message ?: e.javaClass.simpleName
        }
    }
}
