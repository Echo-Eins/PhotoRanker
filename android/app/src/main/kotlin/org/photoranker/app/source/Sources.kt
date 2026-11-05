package org.photoranker.app.source

import android.content.ContentResolver
import android.content.ContentUris
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.MediaStore
import androidx.core.net.toUri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.photoranker.app.data.SourceItem
import org.photoranker.core.upload.Kinds
import org.photoranker.core.upload.SourceFile
import java.io.FileInputStream
import java.io.InputStream
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter

/** Файл по адресу content:// — галерея или документ выбранной папки. */
class ContentFile(private val resolver: ContentResolver, val item: SourceItem) : SourceFile {
    override val clientPath: String get() = item.clientPath
    override val size: Long get() = item.size
    override val mtime: String? get() = item.mtime
    override val cacheKey: String get() = "${item.uri}|${item.size}|${item.mtime}"

    override fun open(offset: Long): InputStream {
        val pfd = resolver.openFileDescriptor(item.uri.toUri(), "r")
            ?: throw java.io.FileNotFoundException(item.clientPath)
        val input = FileInputStream(pfd.fileDescriptor)
        if (offset > 0) input.channel.position(offset)
        return object : InputStream() {
            override fun read(): Int = input.read()
            override fun read(b: ByteArray, off: Int, len: Int): Int = input.read(b, off, len)
            override fun close() {
                input.close()
                pfd.close()
            }
        }
    }
}

private fun isoOf(epochSeconds: Long): String? =
    if (epochSeconds <= 0) null
    else DateTimeFormatter.ISO_OFFSET_DATE_TIME.format(Instant.ofEpochSecond(epochSeconds).atZone(ZoneId.systemDefault()))

/** Галерея телефона: альбомы (BUCKET) и снимки по альбомам и датам. */
object MediaSource {
    data class Album(val bucketId: String, val name: String, val count: Int, val bytes: Long, val cover: Uri, val latestMs: Long)

    private val COLUMNS = arrayOf(
        MediaStore.Images.Media._ID,
        MediaStore.Images.Media.DISPLAY_NAME,
        MediaStore.Images.Media.SIZE,
        MediaStore.Images.Media.DATE_MODIFIED,
        MediaStore.Images.Media.DATE_TAKEN,
        MediaStore.Images.Media.BUCKET_ID,
        MediaStore.Images.Media.BUCKET_DISPLAY_NAME,
        MediaStore.Images.Media.RELATIVE_PATH,
    )

    suspend fun albums(resolver: ContentResolver): List<Album> = withContext(Dispatchers.IO) {
        val out = LinkedHashMap<String, Album>()
        query(resolver, null, null, null) { id, name, size, modified, taken, bucketId, bucketName, _ ->
            if (!Kinds.isPhoto(name)) return@query
            val prev = out[bucketId]
            val at = if (taken > 0) taken else modified * 1000
            val uri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id)
            out[bucketId] = if (prev == null) {
                Album(bucketId, bucketName.ifBlank { "—" }, 1, size, uri, at)
            } else {
                prev.copy(count = prev.count + 1, bytes = prev.bytes + size, cover = if (at > prev.latestMs) uri else prev.cover, latestMs = maxOf(prev.latestMs, at))
            }
        }
        out.values.sortedByDescending { it.latestMs }
    }

    /** Снимки выбранных альбомов (все — null) за период [fromMs, toMs) по времени съёмки. */
    suspend fun items(resolver: ContentResolver, buckets: Set<String>?, fromMs: Long?, toMs: Long?): List<SourceItem> =
        withContext(Dispatchers.IO) {
            val out = ArrayList<SourceItem>()
            val where = ArrayList<String>()
            val args = ArrayList<String>()
            if (buckets != null && buckets.isNotEmpty()) {
                where += "${MediaStore.Images.Media.BUCKET_ID} IN (${buckets.joinToString(",") { "?" }})"
                args += buckets
            }
            query(resolver, where.joinToString(" AND ").ifEmpty { null }, args.toTypedArray().takeIf { it.isNotEmpty() }, null) {
                id, name, size, modified, taken, _, bucketName, relPath ->
                if (!Kinds.isPhoto(name) || size <= 0) return@query
                val at = if (taken > 0) taken else modified * 1000
                if (fromMs != null && at < fromMs) return@query
                if (toMs != null && at >= toMs) return@query
                val dir = relPath.trim('/').ifEmpty { bucketName }
                out += SourceItem(
                    uri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id).toString(),
                    clientPath = if (dir.isEmpty()) name else "$dir/$name",
                    size = size,
                    mtime = isoOf(modified),
                )
            }
            out.sortedBy { it.clientPath }
        }

    private inline fun query(
        resolver: ContentResolver,
        selection: String?,
        args: Array<String>?,
        order: String?,
        row: (id: Long, name: String, size: Long, modified: Long, taken: Long, bucketId: String, bucketName: String, relPath: String) -> Unit,
    ) {
        resolver.query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, COLUMNS, selection, args, order)?.use { c ->
            val iId = c.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
            val iName = c.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)
            val iSize = c.getColumnIndexOrThrow(MediaStore.Images.Media.SIZE)
            val iMod = c.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_MODIFIED)
            val iTaken = c.getColumnIndexOrThrow(MediaStore.Images.Media.DATE_TAKEN)
            val iBucket = c.getColumnIndexOrThrow(MediaStore.Images.Media.BUCKET_ID)
            val iBucketName = c.getColumnIndexOrThrow(MediaStore.Images.Media.BUCKET_DISPLAY_NAME)
            val iRel = c.getColumnIndexOrThrow(MediaStore.Images.Media.RELATIVE_PATH)
            while (c.moveToNext()) {
                row(
                    c.getLong(iId),
                    c.getString(iName) ?: "",
                    c.getLong(iSize),
                    c.getLong(iMod),
                    if (c.isNull(iTaken)) 0 else c.getLong(iTaken),
                    c.getString(iBucket) ?: "",
                    c.getString(iBucketName) ?: "",
                    c.getString(iRel) ?: "",
                )
            }
        }
    }
}

/** Папка или карта памяти, выбранная системным диалогом (Storage Access Framework). */
object TreeSource {
    data class Scan(val items: List<SourceItem>, val name: String)

    suspend fun scan(resolver: ContentResolver, tree: Uri): Scan = withContext(Dispatchers.IO) {
        val rootId = DocumentsContract.getTreeDocumentId(tree)
        val rootName = rootId.substringAfterLast(':').substringAfterLast('/').ifEmpty { rootId.substringBefore(':') }
        val out = ArrayList<SourceItem>()
        walk(resolver, tree, rootId, rootName, out, 0)
        Scan(out.sortedBy { it.clientPath }, rootName)
    }

    private fun walk(resolver: ContentResolver, tree: Uri, docId: String, prefix: String, out: MutableList<SourceItem>, depth: Int) {
        if (depth > 12) return
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, docId)
        val cols = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
            DocumentsContract.Document.COLUMN_SIZE,
            DocumentsContract.Document.COLUMN_LAST_MODIFIED,
        )
        resolver.query(children, cols, null, null, null)?.use { c ->
            while (c.moveToNext()) {
                val id = c.getString(0)
                val name = c.getString(1) ?: continue
                val mime = c.getString(2) ?: ""
                if (name.startsWith(".") || name in SKIP) continue
                if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                    walk(resolver, tree, id, "$prefix/$name", out, depth + 1)
                } else if (Kinds.isPhoto(name)) {
                    val size = if (c.isNull(3)) 0 else c.getLong(3)
                    if (size <= 0) continue
                    val modified = if (c.isNull(4)) 0 else c.getLong(4) / 1000
                    out += SourceItem(
                        uri = DocumentsContract.buildDocumentUriUsingTree(tree, id).toString(),
                        clientPath = "$prefix/$name",
                        size = size,
                        mtime = isoOf(modified),
                    )
                }
            }
        }
    }

    private val SKIP = setOf("System Volume Information", "MISC", "\$RECYCLE.BIN", "LOST.DIR", "Android")
}
