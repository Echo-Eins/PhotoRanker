package org.photoranker.core.upload

import java.io.File
import java.io.InputStream
import java.io.RandomAccessFile
import java.nio.channels.Channels
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter

/** Файл на диске — для командной строки ядра и тестов. */
class FileSource(val file: File, override val clientPath: String) : SourceFile {
    override val size: Long get() = file.length()
    override val mtime: String? get() = runCatching {
        DateTimeFormatter.ISO_OFFSET_DATE_TIME.format(Instant.ofEpochMilli(file.lastModified()).atZone(ZoneId.systemDefault()))
    }.getOrNull()
    override val cacheKey: String get() = "${file.absolutePath}|$size|${file.lastModified()}"

    override fun open(offset: Long): InputStream {
        val raf = RandomAccessFile(file, "r")
        raf.seek(offset)
        return Channels.newInputStream(raf.channel)
    }

    companion object {
        /** Все снимки папки (рекурсивно), пути — от неё; скрытые и служебные папки пропускаются. */
        fun scan(root: File, clientRoot: String = root.name): List<FileSource> {
            val out = ArrayList<FileSource>()
            root.walkTopDown()
                .onEnter { d -> !d.name.startsWith(".") && d.name !in SKIP }
                .filter { it.isFile && Kinds.isPhoto(it.name) }
                .forEach { f ->
                    val rel = f.relativeTo(root).invariantSeparatorsPath
                    out.add(FileSource(f, if (clientRoot.isEmpty()) rel else "$clientRoot/$rel"))
                }
            return out.sortedBy { it.clientPath }
        }

        private val SKIP = setOf("System Volume Information", "MISC", "\$RECYCLE.BIN")
    }
}
