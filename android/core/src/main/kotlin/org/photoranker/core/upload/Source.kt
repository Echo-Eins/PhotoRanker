package org.photoranker.core.upload

import java.io.InputStream

/**
 * Файл источника (галерея, папка, карта) — всё, что нужно загрузке. Платформа даёт свой
 * класс: на Android — `content://` через ContentResolver, в командной строке — файл.
 */
interface SourceFile {
    /** Путь для манифеста: относительно выбранной папки или альбома («Camera/IMG_0412.jpg»). */
    val clientPath: String
    val size: Long
    /** Время изменения, ISO 8601 со смещением; null — неизвестно. */
    val mtime: String?
    /** Ключ кэша хэшей: `(адрес, размер, mtime)`; null — не кэшировать. */
    val cacheKey: String?

    /** Новый поток с байта `offset`; закрывает вызывающий. */
    fun open(offset: Long = 0): InputStream
}

/** Кэш хэшей по ключу источника: карта в 3000 кадров не хэшируется второй раз. */
interface HashCache {
    fun get(key: String): String?
    fun put(key: String, hash: String)

    object None : HashCache {
        override fun get(key: String): String? = null
        override fun put(key: String, hash: String) {}
    }
}

/** Расширения, которые приложение считает снимками (DESKTOP.md, раздел 4); тип решает сервер. */
object Kinds {
    val IMAGE = setOf("jpg", "jpeg", "heic", "heif", "hif", "avif", "png")
    val RAW = setOf("dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2", "pef", "srw")

    fun extension(path: String): String = path.substringAfterLast('/').substringAfterLast('.', "").lowercase()
    fun isImage(path: String): Boolean = extension(path) in IMAGE
    fun isRaw(path: String): Boolean = extension(path) in RAW
    fun isPhoto(path: String): Boolean = isImage(path) || isRaw(path)

    /** Папка и имя без расширения — ключ пары RAW + JPEG. */
    fun stemKey(path: String): String {
        val dir = path.substringBeforeLast('/', "")
        val name = path.substringAfterLast('/').substringBeforeLast('.')
        return "$dir/${name.lowercase()}"
    }

    /**
     * RAW рядом с JPEG (HEIC, PNG) того же имени в той же папке — спутник кадра, не кадр:
     * `raw → путь основного`. Предпочтение основного — JPEG, затем HEIC, AVIF, PNG.
     */
    fun rawCompanions(paths: Collection<String>): Map<String, String> {
        val groups = paths.filter(::isPhoto).groupBy(::stemKey)
        val out = HashMap<String, String>()
        for ((_, group) in groups) {
            val raws = group.filter(::isRaw)
            val others = group.filter(::isImage)
            if (raws.isEmpty() || others.isEmpty()) continue
            val primary = others.minByOrNull { PREFERENCE.indexOf(extension(it)).let { i -> if (i < 0) 99 else i } }!!
            for (raw in raws) out[raw] = primary
        }
        return out
    }

    private val PREFERENCE = listOf("jpg", "jpeg", "heic", "heif", "hif", "avif", "png")
}
