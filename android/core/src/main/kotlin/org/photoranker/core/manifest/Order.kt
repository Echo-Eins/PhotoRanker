package org.photoranker.core.manifest

/**
 * Порядок показа: серии по времени первого кадра, внутри серии — место по оценке системы
 * (лучший первым), кадры без серии — своим блоком по времени. Так сетка читается сверху
 * вниз как лента съёмки, а в каждой серии сразу виден выбор.
 */
data class SeriesBlock(
    /** id группы-серии; null — одиночный кадр. */
    val seriesId: String?,
    val name: String?,
    val photos: List<Photo>,
    val contested: Boolean,
) {
    val size: Int get() = photos.size
    val time: String? get() = photos.firstNotNullOfOrNull { it.capture.time }
}

enum class Filter(val values: Set<String>?) {
    ALL(null),
    BEST(setOf(DecisionValue.BEST)),
    REVIEW(setOf(DecisionValue.REVIEW)),
    KEEP(setOf(DecisionValue.KEEP)),
    REJECT(setOf(DecisionValue.REJECT, DecisionValue.DUPLICATE)),
    ;

    fun accepts(p: Photo): Boolean = values == null || p.decision.value in values
}

object Order {
    fun blocks(manifest: Manifest, filter: Filter = Filter.ALL): List<SeriesBlock> {
        val names = manifest.groups.filter { it.kind == "series" }.associateBy({ it.id }, { it.name })
        val bySeries = LinkedHashMap<String, MutableList<Photo>>()
        val singles = ArrayList<Photo>()
        for (p in manifest.photos) {
            val s = p.series
            if (s == null || s.size <= 1) singles.add(p) else bySeries.getOrPut(s.id) { ArrayList() }.add(p)
        }
        val blocks = ArrayList<SeriesBlock>()
        for ((id, photos) in bySeries) {
            val sorted = photos.sortedWith(inSeries)
            val shown = sorted.filter(filter::accepts)
            if (shown.isEmpty()) continue
            blocks.add(SeriesBlock(id, names[id], shown, sorted.any { it.decision.system?.contested == true }))
        }
        for (p in singles) if (filter.accepts(p)) blocks.add(SeriesBlock(null, null, listOf(p), false))
        return blocks.sortedWith(compareBy(nullsLast()) { it.sortKey() })
    }

    /** Плоский список в порядке показа — для листания кадров. */
    fun flat(manifest: Manifest, filter: Filter = Filter.ALL): List<Photo> = blocks(manifest, filter).flatMap { it.photos }

    /** Счётчики итогов по кадрам манифеста (не по `summary`: он может отстать от разницы). */
    fun counts(manifest: Manifest): Map<String, Int> = manifest.photos.groupingBy { it.decision.value }.eachCount()

    private val inSeries: Comparator<Photo> = compareBy<Photo> { p ->
        p.decision.system?.rank ?: Int.MAX_VALUE
    }.thenBy { it.series?.position ?: 0 }.thenBy { it.capture.time ?: "" }

    private fun SeriesBlock.sortKey(): String? {
        // время первого по съёмке кадра серии, а не лучшего: лента идёт по времени
        val t = photos.mapNotNull { it.capture.time }.minOrNull() ?: return null
        return t
    }
}

/** Подпись решения для бейджа: «лучший», «спорный», «оставить», «брак», «дубликат». */
fun Photo.decisionLabel(): String = decision.value

/** Место в серии словами, когда система его знает: «2 из 6». */
fun Photo.rankText(): String? {
    val s = decision.system ?: return null
    val rank = s.rank ?: return null
    val of = s.of ?: series?.size ?: return null
    return "$rank/$of"
}
