package org.photoranker.core.atlas

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Снимок Атласа (docs/ATLAS.md, раздел 2): кадры области столбцами, группы, клетки миниатюр,
 * страницы, раскладки. Телефон берёт снимок целиком (область — съёмка или библиотека; на
 * 20 000 кадров это ≈ 0,5 МБ в gzip) и сверяет по ETag; разница `since`/`base` не нужна.
 */
@Serializable
data class AtlasGroup(
    val id: String,
    val kind: String,
    val name: String = "",
    /** номер группы выше в этом же снимке; null — верхняя */
    val parent: Int? = null,
    val cover: String? = null,
    val size: Int = 0,
    val gone: Boolean = false,
)

@Serializable
data class AtlasPage(val page: Int, val version: String, val ready: Boolean = true)

@Serializable
data class AtlasTexture(
    val cell: Int = 64,
    @SerialName("per_row") val perRow: Int = 64,
    val page: Int = 4096,
    val small: Int = 16,
) {
    val perPage: Int get() = perRow * perRow
}

@Serializable
data class AtlasLayoutInfo(val name: String, val available: Boolean = true, val why: String? = null)

/** Столбцы кадров как пришли: значения бывают null (нет времени, балла, GPS). */
@Serializable
data class AtlasColumns(
    val id: List<String>,
    val shoot: List<Int> = emptyList(),
    val t: List<Double?> = emptyList(),
    val decision: List<Int> = emptyList(),
    val rating: List<Int> = emptyList(),
    val score: List<Double?> = emptyList(),
    val sharpness: List<Double?> = emptyList(),
    val blur: List<Double?> = emptyList(),
    val exposure: List<Double?> = emptyList(),
    val w: List<Int> = emptyList(),
    val h: List<Int> = emptyList(),
    val gps: List<JsonElement> = emptyList(),
    val groups: List<List<Int>> = emptyList(),
    val findings: List<List<String>> = emptyList(),
    val cell: List<Int> = emptyList(),
)

@Serializable
data class AtlasShoot(val id: String, val name: String = "")

@Serializable
data class AtlasSnapshot(
    val base: String = "",
    val seq: Long = 0,
    val n: Int = 0,
    /** съёмки области: столбец `shoot` кадра — номер здесь */
    val shoots: List<AtlasShoot> = emptyList(),
    val decisions: List<String> = listOf("best", "keep", "review", "reject", "duplicate"),
    val photos: AtlasColumns,
    val groups: List<AtlasGroup> = emptyList(),
    val pages: List<AtlasPage> = emptyList(),
    @SerialName("hub_edges") val hubEdges: List<JsonArray> = emptyList(),
    val texture: AtlasTexture = AtlasTexture(),
    val layouts: List<AtlasLayoutInfo> = emptyList(),
    val exact: Boolean = true,
)

/** Связь групп снимка: номера групп, вес 0…1, вид. */
data class HubEdge(val a: Int, val b: Int, val w: Float, val kind: String)

/**
 * Модель Атласа в массивах — для раскладок и рисования без аллокаций: NaN — нет значения.
 * Номера кадров — как в снимке; `sim` — позиции «Сходства» N×3, если загружены.
 */
class AtlasModel(val snapshot: AtlasSnapshot, val sim: FloatArray? = null) {
    val n: Int = snapshot.photos.id.size
    val ids: List<String> = snapshot.photos.id
    val decisionNames: List<String> = snapshot.decisions
    val decision: IntArray = IntArray(n) { snapshot.photos.decision.getOrElse(it) { 2 } }
    val rating: IntArray = IntArray(n) { snapshot.photos.rating.getOrElse(it) { 0 } }
    val t: DoubleArray = DoubleArray(n) { snapshot.photos.t.getOrNull(it) ?: Double.NaN }
    val score: DoubleArray = DoubleArray(n) { snapshot.photos.score.getOrNull(it) ?: Double.NaN }
    val blur: DoubleArray = DoubleArray(n) { snapshot.photos.blur.getOrNull(it) ?: Double.NaN }
    val exposure: DoubleArray = DoubleArray(n) { snapshot.photos.exposure.getOrNull(it) ?: Double.NaN }
    val w: IntArray = IntArray(n) { snapshot.photos.w.getOrElse(it) { 0 } }
    val h: IntArray = IntArray(n) { snapshot.photos.h.getOrElse(it) { 0 } }
    val cell: IntArray = IntArray(n) { snapshot.photos.cell.getOrElse(it) { -1 } }
    val photoGroups: Array<IntArray> = Array(n) { i -> snapshot.photos.groups.getOrNull(i)?.toIntArray() ?: IntArray(0) }
    val groups: List<AtlasGroup> = snapshot.groups
    val gps: Array<DoubleArray?> = Array(n) { i ->
        val g = snapshot.photos.gps.getOrNull(i)
        if (g is JsonArray && g.size >= 2) {
            val lat = (g[0] as? JsonPrimitive)?.doubleOrNull
            val lon = (g[1] as? JsonPrimitive)?.doubleOrNull
            if (lat != null && lon != null) doubleArrayOf(lat, lon) else null
        } else {
            null
        }
    }
    val hubEdges: List<HubEdge> = snapshot.hubEdges.mapNotNull { e ->
        if (e.size < 2) return@mapNotNull null
        val a = (e[0] as? JsonPrimitive)?.intOrNull ?: return@mapNotNull null
        val b = (e[1] as? JsonPrimitive)?.intOrNull ?: return@mapNotNull null
        val w = (e.getOrNull(2) as? JsonPrimitive)?.doubleOrNull?.toFloat() ?: 0.5f
        val kind = (e.getOrNull(3)?.takeIf { it !is JsonNull } as? JsonPrimitive)?.contentOrNull ?: "similar"
        HubEdge(a, b, w, kind)
    }

    fun decisionName(i: Int): String = decisionNames.getOrElse(decision[i]) { "review" }

    fun withSim(positions: FloatArray?): AtlasModel = AtlasModel(snapshot, positions)

    /** Номер кадра по id; -1 — нет. */
    private val index: Map<String, Int> by lazy { HashMap<String, Int>(n * 2).also { m -> ids.forEachIndexed { i, id -> m[id] = i } } }

    fun indexOf(photoId: String): Int = index[photoId] ?: -1

    companion object {
        /** Позиции раскладки: Float32 LE N×3. */
        fun parseLayout(bytes: ByteArray): FloatArray {
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val out = FloatArray(bytes.size / 4)
            for (i in out.indices) out[i] = buf.getFloat(i * 4)
            return out
        }
    }
}

/** Где клетка миниатюры лежит на странице: номер страницы и столбец/строка клетки. */
data class CellPlace(val page: Int, val col: Int, val row: Int)

fun AtlasTexture.place(cell: Int): CellPlace? {
    if (cell < 0) return null
    val page = cell / perPage
    val local = cell % perPage
    return CellPlace(page, local % perRow, local / perRow)
}
