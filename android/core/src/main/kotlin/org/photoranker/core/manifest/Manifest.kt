package org.photoranker.core.manifest

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonPrimitive

/**
 * Манифест v1 (docs/PLATFORM.md, раздел 4; docs/SERVER.md, раздел 8) — «таблица ответа»
 * сервера: кадры с решениями, причинами и находками, группы (серии). Незнакомые поля и
 * значения открытых перечислений не ломают разбор: сервер новее приложения — нормально.
 */
@Serializable
data class Manifest(
    val schema: String = SCHEMA,
    @SerialName("generated_at") val generatedAt: String? = null,
    val revision: Long,
    @SerialName("base_revision") val baseRevision: Long? = null,
    val server: ServerStamp? = null,
    val shoot: ShootStamp,
    val device: DeviceStamp? = null,
    val summary: JsonObject = JsonObject(emptyMap()),
    val groups: List<Group> = emptyList(),
    val photos: List<Photo> = emptyList(),
    val removed: Removed = Removed(),
    val errors: List<AnalysisError> = emptyList(),
) {
    /** Целиком (`?since=` не было) или разница с ревизии `baseRevision`. */
    val isDelta: Boolean get() = baseRevision != null

    fun count(key: String): Int = summary[key]?.jsonPrimitive?.intOrNull ?: 0

    companion object {
        const val SCHEMA = "photoranker.manifest/1"
    }
}

@Serializable
data class ServerStamp(val name: String = "", val version: String = "", val code: String = "", val pipeline: String = "")

@Serializable
data class ShootStamp(
    val id: String,
    val name: String,
    val kind: String? = null,
    val first: String? = null,
    val last: String? = null,
)

@Serializable
data class DeviceStamp(val id: String = "", val name: String = "")

@Serializable
data class Removed(val photos: List<String> = emptyList(), val groups: List<String> = emptyList())

@Serializable
data class AnalysisError(@SerialName("photo_id") val photoId: String? = null, val stage: String = "", val message: String = "")

@Serializable
data class Group(
    val id: String,
    val revision: Long = 0,
    /** event / scene / series / visual / person / … (открытое перечисление). */
    val kind: String,
    val name: String = "",
    @SerialName("name_source") val nameSource: String = "auto",
    val parent: String? = null,
    val size: Int = 0,
    val cover: String? = null,
    val time: GroupTime? = null,
    val stats: JsonObject? = null,
    @SerialName("ui_path") val uiPath: String? = null,
)

@Serializable
data class GroupTime(val first: String? = null, val last: String? = null)

@Serializable
data class Photo(
    @SerialName("photo_id") val photoId: String,
    val revision: Long = 0,
    val client: ClientFiles? = null,
    val image: Image = Image(),
    val capture: Capture = Capture(),
    val analysis: Analysis = Analysis(),
    val decision: Decision = Decision(),
    val series: Series? = null,
    val main: Main? = null,
    val findings: List<Finding> = emptyList(),
    val contributions: List<Contribution> = emptyList(),
    val subjects: List<Subject> = emptyList(),
    val people: People? = null,
    val animals: Animals? = null,
    val exposure: Exposure? = null,
    val keywords: List<String> = emptyList(),
    val groups: List<String> = emptyList(),
    @SerialName("duplicate_of") val duplicateOf: String? = null,
    val place: Place? = null,
    @SerialName("ui_path") val uiPath: String? = null,
) {
    /** Файл кадра на этом устройстве (роль primary), если кадр загружен с него. */
    val primaryPath: String? get() = client?.files?.firstOrNull { it.role == "primary" }?.path

    val fileName: String get() = primaryPath?.substringAfterLast('/') ?: photoId.take(8)
}

@Serializable
data class ClientFiles(val files: List<ClientFile> = emptyList())

@Serializable
data class ClientFile(val path: String, val role: String = "primary", val size: Long = 0, val mtime: String? = null)

@Serializable
data class Image(val format: String = "", val source: String = "", val width: Int = 0, val height: Int = 0)

@Serializable
data class Capture(
    val time: String? = null,
    @SerialName("time_zone") val timeZone: String? = null,
    @SerialName("time_source") val timeSource: String? = null,
    val camera: String? = null,
    val lens: String? = null,
    @SerialName("focal_mm") val focalMm: Double? = null,
    @SerialName("f_number") val fNumber: Double? = null,
    @SerialName("exposure_s") val exposureS: Double? = null,
    val iso: Int? = null,
    val gps: Gps? = null,
)

@Serializable
data class Gps(val lat: Double, val lon: Double, val source: String? = null)

@Serializable
data class Analysis(val status: String = "done", val missing: List<String> = emptyList())

/** Итог решения: пользователь главнее системы (PLATFORM, 4.2). */
@Serializable
data class Decision(
    /** best / keep / review / reject / duplicate. */
    val value: String = "review",
    val rating: Int = 0,
    val color: String? = null,
    /** user / system. */
    val source: String = "system",
    val system: SystemDecision? = null,
    val user: UserDecision? = null,
)

@Serializable
data class SystemDecision(
    val value: String = "review",
    val rating: Int = 0,
    val color: String? = null,
    val rank: Int? = null,
    val of: Int? = null,
    val score: Double? = null,
    val contested: Boolean = false,
    val reason: String? = null,
)

@Serializable
data class UserDecision(
    /** best / keep / reject / null (только звёзды). */
    val value: String? = null,
    val rating: Int = 0,
    val color: String? = null,
    val at: String? = null,
)

@Serializable
data class Series(val id: String, val position: Int = 0, val size: Int = 1, val best: List<String> = emptyList())

@Serializable
data class Main(
    val kind: String = "",
    val label: String? = null,
    val subject: Int? = null,
    val target: String? = null,
    val sharpness: Sharpness? = null,
)

@Serializable
data class Sharpness(val sigma: Double? = null, @SerialName("vs_best") val vsBest: Double? = null)

@Serializable
data class Finding(
    val code: String,
    /** reject / warn / info. */
    val effect: String = "info",
    val severity: Double = 0.0,
    val confidence: Double = 0.0,
    val subject: Int? = null,
    /** `[x0, y0, x1, y1]` в пикселях канонического кадра. */
    val region: List<Int>? = null,
    val text: String = "",
    val evidence: JsonObject? = null,
)

@Serializable
data class Contribution(
    val code: String,
    val value: Double = 0.0,
    val weight: Double = 0.0,
    val amount: Double = 0.0,
    val text: String = "",
)

@Serializable
data class Subject(
    val index: Int,
    val kind: String = "",
    val label: String? = null,
    val box: List<Int>? = null,
    val score: Double? = null,
    val prominence: Double? = null,
    val face: List<Int>? = null,
    val person: String? = null,
)

@Serializable
data class People(val count: Int = 0, @SerialName("eyes_closed") val eyesClosed: Int = 0, val smiling: Int = 0)

@Serializable
data class Animals(val count: Int = 0, val labels: List<String> = emptyList())

@Serializable
data class Exposure(
    @SerialName("subject_median") val subjectMedian: Double? = null,
    @SerialName("clipped_high") val clippedHigh: Double? = null,
    @SerialName("clipped_low") val clippedLow: Double? = null,
)

@Serializable
data class Place(val id: String? = null, val name: String? = null)

/** Закрытое перечисление итогов (меняется только с версией схемы). */
object DecisionValue {
    const val BEST = "best"
    const val KEEP = "keep"
    const val REVIEW = "review"
    const val REJECT = "reject"
    const val DUPLICATE = "duplicate"

    /** Порядок показа: лучшие → спорные → оставить → брак → дубликаты. */
    val ORDER = listOf(BEST, REVIEW, KEEP, REJECT, DUPLICATE)

    fun rank(value: String): Int = ORDER.indexOf(value).let { if (it < 0) ORDER.size else it }
}

fun JsonElement?.asIntOrNull(): Int? = (this as? JsonPrimitive)?.intOrNull
