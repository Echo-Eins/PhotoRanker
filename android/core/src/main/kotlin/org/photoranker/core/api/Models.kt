package org.photoranker.core.api

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject

/** `GET /api/v1/health` — без входа. */
@Serializable
data class Health(val status: String, val version: String, val name: String)

@Serializable
data class Device(val id: String, val name: String)

/** `GET /api/v1/server`. */
@Serializable
data class ServerInfo(
    val name: String,
    val version: String,
    @SerialName("server_id") val serverId: String,
    val local: Boolean = false,
    val device: Device? = null,
)

/** `POST /api/v1/pair` для приложения: токен выдаётся один раз. */
@Serializable
data class Paired(val device: Device, val token: String)

/** Съёмка в библиотеке (`GET /api/v1/shoots`). */
@Serializable
data class ShootSummary(
    val id: String,
    val name: String,
    val kind: String = "",
    val photos: Int = 0,
    val first: String? = null,
    val last: String? = null,
    val errors: Int = 0,
    val picks: Int = 0,
    val rejects: Int = 0,
    val rated: Int = 0,
    val cover: String? = null,
    val pinned: Boolean = false,
    val archived: Boolean = false,
    /** ok / stale / analysis / error / none (SERVER.md, раздел 5). */
    val assessment: String = "none",
    val analyzed: Map<String, Int> = emptyMap(),
)

@Serializable
data class ShootsOut(val shoots: List<ShootSummary>)

/** Файл в объявлении пакета (SERVER.md, раздел 6). */
@Serializable
data class FileDecl(
    @SerialName("client_path") val clientPath: String,
    val size: Long,
    val mtime: String? = null,
    val blake2b: String,
    /** primary / copy / raw. */
    val role: String = "primary",
    /** у raw — кадр (хэш JPEG), к которому он относится. */
    val photo: String? = null,
)

@Serializable
data class ShootRef(val id: String? = null, val name: String? = null)

@Serializable
data class BatchIn(val shoot: ShootRef, val files: List<FileDecl>)

/** Состояние объекта: needed / partial (докачать с offset) / present. */
@Serializable
data class ObjectState(val state: String, val offset: Long = 0, val size: Long? = null) {
    val present: Boolean get() = state == "present"
}

@Serializable
data class FailedObject(
    @SerialName("object_id") val objectId: String,
    @SerialName("client_path") val clientPath: String,
    val error: String,
)

@Serializable
data class Batch(
    val id: String,
    @SerialName("shoot_id") val shootId: String,
    val state: String,
    val files: Int = 0,
    val objects: Map<String, ObjectState> = emptyMap(),
    @SerialName("bytes_total") val bytesTotal: Long = 0,
    @SerialName("bytes_needed") val bytesNeeded: Long = 0,
    val imported: Int = 0,
    val failed: List<FailedObject> = emptyList(),
    @SerialName("created_at") val createdAt: String? = null,
)

@Serializable
data class BatchOut(val batch: Batch)

@Serializable
data class BatchesOut(val batches: List<Batch>)

/** Задание сервера (SERVER.md, раздел 5). */
@Serializable
data class Job(
    val id: Long,
    val kind: String,
    @SerialName("shoot_id") val shootId: String? = null,
    val state: String,
    val done: Int = 0,
    val total: Int = 0,
    val message: String? = null,
    val error: String? = null,
    val result: JsonObject? = null,
    val title: String? = null,
    @SerialName("cancel_requested") val cancelRequested: Boolean = false,
    @SerialName("created_at") val createdAt: String? = null,
    @SerialName("started_at") val startedAt: String? = null,
    @SerialName("finished_at") val finishedAt: String? = null,
) {
    val finished: Boolean get() = state == "done" || state == "error" || state == "cancelled"
}

@Serializable
data class JobOut(val job: Job)

@Serializable
data class JobsOut(val jobs: List<Job>)

/**
 * Решение пользователя для `PUT /api/v1/shoots/{id}/decisions`: поле, которого нет, не
 * меняется, поэтому «снять выбор» — явный `choice: null` (`clearChoice`), а не отсутствие.
 */
data class DecisionIn(
    val photoId: String,
    /** best / keep / reject. */
    val choice: String? = null,
    val clearChoice: Boolean = false,
    val rating: Int? = null,
    val color: String? = null,
    val clearColor: Boolean = false,
) {
    fun toJson(): JsonObject = buildJsonObject {
        put("photo_id", JsonPrimitive(photoId))
        if (choice != null) put("choice", JsonPrimitive(choice)) else if (clearChoice) put("choice", JsonNull)
        rating?.let { put("rating", JsonPrimitive(it)) }
        if (color != null) put("color", JsonPrimitive(color)) else if (clearColor) put("color", JsonNull)
    }
}

@Serializable
data class DecisionOut(
    @SerialName("photo_id") val photoId: String,
    val choice: String? = null,
    val rating: Int = 0,
    val color: String? = null,
    val flag: String = "none",
)

@Serializable
data class DecisionsOut(val items: List<DecisionOut>, val revision: Long)

/** Несогласие с оценкой: «photo_id лучше other_id» или «не брак». */
@Serializable
data class FeedbackIn(
    val kind: String,
    @SerialName("photo_id") val photoId: String,
    @SerialName("other_id") val otherId: String? = null,
)

@Serializable
data class AnalyzeIn(val force: Boolean = false, @SerialName("retry_failed") val retryFailed: Boolean = true)

@Serializable
data class ErrorBody(val error: String? = null, val detail: String? = null)

/** Правки групп: номера правок — для отмены (`DELETE /api/v1/edits/{id}`). */
@Serializable
data class EditsOut(val edits: List<Long> = emptyList())

@Serializable
data class KeywordsOut(val keywords: List<String> = emptyList(), val revision: Long? = null)

/** `GET /api/v1/status` — очередь, модели, видеокарта, место (SERVER.md, раздел 11). */
@Serializable
data class ServerStatus(
    @SerialName("uptime_s") val uptimeS: Long = 0,
    val version: String = "",
    val jobs: StatusJobs = StatusJobs(),
    val models: StatusModels = StatusModels(),
    val gpu: List<GpuInfo> = emptyList(),
    val disk: DiskInfo = DiskInfo(),
    val sizes: SizesInfo = SizesInfo(),
    val uploads: UploadsInfo = UploadsInfo(),
)

@Serializable
data class StatusJobs(val queued: Int = 0, val running: List<Job> = emptyList(), val failed: List<Job> = emptyList())

@Serializable
data class StatusModels(val available: Boolean = false, val warnings: List<String> = emptyList())

@Serializable
data class GpuInfo(
    val name: String = "",
    @SerialName("memory_used_mb") val memoryUsedMb: Int? = null,
    @SerialName("memory_total_mb") val memoryTotalMb: Int? = null,
    val utilization: Int? = null,
)

@Serializable
data class DiskInfo(
    val path: String? = null,
    @SerialName("free_bytes") val freeBytes: Long = 0,
    @SerialName("total_bytes") val totalBytes: Long = 0,
    @SerialName("reserve_bytes") val reserveBytes: Long = 0,
)

@Serializable
data class SizesInfo(
    @SerialName("catalog_bytes") val catalogBytes: Long = 0,
    @SerialName("objects_bytes") val objectsBytes: Long = 0,
    @SerialName("parts_bytes") val partsBytes: Long = 0,
)

@Serializable
data class UploadsInfo(val objects: Int = 0, val unreadable: Int = 0, @SerialName("open_batches") val openBatches: Int = 0)

/** `GET /api/v1/env` — что умеет сервер для этого клиента. */
@Serializable
data class ServerEnv(
    val version: String = "",
    val models: EnvModels = EnvModels(),
    val warnings: List<String> = emptyList(),
    val workers: Int? = null,
    val capabilities: Capabilities = Capabilities(),
)

@Serializable
data class EnvModels(
    val available: Boolean = false,
    val gpu: Boolean? = null,
    @SerialName("device_requested") val deviceRequested: String? = null,
    val faces: Boolean = false,
    val focus: Boolean = false,
)

@Serializable
data class Capabilities(
    @SerialName("path_import") val pathImport: Boolean = false,
    @SerialName("copy_export") val copyExport: Boolean = false,
    val vlm: Boolean = false,
)
