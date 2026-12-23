package org.photoranker.app.data

import android.content.Context
import android.util.AtomicFile
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.photoranker.core.upload.Report
import java.io.File

/** Один файл источника: адрес content://, путь для манифеста, размер, время изменения. */
@Serializable
data class SourceItem(val uri: String, val clientPath: String, val size: Long, val mtime: String?)

/** Что отправить: сервер, съёмка (новая по имени или существующая по id), файлы. */
@Serializable
data class ImportSpec(
    val id: String,
    val serverId: String,
    val shootName: String,
    val shootId: String?,
    /** Откуда: «Галерея · Camera», «Папка · DCIM». */
    val sourceLabel: String,
    val items: List<SourceItem>,
    val createdAt: String,
) {
    val bytes: Long get() = items.sumOf { it.size }
}

enum class ImportState { QUEUED, RUNNING, DONE, CANCELLED, FAILED }

@Serializable
data class ImportRecord(
    val spec: ImportSpec,
    val state: ImportState = ImportState.QUEUED,
    val report: Report? = null,
    val message: String? = null,
    val finishedAt: String? = null,
) {
    val id: String get() = spec.id
    val shootId: String? get() = report?.shootId ?: spec.shootId
}

/**
 * Очередь отправок и их итоги — файл JSON: после перезапуска приложения незаконченная
 * отправка продолжается сама (сервер помнит принятое, повторно ничего не передаётся).
 */
class ImportStore(context: Context) {
    @Serializable
    private data class Saved(val imports: List<ImportRecord> = emptyList())

    private val file = AtomicFile(File(context.applicationContext.filesDir, "imports.json"))
    private val json = Json { ignoreUnknownKeys = true }
    private val _state = MutableStateFlow(load())
    val state: StateFlow<List<ImportRecord>> = _state

    fun get(id: String): ImportRecord? = _state.value.firstOrNull { it.id == id }

    fun add(spec: ImportSpec) {
        _state.update { listOf(ImportRecord(spec)) + it }
        save()
    }

    fun update(id: String, change: (ImportRecord) -> ImportRecord) {
        _state.update { list -> list.map { if (it.id == id) change(it) else it } }
        save()
    }

    fun remove(id: String) {
        _state.update { list -> list.filterNot { it.id == id } }
        save()
    }

    /** Что ещё не доделано — в порядке постановки (старые первыми). */
    fun pending(): List<ImportRecord> =
        _state.value.filter { it.state == ImportState.QUEUED || it.state == ImportState.RUNNING }.asReversed()

    private fun load(): List<ImportRecord> = runCatching {
        json.decodeFromString(Saved.serializer(), file.readFully().decodeToString()).imports
    }.getOrDefault(emptyList())
        // прерванное перезапуском — снова в очередь
        .map { if (it.state == ImportState.RUNNING) it.copy(state = ImportState.QUEUED) else it }

    @Synchronized
    private fun save() {
        var finished = 0
        val retained = _state.value.filter {
            it.state == ImportState.QUEUED || it.state == ImportState.RUNNING || finished++ < 50
        }
        val bytes = json.encodeToString(Saved.serializer(), Saved(retained)).encodeToByteArray()
        val stream = file.startWrite()
        try {
            stream.write(bytes)
            file.finishWrite(stream)
        } catch (e: Exception) {
            file.failWrite(stream)
            throw e
        }
    }
}
