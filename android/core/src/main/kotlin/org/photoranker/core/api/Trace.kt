package org.photoranker.core.api

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// Журнал решений (docs/SERVER.md, раздел 11; ANDROID.md, раздел 5в): как система выбирала
// кадр — шаги с исполнителями — и хроника съёмки. Только чтение; режим разработчика.

/** Шаг выбора: stage — perception, series, judge, doubt, consultant, human, final; kind —
 *  model, measure, rule, judge, consultant, human, system; status — ok, error, pending,
 *  blocked, skipped, waiting, running. */
@Serializable
data class TraceStep(
    val id: String,
    val stage: String,
    val actor: String,
    val kind: String,
    val kindText: String = "",
    val what: String = "",
    val status: String,
    val summary: String = "",
    val details: List<String> = emptyList(),
    val seconds: Double? = null,
    val device: String? = null,
    val at: String? = null,
)

/** Задание съёмки, идущее сейчас: «сейчас» в панели. */
@Serializable
data class TraceJob(
    val id: Long,
    val kind: String,
    val kindText: String = "",
    val state: String = "",
    val done: Long = 0,
    val total: Long = 0,
    val message: String = "",
)

/** Кадр серии рядом с этим: место, исход и итог тем же правилом, что манифест. */
@Serializable
data class TraceMember(
    val id: String,
    val name: String = "",
    val rank: Int = 0,
    val outcome: String? = null,
    val score: Double? = null,
    val value: String = "",
    val self: Boolean = false,
)

@Serializable
data class TraceFinal(val value: String, val text: String = "", val source: String = "")

@Serializable
data class PhotoTrace(
    val shoot: String,
    val photo: String,
    val name: String = "",
    val revision: Long = 0,
    val jobs: List<TraceJob> = emptyList(),
    val steps: List<TraceStep> = emptyList(),
    val series: List<TraceMember> = emptyList(),
    @SerialName("final") val result: TraceFinal? = null,
)

/** Запись хроники; level — info, doubt, ok, warn, error. */
@Serializable
data class JournalEntry(
    val at: String,
    val actor: String,
    val kind: String,
    val text: String,
    val photo: String? = null,
    val photoName: String? = null,
    val level: String = "info",
    val details: List<String> = emptyList(),
)

/** Сводка цикла: сколько кадров видели наблюдатели, сколько серий, сомнений, вопросов
 *  консультанту и принятых ответов, решений человека. */
@Serializable
data class JournalSummary(
    val photos: Int = 0,
    val perceived: Int = 0,
    val observers: Int = 0,
    val series: Int? = null,
    val disputed: Int = 0,
    val consulted: Int = 0,
    val accepted: Int = 0,
    val human: Int = 0,
)

@Serializable
data class Journal(
    val shoot: String,
    val revision: Long = 0,
    val jobs: List<TraceJob> = emptyList(),
    val summary: JournalSummary = JournalSummary(),
    val entries: List<JournalEntry> = emptyList(),
)
