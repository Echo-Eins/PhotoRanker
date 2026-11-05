package org.photoranker.core.upload

import kotlinx.serialization.Serializable

enum class Phase {
    /** Хэши считаются, пакеты объявляются. */
    HASHING,
    UPLOADING,
    PAUSED,
    /** Ждём сеть или сервер (повтор с паузой). */
    WAITING,
    /** Всё отдано и закрыто; анализ — дело сервера. */
    DONE,
    CANCELLED,
    /** Остановлено с причиной (нет места, отозван токен). */
    FAILED,
}

@Serializable
data class FileError(val clientPath: String, val message: String)

@Serializable
data class Progress(
    val phase: Phase = Phase.HASHING,
    val shootId: String? = null,
    /** Файлов в источнике (кадров и спутников). */
    val files: Int = 0,
    val hashed: Int = 0,
    val declared: Int = 0,
    /** Объектов к загрузке и сколько из них уже на сервере целиком. */
    val objectsTotal: Int = 0,
    val objectsDone: Int = 0,
    /** Было на сервере до нас — не передавалось. */
    val present: Int = 0,
    val bytesTotal: Long = 0,
    val bytesSent: Long = 0,
    val bytesPresent: Long = 0,
    /** Скорость передачи, байт/с, скользящее среднее за 10 с. */
    val speed: Double = 0.0,
    val etaSeconds: Long? = null,
    val errors: List<FileError> = emptyList(),
    /** Почему ждём или почему остановились — словами. */
    val message: String? = null,
    val batches: List<String> = emptyList(),
) {
    val bytesRemaining: Long get() = (bytesTotal - bytesPresent - bytesSent).coerceAtLeast(0)
    val fraction: Float
        get() {
            val need = bytesTotal - bytesPresent
            return if (need <= 0) if (phase == Phase.DONE) 1f else 0f else (bytesSent.toFloat() / need).coerceIn(0f, 1f)
        }
    val finished: Boolean get() = phase == Phase.DONE || phase == Phase.CANCELLED || phase == Phase.FAILED
}

@Serializable
data class Report(
    val shootId: String?,
    val batches: List<String>,
    val frames: Int,
    val uploadedBytes: Long,
    val presentBefore: Int,
    val errors: List<FileError>,
    val cancelled: Boolean,
)

/** Скользящая скорость: сумма байт за окно, деление на длину окна. */
class SpeedMeter(private val windowMs: Long = 10_000, private val now: () -> Long = System::currentTimeMillis) {
    private val samples = ArrayDeque<Pair<Long, Long>>()
    private var sum = 0L

    @Synchronized
    fun add(bytes: Long) {
        val t = now()
        samples.addLast(t to bytes)
        sum += bytes
        trim(t)
    }

    @Synchronized
    fun bytesPerSecond(): Double {
        val t = now()
        trim(t)
        if (samples.isEmpty()) return 0.0
        val span = (t - samples.first().first).coerceAtLeast(1_000)
        return sum * 1000.0 / span
    }

    private fun trim(t: Long) {
        while (samples.isNotEmpty() && t - samples.first().first > windowMs) {
            sum -= samples.removeFirst().second
        }
    }
}
