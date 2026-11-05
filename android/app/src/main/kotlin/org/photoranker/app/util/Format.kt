package org.photoranker.app.util

import android.content.Context
import org.photoranker.app.R
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle
import java.util.Locale
import kotlin.math.roundToInt

object Format {
    private val ru: Boolean get() = Locale.getDefault().language == "ru"

    fun bytes(n: Long): String {
        val units = if (ru) arrayOf("Б", "КБ", "МБ", "ГБ", "ТБ") else arrayOf("B", "KB", "MB", "GB", "TB")
        if (n < 1024) return "$n ${units[0]}"
        var v = n.toDouble() / 1024
        var i = 1
        while (v >= 1000 && i < units.lastIndex) {
            v /= 1024
            i++
        }
        return if (v >= 100) "${v.roundToInt()} ${units[i]}" else String.format(Locale.getDefault(), "%.1f %s", v, units[i])
    }

    fun speed(bps: Double): String = if (bps <= 0) "" else bytes(bps.toLong()) + if (ru) "/с" else "/s"

    fun duration(seconds: Long): String {
        val (s, min, h) = if (ru) Triple("с", "мин", "ч") else Triple("s", "min", "h")
        if (seconds < 60) return "$seconds $s"
        val m = seconds / 60
        if (m < 60) return "$m $min"
        val hours = m / 60
        return "$hours $h ${m % 60} $min"
    }

    fun eta(context: Context, seconds: Long?): String? = seconds?.let { context.getString(R.string.eta, duration(it)) }

    /** ISO 8601 (со смещением или без) → «7 окт., 14:03». */
    fun time(iso: String?): String {
        if (iso.isNullOrBlank()) return ""
        return runCatching {
            val local = parseLocal(iso)
            local.format(DateTimeFormatter.ofPattern("d MMM, HH:mm", Locale.getDefault()))
        }.getOrDefault(iso.take(16).replace('T', ' '))
    }

    fun date(iso: String?): String {
        if (iso.isNullOrBlank()) return ""
        return runCatching {
            parseLocal(iso).toLocalDate().format(DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM))
        }.getOrDefault(iso.take(10))
    }

    fun clock(iso: String?): String =
        runCatching { parseLocal(iso!!).format(DateTimeFormatter.ofPattern("HH:mm", Locale.getDefault())) }.getOrDefault("")

    /** Время по часам камеры: смещение, если есть, не переводится в пояс телефона. */
    private fun parseLocal(iso: String): LocalDateTime = runCatching {
        OffsetDateTime.parse(iso).toLocalDateTime()
    }.getOrElse { LocalDateTime.parse(iso.removeSuffix("Z")) }

    fun dateFromEpoch(ms: Long): LocalDate = Instant.ofEpochMilli(ms).atZone(ZoneId.systemDefault()).toLocalDate()

    fun exposure(seconds: Double?): String? {
        seconds ?: return null
        return if (seconds >= 1) String.format(Locale.getDefault(), "%.1f с", seconds) else "1/${(1 / seconds).roundToInt()}"
    }
}
