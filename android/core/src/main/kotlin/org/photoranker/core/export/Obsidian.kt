package org.photoranker.core.export

import org.photoranker.core.manifest.Group
import org.photoranker.core.manifest.Manifest
import org.photoranker.core.manifest.Order
import org.photoranker.core.manifest.Photo
import java.time.OffsetDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * Экспорт съёмки в хранилище Obsidian (PLATFORM.md, раздел 8: заметки со ссылками и
 * превью): одна заметка Markdown на съёмку — свойства в начале (frontmatter), серии с
 * вложениями `![[…]]`, таблица всех кадров, группы; вложения — превью кадров в папке рядом.
 * Чистая функция от манифеста: что писать, решает платформа.
 */
object Obsidian {
    enum class Attach { NONE, PICKS, ALL }

    data class Options(
        val attach: Attach = Attach.PICKS,
        /** папка вложений внутри хранилища, относительно заметки: «<Съёмка>» */
        val folder: String,
        val serverName: String = "",
        /** ширина встроенного превью в заметке */
        val embedWidth: Int = 240,
    )

    data class Attachment(val photoId: String, val fileName: String)

    data class Note(val fileName: String, val markdown: String, val attachments: List<Attachment>)

    private val DECISION_RU = mapOf("best" to "лучший", "keep" to "оставить", "review" to "спорный", "reject" to "брак", "duplicate" to "дубликат")
    private val GROUP_KIND_RU = mapOf(
        "event" to "Событие", "scene" to "Сцена", "series" to "Серия", "visual" to "Сгусток", "person" to "Человек",
        "animal" to "Животное", "place" to "Место", "finding" to "Находка", "decision" to "Решение", "album" to "Альбом", "manual" to "Коллекция",
    )

    /** Имя файла без знаков, запрещённых в именах и ссылках Obsidian. */
    fun safeName(s: String): String =
        s.replace(Regex("[\\\\/:*?\"<>|#^\\[\\]]"), " ").replace(Regex("\\s+"), " ").trim().ifEmpty { "Съёмка" }.take(120)

    fun note(manifest: Manifest, o: Options): Note {
        val name = safeName(manifest.shoot.name)
        val blocks = Order.blocks(manifest)
        val counts = Order.counts(manifest)
        val attachments = LinkedHashMap<String, Attachment>() // photoId → файл
        val used = HashSet<String>()
        fun wanted(p: Photo): Boolean = when (o.attach) {
            Attach.NONE -> false
            Attach.ALL -> true
            Attach.PICKS -> p.decision.value == "best" || p.decision.value == "keep" || p.decision.value == "review"
        }
        for (p in manifest.photos) {
            if (!wanted(p)) continue
            var file = safeName(p.fileName).substringBeforeLast('.') + ".jpg"
            if (!used.add(file.lowercase())) {
                file = safeName(p.fileName).substringBeforeLast('.') + "-" + p.photoId.take(6) + ".jpg"
                used.add(file.lowercase())
            }
            attachments[p.photoId] = Attachment(p.photoId, file)
        }
        fun embed(p: Photo): String {
            val a = attachments[p.photoId] ?: return "`${p.fileName}`"
            return "![[${o.folder}/${a.fileName}|${o.embedWidth}]]"
        }
        fun link(p: Photo): String {
            val a = attachments[p.photoId] ?: return "`${p.fileName}`"
            return "[[${o.folder}/${a.fileName}|${p.fileName}]]"
        }
        val series = manifest.groups.filter { it.kind == "series" }.associateBy { it.id }

        val sb = StringBuilder()
        sb.appendLine("---")
        sb.appendLine("title: \"${name.replace("\"", "'")}\"")
        sb.appendLine("photoranker: shoot")
        sb.appendLine("shoot_id: ${manifest.shoot.id}")
        if (o.serverName.isNotBlank()) sb.appendLine("server: \"${o.serverName.replace("\"", "'")}\"")
        sb.appendLine("revision: ${manifest.revision}")
        manifest.shoot.first?.let { sb.appendLine("from: ${date(it)}") }
        manifest.shoot.last?.let { sb.appendLine("to: ${date(it)}") }
        sb.appendLine("frames: ${manifest.photos.size}")
        for (d in listOf("best", "keep", "review", "reject", "duplicate")) sb.appendLine("$d: ${counts[d] ?: 0}")
        sb.appendLine("tags:")
        sb.appendLine("  - photoranker")
        sb.appendLine("---")
        sb.appendLine()
        sb.appendLine("# $name")
        sb.appendLine()
        val when_ = listOfNotNull(manifest.shoot.first?.let { human(it) }, manifest.shoot.last?.takeIf { date(it) != date(manifest.shoot.first ?: "") }?.let { human(it) })
            .joinToString(" — ")
        sb.appendLine(
            listOfNotNull(
                frames(manifest.photos.size),
                when_.ifEmpty { null },
                "лучших ${counts["best"] ?: 0}, оставить ${counts["keep"] ?: 0}, спорных ${counts["review"] ?: 0}, брак ${counts["reject"] ?: 0}",
            ).joinToString(" · ") + ". Разметка PhotoRanker, ревизия ${manifest.revision}.",
        )
        sb.appendLine()

        sb.appendLine("## Серии")
        sb.appendLine()
        for (b in blocks) {
            val title = b.name ?: series[b.seriesId ?: ""]?.name ?: if (b.seriesId == null) "Одиночный кадр" else b.seriesId
            sb.appendLine("### ${if (b.seriesId == null) "Одиночный · " + b.photos.first().fileName else title}${if (b.contested) " · спорная" else ""}")
            sb.appendLine()
            for (p in b.photos) {
                val d = p.decision
                val stars = if (d.rating > 0) " " + "★".repeat(d.rating.coerceAtMost(5)) else ""
                val rank = d.system?.let { s -> if (s.rank != null && s.of != null) " ${s.rank}/${s.of}" else "" } ?: ""
                val reason = d.system?.reason?.let { " — $it" } ?: ""
                val user = if (d.source == "user") " (решение пользователя)" else ""
                val tags = buildList {
                    add("#photoranker/${DECISION_RU[d.value] ?: d.value}")
                    for (f in p.findings) if (f.effect != "info") add("#photoranker/находка/${f.code.replace('.', '-')}")
                }.joinToString(" ")
                sb.appendLine("- ${embed(p)} **${DECISION_RU[d.value] ?: d.value}**$rank$stars$user$reason $tags")
            }
            sb.appendLine()
        }

        sb.appendLine("## Таблица")
        sb.appendLine()
        sb.appendLine("| Кадр | Решение | ★ | Серия | Снято | Причина |")
        sb.appendLine("|---|---|---|---|---|---|")
        for (b in blocks) for (p in b.photos) {
            val d = p.decision
            val cells = listOf(
                link(p),
                DECISION_RU[d.value] ?: d.value,
                if (d.rating > 0) d.rating.toString() else "",
                b.name ?: "",
                p.capture.time?.let { human(it) } ?: "",
                d.system?.reason ?: "",
            ).map { it.replace("|", "\\|").replace("\n", " ") }
            sb.appendLine("| ${cells.joinToString(" | ")} |")
        }
        sb.appendLine()

        val others = manifest.groups.filter { it.kind != "series" }.sortedWith(compareBy({ it.kind }, { -it.size }))
        if (others.isNotEmpty()) {
            sb.appendLine("## Группы")
            sb.appendLine()
            for (g in others) sb.appendLine("- ${GROUP_KIND_RU[g.kind] ?: g.kind}: ${g.name.ifEmpty { g.id }} (${frames(g.size)})")
            sb.appendLine()
        }
        return Note("$name.md", sb.toString(), attachments.values.toList())
    }

    private fun date(iso: String): String = runCatching { OffsetDateTime.parse(iso).toLocalDate().toString() }.getOrDefault(iso.take(10))

    private fun human(iso: String): String = runCatching {
        OffsetDateTime.parse(iso).format(DateTimeFormatter.ofPattern("d MMM yyyy, HH:mm", Locale.forLanguageTag("ru")))
    }.getOrDefault(iso.take(16).replace('T', ' '))

    private fun frames(n: Int): String {
        val mod10 = n % 10
        val mod100 = n % 100
        val word = when {
            mod100 in 11..14 -> "кадров"
            mod10 == 1 -> "кадр"
            mod10 in 2..4 -> "кадра"
            else -> "кадров"
        }
        return "$n $word"
    }

    @Suppress("unused")
    private fun Group.title(): String = name.ifEmpty { id }
}
