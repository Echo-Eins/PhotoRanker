package org.photoranker.core.export

import org.photoranker.core.api.JSON
import org.photoranker.core.manifest.Manifest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ObsidianTest {
    private val sample: Manifest by lazy {
        JSON.decodeFromString(Manifest.serializer(), javaClass.getResource("/manifest-sample.json")!!.readText())
    }

    @Test
    fun `note has frontmatter, series with embeds, a table and groups`() {
        val note = Obsidian.note(sample, Obsidian.Options(folder = "Прогулка", serverName = "Дом-ПК"))
        assertEquals("Прогулка.md", note.fileName)
        val md = note.markdown
        assertTrue(md.startsWith("---\ntitle: \"Прогулка\"\n"))
        assertTrue("frames: 6" in md && "best: 3" in md && "reject: 1" in md)
        assertTrue("## Серии" in md && "## Таблица" in md)
        assertFalse("## Группы" in md, "в образце только серии — раздела групп нет")
        assertTrue("![[Прогулка/IMG_0412.jpg|240]] **лучший** 1/3 ★★★★ — Лучший в серии из 3" in md, md)
        assertTrue("#photoranker/брак" in md && "#photoranker/находка/eyes-closed" in md)
        // в таблице Obsidian черта внутри ссылки экранируется: [[файл\|имя]]
        assertTrue("| [[Прогулка/IMG_0412.jpg\\|IMG_0412.jpg]] | лучший | 4 |" in md, md)
        // брак без вложения — только имя файла
        assertTrue("`IMG_0414.jpg`" in md)
        assertEquals(listOf("IMG_0413.jpg", "IMG_0412.jpg", "IMG_0421.jpg", "IMG_0420.jpg", "IMG_0417.jpg"), note.attachments.map { it.fileName })
    }

    @Test
    fun `attachment modes and safe names`() {
        val none = Obsidian.note(sample, Obsidian.Options(attach = Obsidian.Attach.NONE, folder = "x"))
        assertTrue(none.attachments.isEmpty())
        assertFalse("![[" in none.markdown)
        val all = Obsidian.note(sample, Obsidian.Options(attach = Obsidian.Attach.ALL, folder = "x"))
        assertEquals(6, all.attachments.size)
        assertEquals("Свадьба Ани Пети", Obsidian.safeName("Свадьба: Ани/Пети?"))
        assertEquals("Съёмка", Obsidian.safeName("***"))
    }
}
