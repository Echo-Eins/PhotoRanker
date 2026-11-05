package org.photoranker.core.manifest

import org.photoranker.core.api.JSON
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Образец — по PLATFORM.md 4.1–4.3, проверен схемой сервера (tests/test_android_core.py). */
class ManifestTest {
    private val sample: Manifest by lazy {
        val text = javaClass.getResource("/manifest-sample.json")!!.readText()
        JSON.decodeFromString(Manifest.serializer(), text)
    }

    @Test
    fun `parses the sample and tolerates unknown fields`() {
        val m = sample
        assertEquals(57, m.revision)
        assertEquals(6, m.photos.size)
        assertEquals(2, m.groups.size)
        assertEquals(6, m.count("photos"))
        val best = m.photos.first { it.photoId.endsWith("a001") }
        assertEquals("best", best.decision.value)
        assertEquals("Лучший в серии из 3", best.decision.system?.reason)
        assertEquals("IMG_0412.jpg", best.fileName)
        val extra = JSON.decodeFromString(
            Manifest.serializer(),
            """{"revision":1,"shoot":{"id":"s","name":"n"},"photos":[{"photo_id":"p","новое":1,"decision":{"value":"keep","источник":"?"}}],"что_то":true}""",
        )
        assertEquals("keep", extra.photos[0].decision.value)
    }

    @Test
    fun `blocks go by time, best first inside a series, singles in between`() {
        val blocks = Order.blocks(sample)
        assertEquals(listOf("ser_aaaa", null, "ser_bbbb"), blocks.map { it.seriesId })
        assertEquals(listOf("a001", "a002", "a003"), blocks[0].photos.map { it.photoId.takeLast(4) })
        assertEquals(listOf("best", "keep", "reject"), blocks[0].photos.map { it.decision.value })
        assertTrue(blocks[2].contested)
        assertEquals("c001", blocks[1].photos.single().photoId.takeLast(4))
        assertEquals(listOf("a001", "a002", "a003", "c001", "b001", "b002"), Order.flat(sample).map { it.photoId.takeLast(4) })
    }

    @Test
    fun `filters keep the series order and drop empty series`() {
        val rejects = Order.blocks(sample, Filter.REJECT)
        assertEquals(1, rejects.size)
        assertEquals("a003", rejects[0].photos.single().photoId.takeLast(4))
        val best = Order.blocks(sample, Filter.BEST)
        assertEquals(listOf("ser_aaaa", null, "ser_bbbb"), best.map { it.seriesId })
        assertEquals(mapOf("best" to 3, "keep" to 1, "reject" to 1, "review" to 1), Order.counts(sample))
    }

    @Test
    fun `delta replaces changed photos and removes the removed`() {
        val delta = JSON.decodeFromString(
            Manifest.serializer(),
            """{"revision":60,"base_revision":57,"shoot":{"id":"8826dd8d1e2f4a5b","name":"Прогулка"},
               "photos":[{"photo_id":"b2c4000000000000000000000000a002","decision":{"value":"best","rating":5,"source":"user"}}],
               "groups":[],"removed":{"photos":["b2c4000000000000000000000000a003"],"groups":["ser_bbbb"]}}""",
        )
        val merged = sample.apply(delta)
        assertEquals(60, merged.revision)
        assertNull(merged.baseRevision)
        assertEquals(5, merged.photos.size)
        assertEquals("best", merged.photos.first { it.photoId.endsWith("a002") }.decision.value)
        assertEquals(listOf("ser_aaaa"), merged.groups.map { it.id })
        assertEquals(6, merged.count("photos"), "сводка остаётся прежней, если разница без неё")
        assertFailsWith<IllegalArgumentException> { sample.apply(delta.copy(baseRevision = 3)) }
        val full = delta.copy(baseRevision = null)
        assertEquals(1, sample.apply(full).photos.size, "манифест целиком заменяет всё")
    }

    @Test
    fun `optimistic user choice`() {
        val m = sample.withUserChoice("b2c4000000000000000000000000a002", "reject", null, "2026-11-06T00:00:00+03:00")
        val p = m.photos.first { it.photoId.endsWith("a002") }
        assertEquals("reject", p.decision.value)
        assertEquals(-1, p.decision.rating)
        assertEquals("user", p.decision.source)
        assertNotNull(p.decision.user)
        val cleared = m.withUserChoice("b2c4000000000000000000000000a002", null, null, "t")
        assertEquals("keep", cleared.photos.first { it.photoId.endsWith("a002") }.decision.value, "снятый выбор — решение системы")
    }
}
