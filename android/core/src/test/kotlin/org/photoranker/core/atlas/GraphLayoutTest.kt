package org.photoranker.core.atlas

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlin.math.hypot
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Перенос `tests/web/graphlayout_test.mjs`: решётка без наложений, узлы не пересекаются, детерминизм. */
class GraphLayoutTest {
    /** Синтетическая область: `clusters` сгустков по `each` кадров, событие на всех, решения по кругу. */
    private fun model(clusters: Int, each: Int, seed: Int = 1, withSim: Boolean = true): AtlasModel {
        val rnd = Random(seed)
        val n = clusters * each
        val groups = ArrayList<AtlasGroup>()
        groups.add(AtlasGroup("evt_1", "event", "День", size = n))
        for (c in 0 until clusters) groups.add(AtlasGroup("vis_$c", "visual", "Сгусток $c", size = each))
        val decisions = listOf("best", "keep", "review", "reject", "duplicate")
        val sim = FloatArray(n * 3)
        val cols = AtlasColumns(
            id = List(n) { "p%032d".format(it).take(32) },
            t = List(n) { 1_700_000_000.0 + it * 60 },
            decision = List(n) { it % 5 },
            rating = List(n) { it % 6 },
            score = List(n) { rnd.nextDouble(-2.0, 1.0) },
            blur = List(n) { rnd.nextDouble(0.5, 6.0) },
            exposure = List(n) { rnd.nextDouble(0.1, 0.9) },
            w = List(n) { 4000 },
            h = List(n) { 3000 },
            groups = List(n) { i -> listOf(0, 1 + i / each) },
            cell = List(n) { it },
        )
        for (i in 0 until n) {
            val c = i / each
            sim[i * 3] = (c * 10 + rnd.nextDouble(-1.0, 1.0)).toFloat()
            sim[i * 3 + 1] = (c % 3 * 7 + rnd.nextDouble(-1.0, 1.0)).toFloat()
            sim[i * 3 + 2] = rnd.nextDouble(-1.0, 1.0).toFloat()
        }
        val edges = (0 until clusters - 1).map { c -> JsonArray(listOf(JsonPrimitive(1 + c), JsonPrimitive(2 + c), JsonPrimitive(0.7), JsonPrimitive("similar"))) }
        val snap = AtlasSnapshot(base = "b", seq = 1, n = n, decisions = decisions, photos = cols, groups = groups, hubEdges = edges)
        return AtlasModel(snap, if (withSim) sim else null)
    }

    @Test
    fun `disc cells grow by rings and the block shape is wider than tall`() {
        val cells = GraphLayout.discCells(50)
        assertEquals(0f, cells[0])
        assertEquals(0f, cells[1])
        var prev = 0.0
        for (k in 0 until 50) {
            val d = hypot(cells[k * 2].toDouble(), cells[k * 2 + 1].toDouble())
            assertTrue(d + 1e-9 >= prev, "клетки по удалению")
            prev = d
        }
        assertEquals(6 to 4, GraphLayout.blockShape(20))
        assertEquals(1 to 1, GraphLayout.blockShape(1))
        assertTrue(GraphLayout.discRadius(1) < GraphLayout.discRadius(10))
    }

    @Test
    fun `similarity layout has no overlaps, hubs apart, edges mapped, and is deterministic`() {
        val m = model(6, 40)
        val a = GraphLayout.layout(m, "similarity")
        assertEquals(6, a.hubs.size)
        assertFalse(GraphLayout.overlaps(a.pos), "у каждого кадра своя клетка")
        for (i in 0 until m.n) assertFalse(a.pos[i * 2].isNaN())
        for (x in a.hubs.indices) for (y in x + 1 until a.hubs.size) {
            val h1 = a.hubs[x]
            val h2 = a.hubs[y]
            val d = hypot(h1.x - h2.x, h1.y - h2.y)
            assertTrue(d >= h1.r + h2.r + GraphLayout.GAP - 1.5, "узлы $x и $y слишком близко: $d")
        }
        assertEquals(5, a.edges.size)
        val b = GraphLayout.layout(model(6, 40), "similarity")
        assertContentEquals(a.pos, b.pos, "тот же вход — те же места")
        // в диске лучшие ближе к центру, чем брак
        val h = a.hubs[0]
        val best = h.members.first { m.decisionName(it) == "best" }
        val reject = h.members.last { m.decisionName(it) == "reject" }
        fun dist(i: Int) = hypot(a.pos[i * 2] - h.x, a.pos[i * 2 + 1] - h.y)
        assertTrue(dist(best) <= dist(reject))
    }

    @Test
    fun `time and quality layouts are blocks in rows`() {
        val m = model(3, 30)
        val t = GraphLayout.layout(m, "time")
        assertEquals(1, t.hubs.size)
        assertEquals(GraphLayout.Shape.BLOCK, t.hubs[0].shape)
        assertFalse(GraphLayout.overlaps(t.pos))
        val q = GraphLayout.layout(m, "quality")
        assertEquals(5, q.hubs.size)
        assertEquals(listOf("Лучшие", "Оставить", "Проверить", "Дубликаты", "Брак"), q.hubs.sortedBy { it.x + it.y * 1000 }.map { it.name })
        assertFalse(GraphLayout.overlaps(q.pos))
    }

    @Test
    fun `orphans go to the nearest cluster or to their own node`() {
        val m = model(2, 10)
        val cols = m.snapshot.photos.copy(groups = m.snapshot.photos.groups.mapIndexed { i, g -> if (i < 3) listOf(0) else g })
        val withOrphans = AtlasModel(m.snapshot.copy(photos = cols), m.sim)
        val r = GraphLayout.layout(withOrphans, "similarity")
        assertTrue((0 until 3).all { r.soft[it] }, "рядом со сгустком — мягко к нему")
        val noSim = AtlasModel(m.snapshot.copy(photos = cols), null)
        val r2 = GraphLayout.layout(noSim, "similarity")
        assertTrue(r2.hubs.any { it.kind == "orphans" })
    }

    @Test
    fun `focus sequence orders and sections`() {
        val m = model(1, 25)
        val members = IntArray(25) { it }
        val defects = GraphLayout.focusSequence(m, members, "defects")
        assertEquals(listOf("Брак", "Проверить", "Дубликаты", "Остальные — по качеству"), defects.sections.map { it.title })
        assertEquals(25, defects.seq.size)
        assertEquals("reject", m.decisionName(defects.seq[0]))
        val quality = GraphLayout.focusSequence(m, members, "quality")
        assertEquals("Лучшие", quality.sections[0].title)
        val time = GraphLayout.focusSequence(m, members, "time", 0)
        assertTrue(time.sections.size >= 1 && time.seq.size == 25)
        val similar = GraphLayout.focusSequence(m, members, "similar")
        assertEquals(25, similar.seq.toSet().size)
        val blur = GraphLayout.focusSequence(m, members, "blur")
        assertTrue(m.blur[blur.seq[0]] >= m.blur[blur.seq[1]])
        val focus = GraphLayout.focusLayout(m, members, "defects", 1.0)
        assertFalse(GraphLayout.overlaps(focus.pos))
        assertEquals(4, focus.hubs.size)
    }

    @Test
    fun `tower spiral keeps sections on fresh turns and columns apart`() {
        val sections = listOf(GraphLayout.Section("Брак", 0, 5), GraphLayout.Section("Остальные", 5, 40))
        val t = Tower.layout(40, sections)
        assertEquals(12, t.perTurn)
        assertEquals(2, t.sections.size)
        assertEquals(0.0, t.sections[0].theta)
        assertEquals(0.0, t.sections[1].theta % (2 * Math.PI), 1e-6)
        assertTrue(t.y[5] < t.y[4] - Tower.GAP + 1e-6, "раздел — ниже на зазор")
        for (k in 1 until 40) assertTrue(t.theta[k] > t.theta[k - 1])
        val at = Tower.at(t, 2.5)
        assertEquals((t.theta[2] + t.theta[3]) / 2.0, at[0], 1e-6)
        val out = ArrayList<Tower.Card>()
        Tower.project(t, 7.0, 2.2, 800.0, 1080f, 1600f, { 1.33f }, out, ArrayList())
        assertTrue(out.isNotEmpty())
        assertTrue(out.last().facing > 0.9f, "ближайшая карточка — перед глазами")
        assertTrue(out.zipWithNext().all { (a, b) -> a.depth >= b.depth }, "от дальних к ближним")
        assertEquals(7, Tower.nearest(t, 7.2))
        assertEquals(1, Tower.sectionAt(t, 7.0))
    }
}
