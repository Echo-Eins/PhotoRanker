package org.photoranker.core.atlas

import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Раскладка графа Атласа (docs/ATLAS.md, раздел 5; перенос `ui/atlas/graphlayout.js`): узлы —
 * группы (сгустки, события, люди, места, решения), кадры — плотным диском или блоком на
 * целочисленной решётке вокруг своего узла. Наложений нет по устройству: у каждого кадра своя
 * клетка (сторона клетки — единица мира), узлы не пересекаются. Детерминированно: тот же
 * вход — те же координаты.
 */
object GraphLayout {
    val HUB_KIND = mapOf("similarity" to "visual", "time" to "event", "people" to "person", "places" to "place", "quality" to "decision")
    private val DISC_MODES = setOf("similarity", "people", "places")
    val DECISION_ORDER = listOf("best", "keep", "review", "duplicate", "reject")
    val DECISION_TITLES = mapOf("best" to "Лучшие", "keep" to "Оставить", "review" to "Проверить", "duplicate" to "Дубликаты", "reject" to "Брак")
    private val ORPHAN_TITLES = mapOf("visual" to "Без сгустка", "event" to "Без времени", "person" to "Без людей", "place" to "Без места")
    const val GAP = 2.2
    private const val LINK_GAP = 7.0
    private const val BLOCK_ASPECT = 1.5
    private const val FORCE_ITER = 320
    private const val MAX_FORCE_HUBS = 1500
    private const val ROUND_MARGIN = 1.5
    private const val GOLDEN = 2.399963

    enum class Shape { DISC, BLOCK }

    class Hub(
        val key: String,
        val name: String,
        /** visual / event / person / place / decision / orphans / section. */
        val kind: String,
        /** номер группы снимка; −1 — узел без группы (решения, «без сгустка», раздел). */
        val group: Int,
        val decision: String? = null,
    ) {
        var members: IntArray = IntArray(0)
        var core: Int = 0
        var shape: Shape = Shape.DISC
        var r: Double = 0.5
        var coreR: Double = 0.5
        var cols: Int = 1
        var rows: Int = 1
        var w: Double = 1.0
        var h: Double = 1.0
        var x: Double = 0.0
        var y: Double = 0.0
        var labelX: Double = 0.0
        var labelY: Double = 0.0
        var t0: Double = Double.POSITIVE_INFINITY
    }

    data class Edge(val a: Int, val b: Int, val w: Float, val kind: String)

    data class Bounds(val x0: Double, val y0: Double, val x1: Double, val y1: Double) {
        val width: Double get() = x1 - x0
        val height: Double get() = y1 - y0
    }

    class Result(
        val mode: String,
        val hubs: List<Hub>,
        /** центры кадров ×2 в клетках; NaN — кадр не показан. */
        val pos: FloatArray,
        val hubOf: IntArray,
        val soft: BooleanArray,
        val edges: List<Edge>,
        val bounds: Bounds,
        val sections: List<Section> = emptyList(),
        val sequence: IntArray = IntArray(0),
    )

    data class Section(val title: String, val start: Int, val end: Int) {
        val size: Int get() = end - start
    }

    // ---- решётка диска ----
    private var discCache = FloatArray(0)

    /** Первые n клеток решётки по удалению от центра (при равном — по углу): диск растёт кольцами. */
    @Synchronized
    fun discCells(n: Int): FloatArray {
        if (discCache.size / 2 >= n) return discCache
        var r = max(4, ceil(sqrt(n / PI)).toInt() + 2)
        while (true) {
            val pts = ArrayList<IntArray>()
            for (y in -r..r) for (x in -r..r) if (x * x + y * y <= r * r) pts.add(intArrayOf(x, y))
            if (pts.size >= n) {
                pts.sortWith(compareBy<IntArray>({ it[0] * it[0] + it[1] * it[1] }, { atan2(it[1].toDouble(), it[0].toDouble()) }))
                val out = FloatArray(pts.size * 2)
                pts.forEachIndexed { k, p ->
                    out[k * 2] = p[0].toFloat()
                    out[k * 2 + 1] = p[1].toFloat()
                }
                discCache = out
                return out
            }
            r = ceil(r * 1.3).toInt()
        }
    }

    fun discRadius(n: Int): Double {
        if (n <= 0) return 0.5
        val cells = discCells(n)
        val k = n - 1
        return hypot(cells[k * 2].toDouble(), cells[k * 2 + 1].toDouble()) + sqrt(0.5)
    }

    /** Блок из n клеток в порядке чтения: столбцы × строки. */
    fun blockShape(n: Int): Pair<Int, Int> {
        val cols = max(1, min(n, ceil(sqrt(n * BLOCK_ASPECT)).toInt()))
        return cols to max(1, ceil(n.toDouble() / cols).toInt())
    }

    /** Раскладка области: кадры по узлам, узлы по местам, кадры по клеткам. */
    fun layout(m: AtlasModel, mode: String, visibleMask: BooleanArray? = null): Result {
        val kind = HUB_KIND[mode] ?: throw IllegalArgumentException("нет раскладки $mode")
        val pos = FloatArray(m.n * 2) { Float.NaN }
        val hubOf = IntArray(m.n) { -1 }
        val soft = BooleanArray(m.n)
        val visible = (0 until m.n).filter { visibleMask == null || visibleMask[it] }

        val hubs = ArrayList<Hub>()
        val byKey = HashMap<String, Int>()
        val membersOf = ArrayList<ArrayList<Int>>()
        fun hubFor(key: String, make: () -> Hub): Int = byKey.getOrPut(key) {
            hubs.add(make())
            membersOf.add(ArrayList())
            hubs.size - 1
        }
        fun firstOf(i: Int, k: String): Int {
            for (g in m.photoGroups[i]) {
                val group = m.groups.getOrNull(g) ?: continue
                if (group.kind == k && !group.gone) return g
            }
            return -1
        }
        val orphans = ArrayList<Int>()
        for (i in visible) {
            if (kind == "decision") {
                val d = m.decisionName(i)
                hubOf[i] = hubFor("decision:$d") { Hub("decision:$d", DECISION_TITLES[d] ?: d, "decision", -1, d) }
                continue
            }
            val g = firstOf(i, kind)
            if (g < 0) {
                orphans.add(i)
                continue
            }
            hubOf[i] = hubFor("group:$g") { Hub("group:$g", m.groups[g].name, kind, g) }
        }
        for (i in visible) if (hubOf[i] >= 0) membersOf[hubOf[i]].add(i)
        for (k in hubs.indices) hubs[k].core = membersOf[k].size
        val distOf = DoubleArray(m.n)
        if (orphans.isNotEmpty()) {
            val near = if (kind == "visual" && m.sim != null && hubs.isNotEmpty()) nearestHub(m.sim, hubs, membersOf, orphans, distOf) else null
            for ((j, i) in orphans.withIndex()) {
                var h = near?.get(j) ?: -1
                if (h >= 0) soft[i] = true else h = hubFor("orphans:$kind") { Hub("orphans:$kind", ORPHAN_TITLES[kind] ?: "Прочее", "orphans", -1) }
                hubOf[i] = h
                membersOf[h].add(i)
            }
        }

        // ---- порядок внутри узла и форма ----
        val rank = IntArray(m.n) { i -> DECISION_ORDER.indexOf(m.decisionName(i)).let { if (it < 0) 2 else it } }
        fun score(i: Int) = if (m.score[i].isNaN()) Double.NEGATIVE_INFINITY else m.score[i]
        fun time(i: Int) = if (m.t[i].isNaN()) Double.POSITIVE_INFINITY else m.t[i]
        val disc = mode in DISC_MODES
        for ((k, h) in hubs.withIndex()) {
            val list = membersOf[k]
            when (mode) {
                "time" -> list.sortWith(compareBy({ time(it) }, { it }))
                "quality" -> list.sortWith(compareBy({ -score(it) }, { it }))
                else -> list.sortWith(
                    compareBy<Int>({ if (soft[it]) 1 else 0 })
                        .thenBy { if (soft[it]) distOf[it] else rank[it].toDouble() }
                        .thenBy { if (soft[it]) 0.0 else -score(it) }
                        .thenBy { it },
                )
            }
            h.members = list.toIntArray()
            if (disc) {
                h.shape = Shape.DISC
                h.r = discRadius(h.members.size)
                h.coreR = if (h.core < h.members.size) discRadius(h.core) else h.r
            } else {
                h.shape = Shape.BLOCK
                val (cols, rows) = blockShape(h.members.size)
                h.cols = cols
                h.rows = rows
                h.w = cols.toDouble()
                h.h = rows.toDouble()
                h.r = hypot(h.w, h.h) / 2
            }
            h.t0 = h.members.fold(Double.POSITIVE_INFINITY) { a, i -> min(a, time(i)) }
        }

        // ---- места узлов ----
        if (disc && hubs.size <= MAX_FORCE_HUBS) placeForce(m, mode, hubs) else placeRows(mode, hubs)

        // ---- кадры по клеткам ----
        for (h in hubs) {
            if (h.shape == Shape.DISC) {
                val cells = discCells(h.members.size)
                h.members.forEachIndexed { k, i ->
                    pos[i * 2] = (h.x + cells[k * 2]).toFloat()
                    pos[i * 2 + 1] = (h.y + cells[k * 2 + 1]).toFloat()
                }
            } else {
                val x0 = h.x - h.w / 2 + 0.5
                val y0 = h.y - h.h / 2 + 0.5
                h.members.forEachIndexed { k, i ->
                    pos[i * 2] = (x0 + (k % h.cols)).toFloat()
                    pos[i * 2 + 1] = (y0 + (k / h.cols)).toFloat()
                }
            }
            var top = Double.POSITIVE_INFINITY
            for (i in h.members) top = min(top, pos[i * 2 + 1].toDouble())
            h.labelX = h.x
            h.labelY = top - 0.9
        }

        // ---- связи узлов ----
        val hubOfGroup = HashMap<Int, Int>()
        hubs.forEachIndexed { k, h -> if (h.group >= 0) hubOfGroup[h.group] = k }
        val edges = ArrayList<Edge>()
        if (mode == "similarity" || mode == "people") {
            for (e in m.hubEdges) {
                val a = hubOfGroup[e.a] ?: continue
                val b = hubOfGroup[e.b] ?: continue
                if (a != b) edges.add(Edge(a, b, e.w, e.kind))
            }
        }
        return Result(mode, hubs, pos, hubOf, soft, edges, boundsOf(pos, hubs))
    }

    private fun nearestHub(sim: FloatArray, hubs: List<Hub>, membersOf: List<List<Int>>, orphans: List<Int>, distOf: DoubleArray): IntArray {
        val n = hubs.size
        val cx = DoubleArray(n * 3)
        val spread = DoubleArray(n)
        for (k in 0 until n) {
            val members = membersOf[k]
            var x = 0.0
            var y = 0.0
            var z = 0.0
            for (i in members) {
                x += sim[i * 3]
                y += sim[i * 3 + 1]
                z += sim[i * 3 + 2]
            }
            val c = max(1, members.size)
            cx[k * 3] = x / c
            cx[k * 3 + 1] = y / c
            cx[k * 3 + 2] = z / c
            var s = 0.0
            for (i in members) {
                s += sq(sim[i * 3] - cx[k * 3]) + sq(sim[i * 3 + 1] - cx[k * 3 + 1]) + sq(sim[i * 3 + 2] - cx[k * 3 + 2])
            }
            spread[k] = sqrt(s / c)
        }
        var typical = 0.0
        for (k in 0 until n) typical += spread[k]
        typical = max(1e-3, typical / n)
        val out = IntArray(orphans.size) { -1 }
        orphans.forEachIndexed { j, i ->
            var best = -1
            var bd = Double.POSITIVE_INFINITY
            for (k in 0 until n) {
                val d = sq(sim[i * 3] - cx[k * 3]) + sq(sim[i * 3 + 1] - cx[k * 3 + 1]) + sq(sim[i * 3 + 2] - cx[k * 3 + 2])
                if (d < bd) {
                    bd = d
                    best = k
                }
            }
            val d = sqrt(bd)
            distOf[i] = d
            if (best >= 0 && d <= 3 * max(spread[best], typical)) out[j] = best
        }
        return out
    }

    private fun sq(v: Double) = v * v

    /** Узлы-диски: начальные места по смыслу, затем сила: связи стягивают, столкновения разводят. */
    private fun placeForce(m: AtlasModel, mode: String, hubs: List<Hub>) {
        val n = hubs.size
        val seeds = DoubleArray(n * 2)
        if (mode == "similarity" && m.sim != null) {
            val c = hubs.map { h -> centroid(m.sim, h.members.copyOf(if (h.core > 0) h.core else h.members.size)) }
            val p = pca2(c)
            p.forEachIndexed { k, xy ->
                seeds[k * 2] = xy[0]
                seeds[k * 2 + 1] = xy[1]
            }
        } else if (mode == "places") {
            val geo = hubs.map { h -> meanGps(m.gps, h.members) }
            val known = geo.filterNotNull()
            val lat0 = known.sumOf { it[0] } / max(1, known.size)
            val lon0 = known.sumOf { it[1] } / max(1, known.size)
            geo.forEachIndexed { k, g ->
                if (g == null) {
                    golden(seeds, k, n)
                    return@forEachIndexed
                }
                val dx = (g[1] - lon0) * cos(lat0 * PI / 180)
                val dy = -(g[0] - lat0)
                val d = hypot(dx, dy)
                val s = if (d > 0) ln1p(d * 50) / d else 0.0
                seeds[k * 2] = dx * s
                seeds[k * 2 + 1] = dy * s
            }
        } else {
            for (k in 0 until n) golden(seeds, k, n)
        }
        var area = 0.0
        for (h in hubs) area += sq(h.r + GAP + LINK_GAP / 2)
        val target = sqrt(area) * 1.15
        var spread = 0.0
        for (k in 0 until n) spread = max(spread, hypot(seeds[k * 2], seeds[k * 2 + 1]))
        val sc = if (spread > 1e-9) target / spread else 1.0
        val x = DoubleArray(n)
        val y = DoubleArray(n)
        for (k in 0 until n) {
            x[k] = seeds[k * 2] * sc
            y[k] = seeds[k * 2 + 1] * sc
            seeds[k * 2] = x[k]
            seeds[k * 2 + 1] = y[k]
        }
        separateCoincident(x, y)
        val mass = DoubleArray(n) { hubs[it].r * hubs[it].r + 1 }
        val links = ArrayList<DoubleArray>()
        if (mode == "similarity" || mode == "people") {
            val of = HashMap<Int, Int>()
            hubs.forEachIndexed { k, h -> if (h.group >= 0) of[h.group] = k }
            for (e in m.hubEdges) {
                val a = of[e.a] ?: continue
                val b = of[e.b] ?: continue
                if (a != b) links.add(doubleArrayOf(a.toDouble(), b.toDouble(), max(0.1, min(1.0, e.w.toDouble()))))
            }
        }
        for (it in 0 until FORCE_ITER) {
            val alpha = 1 - it.toDouble() / FORCE_ITER
            for (l in links) {
                val a = l[0].toInt()
                val b = l[1].toInt()
                val w = l[2]
                val dx = x[b] - x[a]
                val dy = y[b] - y[a]
                val d = hypot(dx, dy).let { if (it == 0.0) 1e-6 else it }
                val rest = hubs[a].r + hubs[b].r + LINK_GAP + 0.25 * (hubs[a].r + hubs[b].r)
                val f = ((d - rest) / d) * 0.08 * w * alpha
                val ma = mass[b] / (mass[a] + mass[b])
                x[a] += dx * f * ma
                y[a] += dy * f * ma
                x[b] -= dx * f * (1 - ma)
                y[b] -= dy * f * (1 - ma)
            }
            for (k in 0 until n) {
                x[k] += (seeds[k * 2] - x[k]) * 0.03 * alpha - x[k] * 0.004 * alpha
                y[k] += (seeds[k * 2 + 1] - y[k]) * 0.03 * alpha - y[k] * 0.004 * alpha
            }
            collide(x, y, hubs, mass, 1.0, ROUND_MARGIN)
        }
        var pass = 0
        while (pass < 500 && collide(x, y, hubs, mass, 1.0, ROUND_MARGIN)) pass++
        hubs.forEachIndexed { k, h ->
            h.x = x[k].roundToInt().toDouble()
            h.y = y[k].roundToInt().toDouble()
        }
        for (p in 0 until 500) {
            for (k in 0 until n) {
                x[k] = hubs[k].x
                y[k] = hubs[k].y
            }
            if (!collide(x, y, hubs, mass, 1.0, ROUND_MARGIN)) break
            hubs.forEachIndexed { k, h ->
                h.x = x[k].roundToInt().toDouble()
                h.y = y[k].roundToInt().toDouble()
            }
        }
    }

    private fun collide(x: DoubleArray, y: DoubleArray, hubs: List<Hub>, mass: DoubleArray, strength: Double, extra: Double): Boolean {
        var any = false
        val n = hubs.size
        for (a in 0 until n) {
            for (b in a + 1 until n) {
                val minD = hubs[a].r + hubs[b].r + GAP + extra
                var dx = x[b] - x[a]
                var dy = y[b] - y[a]
                if (abs(dx) >= minD || abs(dy) >= minD) continue
                var d = hypot(dx, dy)
                if (d >= minD) continue
                any = true
                if (d < 1e-9) {
                    val t = (a + 1) * GOLDEN
                    dx = cos(t)
                    dy = sin(t)
                    d = 1.0
                }
                val push = ((minD - d) / d) * strength
                val ma = mass[b] / (mass[a] + mass[b])
                x[a] -= dx * push * ma
                y[a] -= dy * push * ma
                x[b] += dx * push * (1 - ma)
                y[b] += dy * push * (1 - ma)
            }
        }
        return any
    }

    private fun separateCoincident(x: DoubleArray, y: DoubleArray) {
        val seen = HashMap<String, Int>()
        for (k in x.indices) {
            val key = String.format(Locale.ROOT, "%.6f,%.6f", x[k], y[k])
            val c = seen[key] ?: 0
            if (c > 0) {
                val t = k * GOLDEN
                x[k] += cos(t) * 0.5 * c
                y[k] += sin(t) * 0.5 * c
            }
            seen[key] = c + 1
        }
    }

    /** Узлы-блоки рядами по порядку (время событий, решения), как текст. */
    private fun placeRows(mode: String, hubs: List<Hub>) {
        val order = hubs.indices.toMutableList()
        if (mode == "quality") {
            order.sortBy { DECISION_ORDER.indexOf(hubs[it].decision) }
        } else {
            order.sortWith(compareBy<Int>({ hubs[it].t0 }, { if (hubs[it].kind == "orphans") 1 else 0 }, { it }))
        }
        var area = 0.0
        var widest = 0.0
        for (h in hubs) {
            val w = if (h.shape == Shape.DISC) h.r * 2 else h.w
            val hh = if (h.shape == Shape.DISC) h.r * 2 else h.h
            area += (w + GAP * 2) * (hh + GAP * 2)
            widest = max(widest, w)
        }
        val rowW = max(widest, sqrt(area) * 1.6)
        var cx = 0.0
        var cy = 0.0
        var rowH = 0.0
        for (k in order) {
            val h = hubs[k]
            val w = if (h.shape == Shape.DISC) h.r * 2 else h.w
            val hh = if (h.shape == Shape.DISC) h.r * 2 else h.h
            if (cx > 0 && cx + w > rowW) {
                cx = 0.0
                cy += rowH + GAP * 2 + 1
                rowH = 0.0
            }
            h.x = cx + w / 2
            h.y = cy + hh / 2
            if (h.shape == Shape.BLOCK) {
                val oddW = (h.cols % 2) / 2.0
                val oddH = (h.rows % 2) / 2.0
                h.x = (h.x - oddW).roundToInt() + oddW
                h.y = (h.y - oddH).roundToInt() + oddH
            } else {
                h.x = h.x.roundToInt().toDouble()
                h.y = h.y.roundToInt().toDouble()
            }
            cx += w + GAP * 2
            rowH = max(rowH, hh)
        }
    }

    private fun boundsOf(pos: FloatArray, hubs: List<Hub>): Bounds {
        var x0 = Double.POSITIVE_INFINITY
        var y0 = Double.POSITIVE_INFINITY
        var x1 = Double.NEGATIVE_INFINITY
        var y1 = Double.NEGATIVE_INFINITY
        var k = 0
        while (k < pos.size) {
            val x = pos[k]
            if (!x.isNaN()) {
                val y = pos[k + 1]
                if (x < x0) x0 = x.toDouble()
                if (x > x1) x1 = x.toDouble()
                if (y < y0) y0 = y.toDouble()
                if (y > y1) y1 = y.toDouble()
            }
            k += 2
        }
        for (h in hubs) {
            // круг группы и её подпись — тоже в рамке: «Показать всё» не режет край кластера
            y0 = min(y0, h.labelY - 2)
            if (h.members.isEmpty()) continue
            x0 = min(x0, h.x - h.r)
            x1 = max(x1, h.x + h.r)
            y1 = max(y1, h.y + h.r)
        }
        if (!x0.isFinite()) return Bounds(-1.0, -1.0, 1.0, 1.0)
        return Bounds(x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5)
    }

    private fun centroid(sim: FloatArray, members: IntArray): DoubleArray {
        val c = DoubleArray(3)
        for (i in members) {
            c[0] += sim[i * 3]
            c[1] += sim[i * 3 + 1]
            c[2] += sim[i * 3 + 2]
        }
        val k = max(1, members.size)
        return DoubleArray(3) { c[it] / k }
    }

    private fun meanGps(gps: Array<DoubleArray?>, members: IntArray): DoubleArray? {
        var la = 0.0
        var lo = 0.0
        var k = 0
        for (i in members) {
            val g = gps[i] ?: continue
            la += g[0]
            lo += g[1]
            k++
        }
        return if (k > 0) doubleArrayOf(la / k, lo / k) else null
    }

    /** Две главные компоненты набора точек (степенной итерацией). */
    fun pca2(points: List<DoubleArray>): List<DoubleArray> {
        val n = points.size
        if (n < 3) return points.indices.map { k -> doubleArrayOf(cos(k * 2.4), sin(k * 2.4)) }
        val d = points[0].size
        val mean = DoubleArray(d)
        for (p in points) for (j in 0 until d) mean[j] += p[j] / n
        val x = points.map { p -> DoubleArray(d) { j -> p[j] - mean[j] } }
        val cov = Array(d) { DoubleArray(d) }
        for (r in x) for (a in 0 until d) for (b in 0 until d) cov[a][b] += r[a] * r[b]
        val comps = ArrayList<DoubleArray>()
        for (c in 0 until 2) {
            var v = DoubleArray(d) { j -> 1 / sqrt(d.toDouble()) + j * 1e-3 }
            for (it in 0 until 100) {
                var w = DoubleArray(d) { a -> cov[a].indices.sumOf { j -> cov[a][j] * v[j] } }
                for (u in comps) {
                    val dot = w.indices.sumOf { j -> w[j] * u[j] }
                    w = DoubleArray(d) { j -> w[j] - dot * u[j] }
                }
                val norm = sqrt(w.sumOf { it * it }).let { if (it == 0.0) 1.0 else it }
                v = DoubleArray(d) { j -> w[j] / norm }
            }
            comps.add(v)
        }
        return x.map { r -> DoubleArray(2) { c -> r.indices.sumOf { j -> r[j] * comps[c][j] } } }
    }

    private fun golden(seeds: DoubleArray, k: Int, n: Int) {
        val r = sqrt((k + 0.5) / max(1, n))
        val t = k * GOLDEN
        seeds[k * 2] = cos(t) * r
        seeds[k * 2 + 1] = sin(t) * r
    }

    /** Есть ли наложения кадров (для проверок). */
    fun overlaps(pos: FloatArray): Boolean {
        val seen = HashSet<Long>()
        var k = 0
        while (k < pos.size) {
            val x = pos[k]
            if (!x.isNaN()) {
                val key = (round(x * 2).toLong() shl 32) xor (round(pos[k + 1] * 2).toLong() and 0xffffffffL)
                if (!seen.add(key)) return true
            }
            k += 2
        }
        return false
    }

    // ---- порядок внутри группы (вид группы и башня) ----

    val ORDERS = linkedMapOf(
        "defects" to "брак сверху",
        "quality" to "по качеству",
        "similar" to "по сходству",
        "time" to "по времени",
        "blur" to "по резкости: мягкие сверху",
        "exposure" to "по экспозиции: крайние сверху",
    )
    private const val SECTION_GAP = 1.8

    class Sequence(val seq: IntArray, val sections: List<Section>)

    /** Последовательность кадров группы и её разделы (перенос `focusSequence`). */
    fun focusSequence(m: AtlasModel, members: IntArray, order: String, zoneOffsetSeconds: Int = 0): Sequence {
        fun score(i: Int) = if (m.score[i].isNaN()) Double.NEGATIVE_INFINITY else m.score[i]
        fun time(i: Int) = if (m.t[i].isNaN()) Double.POSITIVE_INFINITY else m.t[i]
        fun dec(i: Int) = m.decisionName(i)
        val byScore = compareBy<Int>({ -score(it) }, { time(it) }, { it })
        val sections = ArrayList<Section>()
        val seq = ArrayList<Int>()
        fun section(title: String, list: List<Int>) {
            if (list.isEmpty()) return
            sections.add(Section(title, seq.size, seq.size + list.size))
            seq.addAll(list)
        }
        val all = members.toList()
        when {
            order == "defects" || order == "quality" -> {
                fun of(d: String) = all.filter { dec(it) == d }
                if (order == "defects") {
                    section("Брак", of("reject").sortedWith(compareBy({ score(it) }, { it })))
                    section("Проверить", of("review").sortedWith(byScore))
                    section("Дубликаты", of("duplicate").sortedWith(byScore))
                    section("Остальные — по качеству", all.filter { dec(it) == "best" || dec(it) == "keep" }.sortedWith(byScore))
                } else {
                    for ((d, title) in listOf("best" to "Лучшие", "keep" to "Оставить", "review" to "Проверить", "duplicate" to "Дубликаты", "reject" to "Брак")) {
                        section(title, of(d).sortedWith(byScore))
                    }
                }
                section("Без решения", all.filter { dec(it) !in setOf("reject", "review", "duplicate", "best", "keep") }.sortedWith(byScore))
            }
            order == "similar" && m.sim != null -> {
                val chain = similarityChain(m.sim, members, ::score)
                val steps = DoubleArray(max(0, chain.size - 1)) { k -> dist3(m.sim, chain[k], chain[k + 1]) }
                val typical = median(steps).let { if (it == 0.0) 1.0 else it }
                var start = 0
                var part = 1
                for (k in 1..chain.size) {
                    val jump = k < chain.size && steps[k - 1] > typical * 3 && k - start >= 4
                    if (k == chain.size || jump) {
                        section("Похожие · ${part++}", chain.slice(start until k))
                        start = k
                    }
                }
            }
            order == "time" -> {
                val sorted = all.sortedWith(compareBy({ time(it) }, { it }))
                val known = sorted.filter { !m.t[it].isNaN() }
                fun dayKey(i: Int): Long = floor((m.t[i] + zoneOffsetSeconds) / 86400).toLong()
                val oneDay = known.isNotEmpty() && dayKey(known.first()) == dayKey(known.last())
                fun keyOf(i: Int): Long = if (oneDay) floor((m.t[i] + zoneOffsetSeconds) / 3600).toLong() else dayKey(i)
                fun title(i: Int): String {
                    val local = Instant.ofEpochSecond(m.t[i].toLong()).atOffset(ZoneOffset.ofTotalSeconds(zoneOffsetSeconds))
                    val pattern = if (oneDay) "d MMMM, HH:mm" else "d MMMM yyyy"
                    return local.format(DateTimeFormatter.ofPattern(pattern, Locale.forLanguageTag("ru")))
                }
                var start = 0
                for (k in 1..known.size) {
                    if (k == known.size || keyOf(known[k]) != keyOf(known[start])) {
                        section(title(known[start]), known.slice(start until k))
                        start = k
                    }
                }
                section("Без времени", sorted.filter { m.t[it].isNaN() })
            }
            order == "blur" -> {
                fun blur(i: Int) = if (m.blur[i].isNaN()) Double.NEGATIVE_INFINITY else m.blur[i]
                section("Мягкие сверху", all.filter { !m.blur[it].isNaN() }.sortedWith(compareBy({ -blur(it) }, { it })))
                section("Без оценки резкости", all.filter { m.blur[it].isNaN() }.sortedWith(byScore))
            }
            order == "exposure" -> {
                fun off(i: Int) = if (m.exposure[i].isNaN()) -1.0 else abs(m.exposure[i] - 0.5)
                section("Крайние сверху", all.filter { !m.exposure[it].isNaN() }.sortedWith(compareBy({ -off(it) }, { it })))
                section("Без оценки экспозиции", all.filter { m.exposure[it].isNaN() }.sortedWith(byScore))
            }
            else -> section("По качеству", all.sortedWith(byScore))
        }
        return Sequence(seq.toIntArray(), sections)
    }

    /** Цепочка ближайших по смыслу от лучшего кадра (жадно; группы телефона невелики — перебор). */
    fun similarityChain(sim: FloatArray, members: IntArray, score: (Int) -> Double): List<Int> {
        val n = members.size
        if (n < 3) return members.toList()
        var start = 0
        for (k in 1 until n) if (score(members[k]) > score(members[start]) || (score(members[k]) == score(members[start]) && members[k] < members[start])) start = k
        val left = members.toMutableList()
        val out = ArrayList<Int>(n)
        var cur = left.removeAt(start)
        out.add(cur)
        while (left.isNotEmpty()) {
            var bi = 0
            var bd = Double.POSITIVE_INFINITY
            for ((j, i) in left.withIndex()) {
                val d = dist3(sim, cur, i)
                if (d < bd || (d == bd && i < left[bi])) {
                    bd = d
                    bi = j
                }
            }
            cur = left.removeAt(bi)
            out.add(cur)
        }
        return out
    }

    private fun dist3(sim: FloatArray, a: Int, b: Int): Double {
        val dx = (sim[a * 3] - sim[b * 3]).toDouble()
        val dy = (sim[a * 3 + 1] - sim[b * 3 + 1]).toDouble()
        val dz = (sim[a * 3 + 2] - sim[b * 3 + 2]).toDouble()
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    private fun median(values: DoubleArray): Double {
        if (values.isEmpty()) return 0.0
        val s = values.sorted()
        return s[s.size / 2]
    }

    /** Вид группы: кадры блоками-разделами сверху вниз, ширина — под пропорции экрана. */
    fun focusLayout(m: AtlasModel, members: IntArray, order: String, aspect: Double = 1.6, zoneOffsetSeconds: Int = 0): Result {
        val pos = FloatArray(m.n * 2) { Float.NaN }
        val hubOf = IntArray(m.n) { -1 }
        val soft = BooleanArray(m.n)
        val s = focusSequence(m, members, order, zoneOffsetSeconds)
        val seq = s.seq
        val cols = max(4, min(max(seq.size, 1), (sqrt(seq.size * max(0.5, aspect) * 0.85)).roundToInt()))
        val hubs = ArrayList<Hub>()
        var y = 0.0
        s.sections.forEachIndexed { k, sec ->
            val list = seq.copyOfRange(sec.start, sec.end)
            val rows = ceil(list.size.toDouble() / cols).toInt()
            val w = min(cols, list.size)
            list.forEachIndexed { j, i ->
                pos[i * 2] = ((j % cols) + 0.5).toFloat()
                pos[i * 2 + 1] = (y + (j / cols) + 0.5).toFloat()
                hubOf[i] = k
            }
            val hub = Hub("section:$order:$k", sec.title, "section", -1)
            hub.members = list
            hub.core = list.size
            hub.shape = Shape.BLOCK
            hub.cols = cols
            hub.rows = rows
            hub.w = w.toDouble()
            hub.h = rows.toDouble()
            hub.x = w / 2.0
            hub.y = y + rows / 2.0
            hub.r = hypot(w.toDouble(), rows.toDouble()) / 2
            hub.labelX = 0.0
            hub.labelY = y - 0.45
            hub.t0 = 0.0
            hubs.add(hub)
            y += rows + SECTION_GAP
        }
        return Result("focus", hubs, pos, hubOf, soft, emptyList(), boundsOf(pos, hubs), s.sections, seq)
    }
}
