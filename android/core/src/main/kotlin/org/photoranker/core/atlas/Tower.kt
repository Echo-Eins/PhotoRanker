package org.photoranker.core.atlas

import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Башня группы (docs/ATLAS.md, 5.4; перенос `towerLayout` и `towerAt`): кадры по спирали на
 * стене цилиндра в порядке вида группы; раздел начинается с нового витка под кольцом с
 * подписью. Проекция — камера снаружи на дробном месте `s` между соседними кадрами.
 */
object Tower {
    const val PITCH = 1.14 // шаг по витку: карточка (1) и зазор
    const val RISE = 1.24 // подъём витка: карточка и зазор
    const val GAP = 1.0 // над разделом: кольцо и подпись

    data class Section(val title: String, val start: Int, val end: Int, val y: Double, val theta: Double) {
        val size: Int get() = end - start
    }

    class Layout(
        /** кадров на виток */
        val perTurn: Int,
        val radius: Double,
        /** угол каждого кадра (непрерывный, растёт по порядку) */
        val theta: FloatArray,
        /** высота каждого кадра (вниз от 0) */
        val y: FloatArray,
        val sections: List<Section>,
        val height: Double,
    ) {
        val count: Int get() = theta.size
    }

    fun layout(count: Int, sections: List<GraphLayout.Section>): Layout {
        val p = when {
            count <= 8 -> max(count, 4)
            count <= 60 -> 12
            count <= 400 -> 18
            else -> 24
        }
        val r = (p * PITCH) / (2 * PI)
        val theta = FloatArray(count)
        val y = FloatArray(count)
        val out = ArrayList<Section>()
        var v = 0
        var gaps = 0
        val parts = if (sections.isEmpty()) listOf(GraphLayout.Section("", 0, count)) else sections
        parts.forEachIndexed { s, sec ->
            if (s > 0) {
                v = ceil(v.toDouble() / p).toInt() * p
                gaps++
            }
            val top = -(v.toDouble() / p) * RISE - gaps * GAP
            out.add(Section(sec.title, sec.start, sec.end, top + 0.5 + GAP * 0.5, 2 * PI * v / p))
            for (k in sec.start until sec.end) {
                theta[k] = (2 * PI * v / p).toFloat()
                y[k] = (-(v.toDouble() / p) * RISE - gaps * GAP).toFloat()
                v++
            }
        }
        val height = if (count > 0) -y[count - 1] + 1.0 else 1.0
        return Layout(p, r, theta, y, out, height)
    }

    /** Угол и высота взгляда для дробного места s (0…count−1) — между соседними кадрами. */
    fun at(t: Layout, s: Double): DoubleArray {
        val n = t.count
        if (n == 0) return doubleArrayOf(0.0, 0.0)
        val c = max(0.0, min((n - 1).toDouble(), s))
        val k = min(n - 2, floor(c).toInt())
        if (k < 0) return doubleArrayOf(t.theta[0].toDouble(), t.y[0].toDouble())
        val f = c - k
        return doubleArrayOf(
            t.theta[k] + (t.theta[k + 1] - t.theta[k]) * f,
            t.y[k] + (t.y[k + 1] - t.y[k]) * f,
        )
    }

    /** Карточка на экране: центр, размеры, глубина (больше — дальше) и обращённость к камере. */
    class Card {
        var index = 0
        var sx = 0f
        var sy = 0f
        var w = 0f
        var h = 0f
        var depth = 0f
        var facing = 0f
    }

    /**
     * Проекция всех кадров для места `s`, расстояния камеры от стены `dist` (единицы
     * карточки) и фокусного расстояния `focal` (пиксели). Пропорции карточки — `aspect(k)`:
     * ширина к высоте, вписана в единичную клетку. Результат — в `out`, отсортирован по
     * глубине от дальних к ближним; карточки целиком вне экрана пропущены.
     */
    fun project(
        t: Layout,
        s: Double,
        dist: Double,
        focal: Double,
        viewW: Float,
        viewH: Float,
        aspect: (Int) -> Float,
        out: MutableList<Card>,
        pool: MutableList<Card>,
    ) {
        out.clear()
        val view = at(t, s)
        val thetaV = view[0]
        val yV = view[1]
        val d = t.radius + dist
        val cx = viewW / 2
        val cy = viewH / 2
        for (k in 0 until t.count) {
            var rel = (t.theta[k] - thetaV) % (2 * PI)
            if (rel > PI) rel -= 2 * PI
            if (rel < -PI) rel += 2 * PI
            val x = t.radius * sin(rel)
            val facing = cos(rel)
            val dz = d - t.radius * facing
            if (dz <= 0.05) continue
            val scale = focal / dz
            val a = aspect(k).coerceIn(0.2f, 5f)
            val cw = if (a >= 1f) 1f else a
            val ch = if (a >= 1f) 1f / a else 1f
            // обращённость: сбоку карточка узкая, с тыла — видна насквозь, но тёмная (рисует экран)
            val w = (scale * cw * max(0.12, kotlin.math.abs(facing))).toFloat()
            val h = (scale * ch).toFloat()
            val sx = (cx + scale * x).toFloat()
            val sy = (cy - scale * (t.y[k] - yV)).toFloat()
            if (sx + w / 2 < 0 || sx - w / 2 > viewW || sy + h / 2 < 0 || sy - h / 2 > viewH) continue
            val card = if (pool.isNotEmpty()) pool.removeAt(pool.size - 1) else Card()
            card.index = k
            card.sx = sx
            card.sy = sy
            card.w = w
            card.h = h
            card.depth = dz.toFloat()
            card.facing = facing.toFloat()
            out.add(card)
        }
        out.sortByDescending { it.depth }
    }

    /** Точка кольца раздела на экране: угол `phi` по окружности на высоте `y`. */
    fun ringPoint(t: Layout, s: Double, dist: Double, focal: Double, viewW: Float, viewH: Float, y: Double, phi: Double): FloatArray? {
        val view = at(t, s)
        val rel = phi - view[0]
        val d = t.radius + dist
        val facing = cos(rel)
        val dz = d - t.radius * facing
        if (dz <= 0.05) return null
        val scale = focal / dz
        return floatArrayOf(
            (viewW / 2 + scale * t.radius * sin(rel)).toFloat(),
            (viewH / 2 - scale * (y - view[1])).toFloat(),
            facing.toFloat(),
        )
    }

    /** Ближайший к взгляду кадр (целое место). */
    fun nearest(t: Layout, s: Double): Int = if (t.count == 0) -1 else s.coerceIn(0.0, (t.count - 1).toDouble()).let { kotlin.math.round(it).toInt() }

    /** Раздел, в котором место s. */
    fun sectionAt(t: Layout, s: Double): Int {
        val k = nearest(t, s)
        return t.sections.indexOfFirst { k >= it.start && k < it.end }
    }
}
