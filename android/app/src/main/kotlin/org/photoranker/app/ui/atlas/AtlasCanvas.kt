package org.photoranker.app.ui.atlas

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.VectorConverter
import androidx.compose.animation.core.exponentialDecay
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.photoranker.app.ui.theme.DecisionColors
import org.photoranker.core.atlas.AtlasModel
import org.photoranker.core.atlas.GraphLayout
import org.photoranker.core.atlas.place
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Камера карты: сколько пикселей в клетке (`scale`) и какая точка мира в центре экрана.
 * Анимации (перелёт, инерция) — Animatable; жесты пишут прямо.
 */
@Stable
class MapCamera {
    var scale by mutableFloatStateOf(24f)
    var cx by mutableFloatStateOf(0f)
    var cy by mutableFloatStateOf(0f)
    var viewW = 1f
    var viewH = 1f

    /** Жест идёт — превью не грузятся, только клетки страниц. */
    var moving by mutableStateOf(false)

    fun toScreenX(wx: Float) = (wx - cx) * scale + viewW / 2
    fun toScreenY(wy: Float) = (wy - cy) * scale + viewH / 2
    fun toWorldX(sx: Float) = (sx - viewW / 2) / scale + cx
    fun toWorldY(sy: Float) = (sy - viewH / 2) / scale + cy

    /** Масштаб к точке экрана: точка под пальцем остаётся под ним. */
    fun zoomAt(factor: Float, at: Offset, minScale: Float, maxScale: Float) {
        val s = (scale * factor).coerceIn(minScale, maxScale)
        val k = s / scale
        if (k == 1f) return
        val wx = toWorldX(at.x)
        val wy = toWorldY(at.y)
        scale = s
        cx = wx - (at.x - viewW / 2) / s
        cy = wy - (at.y - viewH / 2) / s
    }

    fun fit(bounds: GraphLayout.Bounds, padPx: Float = 48f) {
        val w = max(1.0, bounds.width).toFloat()
        val h = max(1.0, bounds.height).toFloat()
        // подписи групп шире своих кругов и рисуются в пикселях экрана — по бокам место под них
        val padX = max(padPx, viewW * 0.12f)
        scale = min((viewW - padX * 2) / w, (viewH - padPx * 2) / h).coerceIn(0.4f, 160f)
        cx = ((bounds.x0 + bounds.x1) / 2).toFloat()
        cy = ((bounds.y0 + bounds.y1) / 2).toFloat()
    }
}

private class Label(val text: String, val layout: TextLayoutResult, val sizeKey: Int)

/**
 * Холст графа (ATLAS.md, раздел 5): клетка меньше 6 px — точка цвета решения, дальше —
 * миниатюра страницы, крупнее 72 px — превью своего размера; видно только то, что на экране.
 * Жесты: перетаскивание — сдвиг (с инерцией), щипок — масштаб к пальцам, касание — выбор
 * кадра или узла, двойное по подписи узла — вход в группу.
 */
@Composable
fun AtlasCanvas(
    vm: AtlasViewModel,
    model: AtlasModel,
    layout: GraphLayout.Result,
    camera: MapCamera,
    colors: DecisionColors,
    selected: Int,
    onTapFrame: (Int) -> Unit,
    onTapHub: (Int) -> Unit,
    onEnterHub: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val pagesVersion by vm.pages.version.collectAsStateWithLifecycleLite()
    val previewsVersion by vm.previews.version.collectAsStateWithLifecycleLite()
    val textMeasurer = rememberTextMeasurer()
    val scope = rememberCoroutineScope()
    var settleJob by remember { mutableStateOf<Job?>(null) }
    var tick by remember { mutableIntStateOf(0) }
    val labelCache = remember(layout) { HashMap<Int, Label>() }
    val pointBuffers = remember { Array(6) { FloatArray(0) } }
    val pointCounts = remember { IntArray(6) }
    val paints = remember(colors) {
        Array(6) { k ->
            android.graphics.Paint().apply {
                color = decisionColor(colors, model.decisionNames.getOrNull(k) ?: "").toArgb()
                strokeWidth = 3f
                isAntiAlias = false
                strokeCap = android.graphics.Paint.Cap.ROUND
            }
        }
    }
    val fling = remember { Animatable(Offset.Zero, Offset.VectorConverter) }

    LaunchedEffect(layout) {
        // новая раскладка — показать целиком
        if (camera.viewW > 1f) camera.fit(layout.bounds)
    }

    /** Жест кончился: через 220 мс покоя — превью крупных клеток и полные страницы. */
    fun settle() {
        settleJob?.cancel()
        settleJob = scope.launch {
            delay(220)
            camera.moving = false
            tick++
        }
    }

    Canvas(
        modifier
            .fillMaxSize()
            .pointerInput(layout) {
                detectTapGestures(
                    onTap = { at -> hit(layout, model, camera, labelCache, at)?.let { (kind, i) -> if (kind == 0) onTapFrame(i) else onTapHub(i) } },
                    onDoubleTap = { at ->
                        val h = hit(layout, model, camera, labelCache, at)
                        if (h != null && h.first == 1) onEnterHub(h.second)
                        else camera.zoomAt(2f, at, 0.4f, 320f)
                        settle()
                    },
                )
            }
            .pointerInput(layout) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    scope.launch { fling.stop() }
                    val tracker = VelocityTracker()
                    tracker.addPosition(down.uptimeMillis, down.position)
                    var moved = false
                    do {
                        val event = awaitPointerEvent()
                        val zoom = event.calculateZoom()
                        val pan = event.calculatePan()
                        if (zoom != 1f) camera.zoomAt(zoom, event.calculateCentroid(), 0.4f, 320f)
                        if (pan != Offset.Zero) {
                            camera.cx -= pan.x / camera.scale
                            camera.cy -= pan.y / camera.scale
                        }
                        if (abs(pan.x) + abs(pan.y) > 0.5f || zoom != 1f) {
                            moved = true
                            camera.moving = true
                            event.changes.forEach { if (it.position != it.previousPosition) it.consume() }
                        }
                        event.changes.firstOrNull()?.let { tracker.addPosition(it.uptimeMillis, it.position) }
                    } while (event.changes.any { it.pressed })
                    if (moved) {
                        val v = tracker.calculateVelocity()
                        scope.launch {
                            fling.snapTo(Offset.Zero)
                            var last = Offset.Zero
                            fling.animateDecay(Offset(v.x, v.y), exponentialDecay(frictionMultiplier = 2.2f)) {
                                val d = value - last
                                last = value
                                camera.cx -= d.x / camera.scale
                                camera.cy -= d.y / camera.scale
                            }
                            settle()
                        }
                    } else {
                        settle()
                    }
                }
            },
    ) {
        camera.viewW = size.width
        camera.viewH = size.height
        @Suppress("UNUSED_EXPRESSION") pagesVersion
        @Suppress("UNUSED_EXPRESSION") previewsVersion
        @Suppress("UNUSED_EXPRESSION") tick
        drawGraph(vm, model, layout, camera, colors, selected, textMeasurer, labelCache, pointBuffers, pointCounts, paints, scope)
    }
}

/** 0 — кадр, 1 — узел (по подписи или по пустому месту диска). */
private fun hit(layout: GraphLayout.Result, model: AtlasModel, camera: MapCamera, labels: Map<Int, Label>, at: Offset): Pair<Int, Int>? {
    val wx = camera.toWorldX(at.x)
    val wy = camera.toWorldY(at.y)
    // подписи
    for ((k, h) in layout.hubs.withIndex()) {
        val l = labels[k] ?: continue
        val lx = camera.toScreenX(h.labelX.toFloat())
        val ly = camera.toScreenY(h.labelY.toFloat())
        val w = l.layout.size.width
        val hh = l.layout.size.height
        if (at.x >= lx - w / 2 - 8 && at.x <= lx + w / 2 + 8 && at.y >= ly - hh - 4 && at.y <= ly + 6) return 1 to k
    }
    // кадр под пальцем: клетка ≥ 0.5 от центра; при мелких клетках — ближайший в радиусе 14 px
    val reach = max(0.5f, 14f / camera.scale)
    var best = -1
    var bd = Float.MAX_VALUE
    val pos = layout.pos
    for (i in 0 until model.n) {
        val x = pos[i * 2]
        if (x.isNaN()) continue
        val dx = abs(x - wx)
        val dy = abs(pos[i * 2 + 1] - wy)
        if (dx > reach || dy > reach) continue
        val d = dx * dx + dy * dy
        if (d < bd) {
            bd = d
            best = i
        }
    }
    if (best >= 0) return 0 to best
    for ((k, h) in layout.hubs.withIndex()) {
        val d = Math.hypot(wx - h.x, wy - h.y)
        if (d <= h.r) return 1 to k
    }
    return null
}

private fun decisionColor(c: DecisionColors, name: String): Color = when (name) {
    "best" -> c.best
    "keep" -> c.keep
    "review" -> c.review
    "reject" -> c.reject
    "duplicate" -> c.faint
    else -> c.muted
}

private fun DrawScope.drawGraph(
    vm: AtlasViewModel,
    model: AtlasModel,
    layout: GraphLayout.Result,
    camera: MapCamera,
    colors: DecisionColors,
    selected: Int,
    measurer: TextMeasurer,
    labels: HashMap<Int, Label>,
    pointBuffers: Array<FloatArray>,
    pointCounts: IntArray,
    paints: Array<android.graphics.Paint>,
    scope: kotlinx.coroutines.CoroutineScope,
) {
    val s = camera.scale
    val w = size.width
    val h = size.height
    val x0 = camera.toWorldX(-s)
    val y0 = camera.toWorldY(-s)
    val x1 = camera.toWorldX(w + s)
    val y1 = camera.toWorldY(h + s)
    val pos = layout.pos
    val texture = vm.pages.texture

    // --- узлы: кольца и ядро ---
    val ring = colors.hairline.copy(alpha = 0.35f)
    for (hub in layout.hubs) {
        if (hub.shape != GraphLayout.Shape.DISC) continue
        val sx = camera.toScreenX(hub.x.toFloat())
        val sy = camera.toScreenY(hub.y.toFloat())
        val r = (hub.r.toFloat() + 0.6f) * s
        if (sx + r < 0 || sx - r > w || sy + r < 0 || sy - r > h) continue
        drawCircle(ring, r, Offset(sx, sy), style = Stroke(1.5f))
        if (hub.coreR < hub.r) drawCircle(ring, (hub.coreR.toFloat() + 0.6f) * s, Offset(sx, sy), style = Stroke(1f))
    }
    // --- связи узлов ---
    for (e in layout.edges) {
        val a = layout.hubs[e.a]
        val b = layout.hubs[e.b]
        drawLine(colors.muted.copy(alpha = 0.12f + 0.25f * e.w), Offset(camera.toScreenX(a.x.toFloat()), camera.toScreenY(a.y.toFloat())), Offset(camera.toScreenX(b.x.toFloat()), camera.toScreenY(b.y.toFloat())), strokeWidth = 2.2f)
    }

    // --- кадры ---
    val pointMode = s < 6f
    val wantFull = HashSet<Int>()
    val wantPreview = ArrayList<Pair<String, Int>>()
    if (pointMode) {
        for (k in pointCounts.indices) pointCounts[k] = 0
        for (i in 0 until model.n) {
            val x = pos[i * 2]
            if (x.isNaN() || x < x0 || x > x1) continue
            val y = pos[i * 2 + 1]
            if (y < y0 || y > y1) continue
            val d = model.decision[i].coerceIn(0, 5)
            var buf = pointBuffers[d]
            val n = pointCounts[d]
            if (n * 2 + 2 > buf.size) {
                buf = buf.copyOf(max(64, buf.size * 2))
                pointBuffers[d] = buf
            }
            buf[n * 2] = camera.toScreenX(x)
            buf[n * 2 + 1] = camera.toScreenY(y)
            pointCounts[d] = n + 1
        }
        drawIntoCanvas { c ->
            for (d in pointCounts.indices) {
                val n = pointCounts[d]
                if (n == 0) continue
                val p = paints[d]
                p.strokeWidth = max(1.5f, s * 0.85f)
                c.nativeCanvas.drawPoints(pointBuffers[d], 0, n * 2, p)
            }
        }
    } else {
        val inset = max(0.5f, s * 0.04f)
        val cellOnScreen = s
        val border = s >= 14f
        for (i in 0 until model.n) {
            val x = pos[i * 2]
            if (x.isNaN() || x < x0 || x > x1) continue
            val y = pos[i * 2 + 1]
            if (y < y0 || y > y1) continue
            val sx = camera.toScreenX(x)
            val sy = camera.toScreenY(y)
            val fw = model.w[i]
            val fh = model.h[i]
            val aspect = if (fw > 0 && fh > 0) fw.toFloat() / fh else 1f
            val cw = if (aspect >= 1f) s - inset * 2 else (s - inset * 2) * aspect
            val ch = if (aspect >= 1f) (s - inset * 2) / aspect else s - inset * 2
            val left = sx - cw / 2
            val top = sy - ch / 2
            var drawn = false
            if (s >= 72f) {
                val size = if (s >= 200f) 640 else 256
                val entry = vm.previews.get(model.ids[i], size) ?: vm.previews.any(model.ids[i])
                if (entry != null) {
                    drawImage(entry.image, IntOffset.Zero, IntSize(entry.width, entry.height), IntOffset(left.roundToInt(), top.roundToInt()), IntSize(max(1, cw.roundToInt()), max(1, ch.roundToInt())), filterQuality = FilterQuality.Medium)
                    drawn = true
                } else if (!camera.moving) {
                    wantPreview.add(model.ids[i] to size)
                }
            }
            if (!drawn) {
                val cell = texture.place(model.cell[i])
                val page = cell?.let { vm.pages.best(it.page, cellOnScreen) }
                if (cell != null && page != null) {
                    if (cellOnScreen > texture.small * 1.2f) wantFull.add(cell.page)
                    val cp = page.cellPx
                    val srcW = max(1, (cp * (if (aspect >= 1f) 1f else aspect)).roundToInt())
                    val srcH = max(1, (cp * (if (aspect >= 1f) 1f / aspect else 1f)).roundToInt())
                    drawImage(
                        page.image,
                        IntOffset(cell.col * cp, cell.row * cp),
                        IntSize(srcW, srcH),
                        IntOffset(left.roundToInt(), top.roundToInt()),
                        IntSize(max(1, cw.roundToInt()), max(1, ch.roundToInt())),
                        filterQuality = if (s > cp * 1.5f) FilterQuality.Medium else FilterQuality.Low,
                    )
                } else {
                    if (cell != null) wantFull.add(cell.page)
                    drawRect(decisionColor(colors, model.decisionName(i)).copy(alpha = 0.25f), Offset(left, top), Size(cw, ch))
                }
            }
            if (border) {
                drawRect(decisionColor(colors, model.decisionName(i)), Offset(left, top), Size(cw, ch), style = Stroke(if (i == selected) 4f else 1.2f))
            }
            if (i == selected) drawRect(Color.White, Offset(left - 2, top - 2), Size(cw + 4, ch + 4), style = Stroke(2f))
        }
    }
    if (selected >= 0 && pointMode) {
        val x = pos[selected * 2]
        if (!x.isNaN()) drawCircle(Color.White, max(5f, s), Offset(camera.toScreenX(x), camera.toScreenY(pos[selected * 2 + 1])), style = Stroke(2f))
    }

    // --- подписи узлов: над верхним рядом, крупнее у крупных ---
    val sizeKey = when {
        s < 2f -> 0
        s < 6f -> 1
        s < 20f -> 2
        else -> 3
    }
    for ((k, hub) in layout.hubs.withIndex()) {
        val diameterPx = hub.r.toFloat() * 2 * s
        if (diameterPx < 26f && layout.mode != "focus") continue
        val lx = camera.toScreenX(hub.labelX.toFloat())
        val ly = camera.toScreenY(hub.labelY.toFloat())
        if (lx < -300 || lx > w + 300 || ly < -40 || ly > h + 40) continue
        val text = if (hub.members.size > 1) "${hub.name} · ${hub.members.size}" else hub.name
        val fontSp = when (sizeKey) {
            0 -> 10f
            1 -> 12f
            2 -> 13f
            else -> 14f
        }
        var label = labels[k]
        if (label == null || label.sizeKey != sizeKey || label.text != text) {
            label = Label(text, measurer.measure(text, TextStyle(fontSize = fontSp.sp, fontWeight = FontWeight.Medium, color = colors.muted)), sizeKey)
            labels[k] = label
        }
        val tw = label.layout.size.width
        val th = label.layout.size.height
        val left = if (layout.mode == "focus") lx else lx - tw / 2
        drawRect(Color.Black.copy(alpha = 0.45f), Offset(left - 6, ly - th - 2), Size(tw + 12f, th + 4f))
        drawText(label.layout, topLeft = Offset(left, ly - th))
    }

    // --- что подгрузить, когда стоим ---
    if (!camera.moving) {
        val snap = model.snapshot
        if (wantFull.isNotEmpty() || snap.pages.any { vm.pages.smallPage(it.page) == null }) {
            scope.launch { vm.pages.ensure(snap.pages, wantFull) }
        }
        if (wantPreview.isNotEmpty()) {
            // ближние к середине экрана первыми, не больше 24 за раз
            for ((id, size) in wantPreview.take(24)) scope.launch { vm.previews.load(id, size) }
        }
    }
}
