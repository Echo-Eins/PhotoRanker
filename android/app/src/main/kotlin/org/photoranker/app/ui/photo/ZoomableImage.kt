package org.photoranker.app.ui.photo

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.PointerInputChange
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import coil3.ImageLoader
import coil3.compose.AsyncImage

/** Область находки в пикселях канонического кадра и её цвет. */
data class Region(val box: List<Int>, val color: Color, val label: String)

/**
 * Масштаб и сдвиг снимка; общий для двух снимков при сравнении (один щипок двигает оба).
 * Сдвиг — в пикселях экрана относительно центра; ограничивается размером вписанного снимка.
 */
@Stable
class ZoomState {
    var scale by mutableFloatStateOf(1f)
    var offset by mutableStateOf(Offset.Zero)

    /** размер вписанного снимка в пикселях (при масштабе 1) — для границ сдвига */
    var fitted: Size = Size.Zero

    /** размер окна показа */
    var box: Size = Size.Zero

    val zoomed: Boolean get() = scale > 1.01f

    fun reset() {
        scale = 1f
        offset = Offset.Zero
    }

    fun clamp(o: Offset, s: Float): Offset {
        val maxX = ((fitted.width * s - box.width) / 2).coerceAtLeast(0f)
        val maxY = ((fitted.height * s - box.height) / 2).coerceAtLeast(0f)
        return Offset(o.x.coerceIn(-maxX, maxX), o.y.coerceIn(-maxY, maxY))
    }

    fun set(scale: Float, offset: Offset) {
        val s = scale.coerceIn(1f, MAX)
        this.scale = s
        this.offset = if (s <= 1.01f) Offset.Zero else clamp(offset, s)
    }

    /** К точке экрана `at`: масштаб `target`, точка под пальцем остаётся на месте. */
    fun zoomTo(target: Float, at: Offset) {
        val center = Offset(box.width / 2, box.height / 2)
        val s = target.coerceIn(1f, MAX)
        val k = s / scale
        set(s, (offset - (at - center)) * k + (at - center))
    }

    companion object {
        const val MAX = 8f
    }
}

@Composable
fun rememberZoomState(): ZoomState = remember { ZoomState() }

/**
 * Снимок с масштабом (щипок, двойное касание) и областями находок поверх. Пока масштаб 1,
 * жесты не перехватываются — листание кадров остаётся за пейджером.
 */
@Composable
fun ZoomableImage(
    model: Any,
    imageLoader: ImageLoader,
    imageWidth: Int,
    imageHeight: Int,
    regions: List<Region>,
    showRegions: Boolean,
    onZoomed: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
    state: ZoomState = rememberZoomState(),
    onTap: (() -> Unit)? = null,
) {
    LaunchedEffect(state.scale) { onZoomed(state.zoomed) }
    LaunchedEffect(model) { state.reset() }
    BoxWithConstraints(modifier.fillMaxSize()) {
        val density = LocalDensity.current
        val box = with(density) { Size(maxWidth.toPx(), maxHeight.toPx()) }
        val fitted = remember(box, imageWidth, imageHeight) { fitRect(box, imageWidth, imageHeight) }
        state.box = box
        state.fitted = fitted.size

        Box(
            Modifier
                .fillMaxSize()
                .pointerInput(state) {
                    detectTapGestures(
                        onTap = { onTap?.invoke() },
                        onDoubleTap = { tap -> if (state.zoomed) state.reset() else state.zoomTo(2.5f, tap) },
                    )
                }
                .pointerInput(state) {
                    awaitEachGesture {
                        awaitFirstDown(requireUnconsumed = false)
                        do {
                            val event = awaitPointerEvent()
                            val zoom = event.calculateZoom()
                            val pan = event.calculatePan()
                            val multi = event.changes.size > 1
                            if (multi || state.zoomed) {
                                state.set(state.scale * zoom, state.offset + pan)
                                event.changes.forEach { if (it.positionChanged()) it.consume() }
                            }
                        } while (event.changes.any { it.pressed })
                    }
                },
        ) {
            Box(
                Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        scaleX = state.scale
                        scaleY = state.scale
                        translationX = state.offset.x
                        translationY = state.offset.y
                    },
            ) {
                AsyncImage(model = model, imageLoader = imageLoader, contentDescription = null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                if (showRegions && regions.isNotEmpty() && imageWidth > 0 && imageHeight > 0) {
                    val stroke = with(density) { 2.dp.toPx() }
                    val scale = state.scale
                    Canvas(Modifier.fillMaxSize()) {
                        val sx = fitted.width / imageWidth
                        val sy = fitted.height / imageHeight
                        for (r in regions) {
                            if (r.box.size < 4) continue
                            val left = fitted.left + r.box[0] * sx
                            val top = fitted.top + r.box[1] * sy
                            val w = (r.box[2] - r.box[0]) * sx
                            val h = (r.box[3] - r.box[1]) * sy
                            drawRect(r.color, Offset(left, top), Size(w, h), style = Stroke(width = stroke / scale))
                            drawRect(r.color.copy(alpha = 0.12f), Offset(left, top), Size(w, h))
                        }
                    }
                }
            }
        }
    }
}

private fun PointerInputChange.positionChanged(): Boolean = position != previousPosition

/** Где внутри [box] лежит изображение при ContentScale.Fit. */
fun fitRect(box: Size, w: Int, h: Int): Rect {
    if (w <= 0 || h <= 0 || box.width <= 0 || box.height <= 0) return Rect(Offset.Zero, box)
    val scale = minOf(box.width / w, box.height / h)
    val fw = w * scale
    val fh = h * scale
    val left = (box.width - fw) / 2
    val top = (box.height - fh) / 2
    return Rect(left, top, left + fw, top + fh)
}
