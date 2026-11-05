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
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import coil3.ImageLoader
import coil3.compose.AsyncImage

/** Область находки в пикселях канонического кадра и её цвет. */
data class Region(val box: List<Int>, val color: Color, val label: String)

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
) {
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    LaunchedEffect(scale) { onZoomed(scale > 1.01f) }
    LaunchedEffect(model) {
        scale = 1f
        offset = Offset.Zero
    }
    BoxWithConstraints(modifier.fillMaxSize()) {
        val density = LocalDensity.current
        val box = with(density) { Size(maxWidth.toPx(), maxHeight.toPx()) }
        val fitted = remember(box, imageWidth, imageHeight) { fitRect(box, imageWidth, imageHeight) }

        fun clamp(o: Offset, s: Float): Offset {
            val maxX = ((fitted.width * s - box.width) / 2).coerceAtLeast(0f)
            val maxY = ((fitted.height * s - box.height) / 2).coerceAtLeast(0f)
            return Offset(o.x.coerceIn(-maxX, maxX), o.y.coerceIn(-maxY, maxY))
        }

        Box(
            Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTapGestures(onDoubleTap = { tap ->
                        if (scale > 1.01f) {
                            scale = 1f
                            offset = Offset.Zero
                        } else {
                            scale = 2.5f
                            val center = Offset(box.width / 2, box.height / 2)
                            offset = clamp((center - tap) * (scale - 1), scale)
                        }
                    })
                }
                .pointerInput(Unit) {
                    awaitEachGesture {
                        awaitFirstDown(requireUnconsumed = false)
                        do {
                            val event = awaitPointerEvent()
                            val zoom = event.calculateZoom()
                            val pan = event.calculatePan()
                            val multi = event.changes.size > 1
                            if (multi || scale > 1.01f) {
                                val newScale = (scale * zoom).coerceIn(1f, 8f)
                                scale = newScale
                                offset = if (newScale <= 1.01f) Offset.Zero else clamp(offset + pan, newScale)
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
                        scaleX = scale
                        scaleY = scale
                        translationX = offset.x
                        translationY = offset.y
                    },
            ) {
                AsyncImage(model = model, imageLoader = imageLoader, contentDescription = null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                if (showRegions && regions.isNotEmpty() && imageWidth > 0 && imageHeight > 0) {
                    val stroke = with(density) { 2.dp.toPx() }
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

private fun androidx.compose.ui.input.pointer.PointerInputChange.positionChanged(): Boolean = position != previousPosition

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
