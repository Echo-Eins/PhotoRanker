package org.photoranker.app.ui.atlas

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.exponentialDecay
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.Loading
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.core.atlas.GraphLayout
import org.photoranker.core.atlas.Tower
import org.photoranker.core.atlas.place
import java.time.ZoneId
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Башня группы (ATLAS.md, 5.4): кадры по спирали на стене цилиндра в порядке вида группы;
 * вертикальное перетаскивание и инерция — путешествие по порядку, горизонтальное — по
 * витку, щипок — ближе и дальше, «проезд» — сама по порядку с остановкой у разделов.
 * Пока башня движется — только клетки страниц; встала — превью ближних кадров.
 */
@Composable
fun TowerScreen(
    serverId: String,
    scope: String,
    hub: Int,
    order: String,
    onOpenPhoto: (shootId: String, photoId: String) -> Unit,
    onBack: () -> Unit,
) {
    val graph = LocalGraph.current
    val context = LocalContext.current
    val server = graph.servers.get(serverId)
    if (server == null) {
        Placeholder(title = stringResource(R.string.library_no_server), action = stringResource(R.string.back), onAction = onBack)
        return
    }
    val vm: AtlasViewModel = viewModel(key = "atlas/$serverId/$scope") { AtlasViewModel(graph, server, scope, context.applicationContext) }
    val state by vm.state.collectAsState()
    val model = state.model
    val members = vm.focusMembers() ?: state.layout?.hubs?.getOrNull(hub)?.members
    var currentOrder by remember { mutableStateOf(order) }
    if (model == null || members == null) {
        Loading(text = stringResource(R.string.atlas_loading))
        return
    }
    val zone = remember { ZoneId.systemDefault().rules.getOffset(java.time.Instant.now()).totalSeconds }
    val sequence = remember(model, members, currentOrder) { GraphLayout.focusSequence(model, members, currentOrder, zone) }
    val tower = remember(sequence) { Tower.layout(sequence.seq.size, sequence.sections) }
    val place = remember { Animatable(0f) }
    var dist by remember { mutableFloatStateOf(3.4f) }
    var moving by remember { mutableStateOf(false) }
    var playing by remember { mutableStateOf(false) }
    var selectedK by remember { mutableIntStateOf(-1) }
    var tick by remember { mutableIntStateOf(0) }
    val scopeC = rememberCoroutineScope()
    var settleJob by remember { mutableStateOf<Job?>(null) }
    val pagesVersion by vm.pages.version.collectAsState()
    val previewsVersion by vm.previews.version.collectAsState()
    val measurer = rememberTextMeasurer()
    val colors = Decisions.colors
    val cards = remember { ArrayList<Tower.Card>() }
    val pool = remember { ArrayList<Tower.Card>() }

    fun settle() {
        settleJob?.cancel()
        settleJob = scopeC.launch {
            delay(260)
            moving = false
            // встать на ближайший кадр
            val target = Tower.nearest(tower, place.value.toDouble()).toFloat()
            if (abs(target - place.value) > 0.01f) place.animateTo(target, tween(220))
            tick++
        }
    }

    LaunchedEffect(playing) {
        if (!playing) return@LaunchedEffect
        val perSecond = 1.6f
        var lastSection = Tower.sectionAt(tower, place.value.toDouble())
        while (isActive && playing) {
            val next = place.value + perSecond / 60f
            if (next >= tower.count - 1) {
                place.snapTo((tower.count - 1).toFloat())
                playing = false
                break
            }
            place.snapTo(next)
            val sec = Tower.sectionAt(tower, place.value.toDouble())
            if (sec != lastSection) {
                lastSection = sec
                tick++
                delay(1200) // остановка у раздела
            }
            kotlinx.coroutines.delay(16)
        }
        settle()
    }
    LaunchedEffect(Unit) { vm.pages.ensure(model.snapshot.pages, model.snapshot.pages.map { it.page }.toSet()) }

    val current = Tower.nearest(tower, place.value.toDouble())
    val currentIndex = sequence.seq.getOrNull(current) ?: -1
    val section = tower.sections.getOrNull(Tower.sectionAt(tower, place.value.toDouble()))

    Scaffold(
        topBar = {
            AppBar(
                title = state.focusName.ifEmpty { stringResource(R.string.atlas_tower) },
                subtitle = listOfNotNull(if (tower.count > 0) stringResource(R.string.photo_n_of, current + 1, tower.count) else null, section?.title).joinToString(" · "),
                onBack = onBack,
                actions = {
                    IconButton(onClick = { playing = !playing }) {
                        Icon(if (playing) Icons.Filled.Pause else Icons.Filled.PlayArrow, contentDescription = stringResource(R.string.tower_play))
                    }
                },
            )
        },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(12.dp, 4.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for ((key, name) in GraphLayout.ORDERS) {
                    if (key == "similar" && model.sim == null) continue
                    FilterChip(selected = currentOrder == key, onClick = { currentOrder = key; selectedK = -1; scopeC.launch { place.snapTo(0f) } }, label = { Text(name) })
                }
            }
            Row(Modifier.weight(1f).fillMaxWidth()) {
                Canvas(
                    Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .background(Color.Black)
                        .pointerInput(tower) {
                            detectTapGestures(
                                onTap = { at ->
                                    // ближайшая карточка сверху вниз по глубине
                                    val hit = cards.lastOrNull { abs(at.x - it.sx) <= it.w / 2 && abs(at.y - it.sy) <= it.h / 2 && it.facing > 0f }
                                    if (hit != null) {
                                        selectedK = hit.index
                                        scopeC.launch { place.animateTo(hit.index.toFloat(), tween(260)); tick++ }
                                    }
                                },
                                onDoubleTap = { at ->
                                    val hit = cards.lastOrNull { abs(at.x - it.sx) <= it.w / 2 && abs(at.y - it.sy) <= it.h / 2 && it.facing > 0f }
                                    val idx = hit?.let { sequence.seq.getOrNull(it.index) } ?: return@detectTapGestures
                                    vm.shootIdOf(idx)?.let { onOpenPhoto(it, model.ids[idx]) }
                                },
                            )
                        }
                        .pointerInput(tower) {
                            awaitEachGesture {
                                val down = awaitFirstDown(requireUnconsumed = false)
                                scopeC.launch { place.stop() }
                                playing = false
                                val tracker = VelocityTracker()
                                tracker.addPosition(down.uptimeMillis, down.position)
                                var moved = false
                                do {
                                    val event = awaitPointerEvent()
                                    val zoom = event.calculateZoom()
                                    val pan = event.calculatePan()
                                    if (zoom != 1f) dist = (dist / zoom).coerceIn(0.9f, tower.perTurn * Tower.PITCH.toFloat() / 2f)
                                    if (pan != Offset.Zero) {
                                        val frontPx = (focalPx(size.height.toFloat()) / dist).toFloat()
                                        // палец вверх — башня уходит вверх, взгляд вниз по порядку (этажи);
                                        // палец влево — поворот, следующий по витку встаёт перед глазами
                                        val ds = -pan.y / (frontPx * Tower.RISE.toFloat()) * tower.perTurn - pan.x / (frontPx * Tower.PITCH.toFloat())
                                        scopeC.launch { place.snapTo((place.value + ds).coerceIn(0f, max(0, tower.count - 1).toFloat())) }
                                    }
                                    if (abs(pan.x) + abs(pan.y) > 0.5f || zoom != 1f) {
                                        moved = true
                                        moving = true
                                        event.changes.forEach { if (it.position != it.previousPosition) it.consume() }
                                    }
                                    event.changes.firstOrNull()?.let { tracker.addPosition(it.uptimeMillis, it.position) }
                                } while (event.changes.any { it.pressed })
                                if (moved) {
                                    val v = tracker.calculateVelocity()
                                    val frontPx = (focalPx(size.height.toFloat()) / dist).toFloat()
                                    val vs = -v.y / (frontPx * Tower.RISE.toFloat()) * tower.perTurn - v.x / (frontPx * Tower.PITCH.toFloat())
                                    scopeC.launch {
                                        place.animateDecay(vs, exponentialDecay(frictionMultiplier = 2.5f)) {
                                            if (value < 0f || value > tower.count - 1) scopeC.launch { place.stop() }
                                        }
                                        place.snapTo(place.value.coerceIn(0f, max(0, tower.count - 1).toFloat()))
                                        settle()
                                    }
                                } else {
                                    settle()
                                }
                            }
                        },
                ) {
                    @Suppress("UNUSED_EXPRESSION") pagesVersion
                    @Suppress("UNUSED_EXPRESSION") previewsVersion
                    @Suppress("UNUSED_EXPRESSION") tick
                    val focal = focalPx(size.height)
                    val s = place.value.toDouble()
                    Tower.project(tower, s, dist.toDouble(), focal, size.width, size.height, { k -> val i = sequence.seq[k]; if (model.w[i] > 0 && model.h[i] > 0) model.w[i].toFloat() / model.h[i] else 1f }, cards, pool)
                    // кольца разделов с подписью
                    for (sec in tower.sections) {
                        val path = Path()
                        var started = false
                        var frontX = 0f
                        var frontY = 0f
                        var bestFacing = -2f
                        for (step in 0..48) {
                            val phi = sec.theta - PI + 2 * PI * step / 48
                            val p = Tower.ringPoint(tower, s, dist.toDouble(), focal, size.width, size.height, sec.y, phi) ?: continue
                            if (p[2] < -0.15f) {
                                started = false
                                continue
                            }
                            if (!started) {
                                path.moveTo(p[0], p[1])
                                started = true
                            } else {
                                path.lineTo(p[0], p[1])
                            }
                            if (p[2] > bestFacing) {
                                bestFacing = p[2]
                                frontX = p[0]
                                frontY = p[1]
                            }
                        }
                        drawPath(path, colors.muted.copy(alpha = 0.5f), style = Stroke(2f))
                        if (bestFacing > 0.5f && frontY > -40 && frontY < size.height + 40) {
                            val text = "${sec.title} · ${sec.size}"
                            val layout = measurer.measure(text, TextStyle(fontSize = 13.sp, fontWeight = FontWeight.Medium, color = Color.White))
                            drawRect(Color.Black.copy(alpha = 0.55f), Offset(frontX - layout.size.width / 2 - 6, frontY - layout.size.height - 4), Size(layout.size.width + 12f, layout.size.height + 4f))
                            drawText(layout, topLeft = Offset(frontX - layout.size.width / 2, frontY - layout.size.height - 2))
                        }
                    }
                    // карточки — от дальних к ближним
                    val texture = vm.pages.texture
                    val wantPreview = ArrayList<Triple<String, Int, Double>>()
                    for (card in cards) {
                        val i = sequence.seq[card.index]
                        val alpha = if (card.facing < 0f) 0.25f else (0.45f + 0.55f * card.facing).coerceIn(0.3f, 1f)
                        val left = card.sx - card.w / 2
                        val top = card.sy - card.h / 2
                        var drawn = false
                        if (card.facing > 0.3f && card.h >= 64f) {
                            val sizePx = if (card.h >= 400f) 640 else 256
                            val entry = vm.previews.get(model.ids[i], sizePx) ?: vm.previews.any(model.ids[i])
                            if (entry != null) {
                                drawImage(entry.image, IntOffset.Zero, IntSize(entry.width, entry.height), IntOffset(left.roundToInt(), top.roundToInt()), IntSize(max(1, card.w.roundToInt()), max(1, card.h.roundToInt())), alpha = alpha, filterQuality = FilterQuality.Medium)
                                drawn = true
                            } else if (!moving && abs(card.index - s) <= 14) {
                                wantPreview.add(Triple(model.ids[i], sizePx, abs(card.index - s)))
                            }
                        }
                        if (!drawn) {
                            val cell = texture.place(model.cell[i])
                            val page = cell?.let { vm.pages.best(it.page, card.h) }
                            if (cell != null && page != null) {
                                val cp = page.cellPx
                                val aspect = if (model.w[i] > 0 && model.h[i] > 0) model.w[i].toFloat() / model.h[i] else 1f
                                val srcW = max(1, (cp * (if (aspect >= 1f) 1f else aspect)).roundToInt())
                                val srcH = max(1, (cp * (if (aspect >= 1f) 1f / aspect else 1f)).roundToInt())
                                drawImage(page.image, IntOffset(cell.col * cp, cell.row * cp), IntSize(srcW, srcH), IntOffset(left.roundToInt(), top.roundToInt()), IntSize(max(1, card.w.roundToInt()), max(1, card.h.roundToInt())), alpha = alpha, filterQuality = FilterQuality.Medium)
                            } else {
                                drawRect(colors.muted.copy(alpha = 0.2f * alpha), Offset(left, top), Size(card.w, card.h))
                            }
                        }
                        val c = decisionColorOf(colors, model.decisionName(i))
                        drawRect(c.copy(alpha = alpha), Offset(left, top), Size(card.w, card.h), style = Stroke(if (card.index == selectedK) 4f else 1.5f))
                        if (card.index == current && card.facing > 0.5f) drawRect(Color.White.copy(alpha = 0.9f), Offset(left - 3, top - 3), Size(card.w + 6, card.h + 6), style = Stroke(2f))
                    }
                    if (!moving && wantPreview.isNotEmpty()) {
                        // ближние к взгляду — первыми: кадр перед глазами становится чётким раньше соседей
                        for ((id, sizePx, _) in wantPreview.sortedBy { it.third }.take(12)) scopeC.launch { vm.previews.load(id, sizePx) }
                    }
                }
                // этажи: разделы
                Column(
                    Modifier.width(132.dp).fillMaxHeight().background(MaterialTheme.colorScheme.surfaceContainer).verticalScroll(rememberScrollState()).padding(6.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    for ((k, sec) in tower.sections.withIndex()) {
                        val active = section === sec
                        Column(
                            Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
                                .background(if (active) MaterialTheme.colorScheme.surfaceContainerHighest else Color.Transparent)
                                .clickable { playing = false; scopeC.launch { place.animateTo(sec.start.toFloat(), tween(400)); tick++ } }
                                .padding(8.dp, 6.dp),
                        ) {
                            Text(sec.title, style = MaterialTheme.typography.labelMedium, maxLines = 2)
                            Text(stringResource(R.string.atlas_frames, sec.size), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        if (k == tower.sections.lastIndex) Unit
                    }
                }
            }
            if (tower.count > 1) {
                Slider(
                    value = place.value,
                    onValueChange = { v -> playing = false; moving = true; scopeC.launch { place.snapTo(v) } },
                    onValueChangeFinished = { settle() },
                    valueRange = 0f..(tower.count - 1).toFloat(),
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                )
            }
            if (currentIndex >= 0) SelectedPanel(vm, model, currentIndex, onOpenPhoto = onOpenPhoto, onClose = {})
        }
    }
}

private fun focalPx(viewH: Float): Double = viewH * 0.95

private fun decisionColorOf(c: org.photoranker.app.ui.theme.DecisionColors, name: String): Color = when (name) {
    "best" -> c.best
    "keep" -> c.keep
    "review" -> c.review
    "reject" -> c.reject
    "duplicate" -> c.faint
    else -> c.muted
}
