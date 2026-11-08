package org.photoranker.app.ui.trace

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Chat
import androidx.compose.material.icons.filled.AccountTree
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.Gavel
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.QuestionMark
import androidx.compose.material.icons.filled.Straighten
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.Dns
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import kotlinx.coroutines.delay
import org.photoranker.app.R
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.core.api.Api
import org.photoranker.core.api.Journal
import org.photoranker.core.api.JournalEntry
import org.photoranker.core.api.PhotoTrace
import org.photoranker.core.api.TraceJob
import org.photoranker.core.api.TraceStep
import java.time.OffsetDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

// Журнал решений — режим разработчика (ANDROID.md, раздел 5в; SERVER.md, раздел 11). Те же
// данные, что панель «Как решала система» в веб-интерфейсе: наблюдатели видят, судья решает
// и в спорной серии сомневается, консультант отвечает с проверкой, последнее слово — за
// человеком. Обновляется, когда меняется ревизия съёмки или ход её заданий (key).

private fun kindIcon(kind: String): ImageVector = when (kind) {
    "model" -> Icons.Filled.Visibility
    "measure" -> Icons.Filled.Straighten
    "rule" -> Icons.Filled.Layers
    "judge" -> Icons.Filled.Gavel
    "consultant" -> Icons.AutoMirrored.Filled.Chat
    "human" -> Icons.Filled.Person
    else -> Icons.Filled.Dns
}

private fun seconds(s: Double?): String? = when {
    s == null -> null
    s < 1 -> "${(s * 1000).toInt()} мс"
    else -> String.format(Locale.ROOT, "%.1f с", s).replace('.', ',')
}

private val CLOCK = DateTimeFormatter.ofPattern("HH:mm:ss")

private fun clock(at: String): String =
    runCatching { OffsetDateTime.parse(at).atZoneSameInstant(ZoneId.systemDefault()).format(CLOCK) }.getOrDefault(at.take(19))

@Composable
private fun statusColor(status: String): Color {
    val c = Decisions.colors
    return when (status) {
        "ok" -> c.keep
        "running" -> MaterialTheme.colorScheme.primary
        "waiting" -> c.review
        "error" -> c.reject
        else -> c.muted
    }
}

/** Загрузка с повтором по ключу: новый ключ (ревизия, ход заданий) — тихое обновление
 *  через полсекунды, без мигания прежнего содержимого. */
@Composable
private fun <T> rememberLoaded(key: Any?, load: suspend () -> T): Pair<T?, String?> {
    var data by remember { mutableStateOf<T?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(key) {
        if (data != null) delay(500)
        runCatching { load() }
            .onSuccess { data = it; error = null }
            .onFailure { error = it.message ?: it.toString() }
    }
    return data to error
}

@Composable
private fun NowLine(jobs: List<TraceJob>) {
    for (j in jobs) {
        Column(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(MaterialTheme.colorScheme.primary.copy(alpha = 0.12f)).padding(10.dp, 8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(
                listOfNotNull(stringResource(R.string.trace_now), j.kindText.ifEmpty { j.kind }, j.message.ifEmpty { null }, if (j.total > 0) "${j.done}/${j.total}" else null).joinToString(" · "),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.primary,
            )
            if (j.total > 0) LinearProgressIndicator(progress = { j.done.toFloat() / j.total }, modifier = Modifier.fillMaxWidth())
            else LinearProgressIndicator(Modifier.fillMaxWidth())
        }
    }
}

/** Цикл «видят → решает → сомневается → спрашивает → человек»: звено — сработало ли. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Cycle(steps: List<TraceStep>) {
    val rank = mapOf("error" to 5, "running" to 4, "ok" to 3, "waiting" to 2, "pending" to 1, "blocked" to 1, "skipped" to 0)
    val by = HashMap<String, String>()
    for (s in steps) {
        val key = when (s.stage) { "series" -> "perception"; "final" -> "human"; else -> s.stage }
        val prev = by[key]
        if (prev == null || (rank[s.status] ?: 0) > (rank[prev] ?: 0)) by[key] = s.status
    }
    val links = listOf(
        Triple("perception", R.string.trace_sees, Icons.Filled.Visibility),
        Triple("judge", R.string.trace_decides, Icons.Filled.Gavel),
        Triple("doubt", R.string.trace_doubts, Icons.Filled.QuestionMark),
        Triple("consultant", R.string.trace_asks, Icons.AutoMirrored.Filled.Chat),
        Triple("human", R.string.trace_human, Icons.Filled.Person),
    )
    FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp), itemVerticalAlignment = Alignment.CenterVertically) {
        links.forEachIndexed { i, (key, label, icon) ->
            if (i > 0) Text("→", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            val color = statusColor(by[key] ?: "pending")
            Row(
                Modifier.clip(CircleShape).border(1.dp, color.copy(alpha = 0.45f), CircleShape).padding(8.dp, 3.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Icon(icon, contentDescription = null, tint = color, modifier = Modifier.size(14.dp))
                Text(stringResource(label), style = MaterialTheme.typography.labelSmall, color = color)
            }
        }
    }
}

@Composable
private fun Step(s: TraceStep) {
    var open by remember(s.id) { mutableStateOf(false) }
    val color = statusColor(s.status)
    Row(
        Modifier.fillMaxWidth().clickable(enabled = s.details.isNotEmpty()) { open = !open }.padding(vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(Modifier.size(28.dp).clip(RoundedCornerShape(8.dp)).background(color.copy(alpha = 0.14f)), contentAlignment = Alignment.Center) {
            Icon(kindIcon(s.kind), contentDescription = s.kindText, tint = color, modifier = Modifier.size(16.dp))
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(s.actor, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                Text(
                    listOfNotNull(s.kindText.ifEmpty { null }, seconds(s.seconds), s.device).joinToString(" · "),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Text(s.summary, style = MaterialTheme.typography.bodySmall)
            if (open) for (d in s.details) Text("· $d", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            else if (s.details.isNotEmpty()) Text(stringResource(R.string.trace_more), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

private val STAGE_TITLE = mapOf(
    "perception" to R.string.trace_stage_perception,
    "series" to R.string.trace_stage_series,
    "judge" to R.string.trace_stage_judge,
    "doubt" to R.string.trace_stage_doubt,
    "consultant" to R.string.trace_stage_consultant,
    "human" to R.string.trace_stage_human,
    "final" to R.string.trace_stage_final,
)

/** «Как решала система» для кадра; onOpen — другой кадр серии. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TraceSheet(api: Api, loader: coil3.ImageLoader, shootId: String, photoId: String, liveKey: Any?, onOpen: (String) -> Unit, onDismiss: () -> Unit) {
    val sheet = rememberModalBottomSheetState(skipPartiallyExpanded = false)
    val (trace, error) = rememberLoaded<PhotoTrace>(listOf(photoId, liveKey)) { api.trace(shootId, photoId) }
    // наблюдателей много: все готовы — свёрнуты в строку; идёт анализ или ошибка — раскрыты
    val observersOpen = remember { mutableStateMapOf<String, Boolean>() }
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheet) {
        LazyColumn(Modifier.fillMaxWidth().fillMaxHeight(0.92f).padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            item {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Filled.AccountTree, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Text(stringResource(R.string.trace_title), style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                    Text(stringResource(R.string.trace_dev), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                }
            }
            val t = trace
            if (t == null || t.photo != photoId) {
                item { Text(error ?: stringResource(R.string.trace_loading), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(vertical = 12.dp)) }
                return@LazyColumn
            }
            item { Text(t.name, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            item { Column(Modifier.padding(vertical = 6.dp)) { Cycle(t.steps) } }
            item { Column(verticalArrangement = Arrangement.spacedBy(6.dp)) { NowLine(t.jobs) } }
            val groups = t.steps.groupBy { it.stage }
            for ((stage, list) in groups) {
                val busy = list.any { it.status != "ok" && it.status != "skipped" }
                val collapsible = stage == "perception"
                val open = !collapsible || (observersOpen[stage] ?: busy)
                item(key = "h-$stage") {
                    Row(
                        Modifier.fillMaxWidth().padding(top = 10.dp, bottom = 2.dp)
                            .clickable(enabled = collapsible) { observersOpen[stage] = !open },
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            stringResource(STAGE_TITLE[stage] ?: R.string.trace_title).uppercase(),
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.weight(1f),
                        )
                        if (collapsible) {
                            val ok = list.count { it.status == "ok" }
                            val total = list.sumOf { it.seconds ?: 0.0 }
                            Text(
                                listOfNotNull("$ok/${list.size}", seconds(total.takeIf { it > 0 })).joinToString(" · "),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Icon(if (open) Icons.Filled.ExpandLess else Icons.Filled.ExpandMore, contentDescription = null, modifier = Modifier.size(18.dp))
                        }
                    }
                }
                if (open) items(list, key = { it.id }) { Step(it) }
                if (stage == "judge" && t.series.size > 1) {
                    item(key = "members") {
                        LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(start = 38.dp, top = 2.dp, bottom = 4.dp)) {
                            items(t.series, key = { it.id }) { m ->
                                val border = if (m.self) MaterialTheme.colorScheme.primary else Color.Transparent
                                Box(Modifier.size(56.dp).clip(RoundedCornerShape(8.dp)).border(2.dp, border, RoundedCornerShape(8.dp)).clickable(enabled = !m.self) { onOpen(m.id) }) {
                                    AsyncImage(model = api.previewUrl(m.id, 256), imageLoader = loader, contentDescription = m.name, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxWidth().fillMaxHeight())
                                    Text(
                                        m.rank.toString(),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = Color.White,
                                        modifier = Modifier.padding(3.dp).clip(RoundedCornerShape(4.dp)).background(Color.Black.copy(alpha = 0.6f)).padding(horizontal = 4.dp),
                                    )
                                }
                            }
                        }
                    }
                }
            }
            item { Spacer(Modifier.height(24.dp)) }
        }
    }
}

/** Журнал съёмки: сводка цикла и хроника; onOpen — открыть кадр записи. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun JournalSheet(api: Api, shootId: String, liveKey: Any?, onOpen: (String) -> Unit, onDismiss: () -> Unit) {
    val sheet = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val (journal, error) = rememberLoaded<Journal>(liveKey) { api.journal(shootId) }
    val list = rememberLazyListState()
    LaunchedEffect(journal?.entries?.size) {
        // новое — внизу: хроника открывается на последних записях
        val n = journal?.entries?.size ?: return@LaunchedEffect
        if (n > 0) list.scrollToItem(n + 2)
    }
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheet) {
        LazyColumn(state = list, modifier = Modifier.fillMaxWidth().fillMaxHeight(0.92f).padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            item {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Filled.AccountTree, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Text(stringResource(R.string.journal_title), style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                    Text(stringResource(R.string.trace_dev), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                }
            }
            val j = journal
            if (j == null) {
                item { Text(error ?: stringResource(R.string.trace_loading), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(vertical = 12.dp)) }
                return@LazyColumn
            }
            item {
                val s = j.summary
                Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    SummaryCard(Icons.Filled.Visibility, s.observers.toString(), stringResource(R.string.journal_observers, s.perceived, s.photos))
                    SummaryCard(Icons.Filled.Layers, s.series?.toString() ?: "—", stringResource(R.string.journal_series))
                    SummaryCard(Icons.Filled.QuestionMark, s.disputed.toString(), stringResource(R.string.journal_doubts))
                    SummaryCard(Icons.AutoMirrored.Filled.Chat, "${s.accepted}/${s.consulted}", stringResource(R.string.journal_consultant))
                    SummaryCard(Icons.Filled.Person, s.human.toString(), stringResource(R.string.journal_human))
                }
            }
            item { Column(verticalArrangement = Arrangement.spacedBy(6.dp)) { NowLine(j.jobs) } }
            items(j.entries.size) { i -> Entry(j.entries[i], onOpen) }
            item { Spacer(Modifier.height(24.dp)) }
        }
    }
}

@Composable
private fun androidx.compose.foundation.layout.RowScope.SummaryCard(icon: ImageVector, big: String, small: String) {
    Column(
        Modifier.weight(1f).clip(RoundedCornerShape(10.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh).padding(6.dp, 8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Icon(icon, contentDescription = null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(14.dp))
            Text(big, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        }
        Text(small, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 3)
    }
}

@Composable
private fun Entry(e: JournalEntry, onOpen: (String) -> Unit) {
    val c = Decisions.colors
    val tint = when (e.level) { "doubt" -> c.review; "error" -> c.reject; "warn" -> c.review; else -> MaterialTheme.colorScheme.onSurface }
    Column(
        Modifier.fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(if (e.level == "doubt") c.review.copy(alpha = 0.08f) else Color.Transparent)
            .clickable(enabled = e.photo != null) { e.photo?.let(onOpen) }
            .padding(6.dp, 6.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(clock(e.at), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Icon(kindIcon(e.kind), contentDescription = null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(14.dp))
            Text(e.actor, style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.width(2.dp).weight(1f))
            if (e.photo != null) Text(stringResource(R.string.journal_open), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
        }
        Text(e.text, style = MaterialTheme.typography.bodySmall, color = tint)
        if (e.details.isNotEmpty()) Text(e.details.joinToString(" · "), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    HorizontalDivider(color = c.hairline)
}
