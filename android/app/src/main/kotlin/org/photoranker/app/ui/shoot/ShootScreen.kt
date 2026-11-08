package org.photoranker.app.ui.shoot

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddPhotoAlternate
import androidx.compose.material.icons.automirrored.filled.CallMerge
import androidx.compose.material.icons.automirrored.filled.CallSplit
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Compare
import androidx.compose.material.icons.filled.IosShare
import androidx.compose.material.icons.filled.Map
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import coil3.compose.AsyncImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import androidx.compose.material.icons.filled.AccountTree
import org.photoranker.app.ui.trace.JournalSheet
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.DecisionBadge
import org.photoranker.app.ui.components.Loading
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.ui.components.Stars
import org.photoranker.app.ui.components.decisionText
import org.photoranker.app.ui.components.labelColor
import org.photoranker.app.ui.export.ExportSheet
import org.photoranker.app.ui.library.jobKind
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.app.util.Format
import org.photoranker.core.api.ApiError
import org.photoranker.core.manifest.Filter
import org.photoranker.core.manifest.Order
import org.photoranker.core.manifest.Photo
import org.photoranker.core.manifest.SeriesBlock
import org.photoranker.core.manifest.rankText

/**
 * Сетка съёмки по сериям: лучший первым, решение — цветом и подписью, фильтры по итогу.
 * Долгое касание — выделение: решения пачкой, «отдельной серией», сравнение двух кадров;
 * меню серии — объединить с предыдущей. Правки серий отменяются из уведомления.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun ShootScreen(
    serverId: String,
    shootId: String,
    onOpenPhoto: (String, String) -> Unit,
    onAddPhotos: () -> Unit,
    onAtlas: (String) -> Unit,
    onCompare: (String, String) -> Unit,
    onBack: () -> Unit,
) {
    val graph = LocalGraph.current
    val vm: ShootViewModel = viewModel(key = "$serverId/$shootId") { ShootViewModel(graph, serverId, shootId) }
    val server = vm.server
    val stateFlow = vm.state
    if (server == null || stateFlow == null) {
        Placeholder(title = stringResource(R.string.library_no_server), action = stringResource(R.string.back), onAction = onBack)
        return
    }
    val state by stateFlow.collectAsState()
    val filter by vm.filter.collectAsState()
    val api = remember(server) { graph.api(server) }
    val loader = remember(server) { graph.imageLoader(server) }
    val dev by graph.dev.on.collectAsState()
    var journal by remember { mutableStateOf(false) }
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val manifest = state.manifest
    val counts = remember(manifest) { manifest?.let { Order.counts(it) } ?: emptyMap() }
    val blocks = remember(manifest, filter) { manifest?.let { Order.blocks(it, filter) } ?: emptyList() }
    var selection by remember { mutableStateOf<Set<String>>(emptySet()) }
    var menu by remember { mutableStateOf(false) }
    var export by remember { mutableStateOf(false) }
    val undoLabel = stringResource(R.string.undo)
    val editedText = stringResource(R.string.series_edited)
    val undoneText = stringResource(R.string.series_undone)

    LaunchedEffect(state.error) {
        val text = state.error ?: return@LaunchedEffect
        if (!state.unauthorized) {
            snackbar.showSnackbar(text)
            vm.repo?.clearError()
        }
    }

    /** Правка серий с отменой из уведомления. */
    fun edit(block: suspend () -> List<Long>) {
        scope.launch {
            val edits = try {
                withContext(Dispatchers.IO) { block() }
            } catch (e: ApiError) {
                snackbar.showSnackbar(e.message ?: "")
                return@launch
            }
            selection = emptySet()
            val r = snackbar.showSnackbar(editedText, actionLabel = undoLabel, duration = SnackbarDuration.Long)
            if (r == SnackbarResult.ActionPerformed) {
                runCatching { withContext(Dispatchers.IO) { vm.repo?.undo(edits) } }
                snackbar.showSnackbar(undoneText)
            }
        }
    }

    val selectedPhotos = remember(selection, manifest) { manifest?.photos?.filter { it.photoId in selection } ?: emptyList() }
    val selectionSeries = remember(selectedPhotos) { selectedPhotos.mapNotNull { it.series?.id }.toSet() }

    Scaffold(
        topBar = {
            if (selection.isNotEmpty()) {
                AppBar(
                    title = pluralStringResource(R.plurals.frames, selection.size, selection.size),
                    subtitle = stringResource(R.string.selection_hint),
                    onBack = { selection = emptySet() },
                    actions = {
                        if (selection.size == 2) {
                            IconButton(onClick = { val (a, b) = selection.toList(); onCompare(a, b) }) { Icon(Icons.Filled.Compare, contentDescription = stringResource(R.string.compare_title)) }
                        }
                        if (selectionSeries.size == 1) {
                            IconButton(onClick = { edit { vm.repo!!.splitSeries(selectionSeries.first(), selection.toList()) } }) {
                                Icon(Icons.AutoMirrored.Filled.CallSplit, contentDescription = stringResource(R.string.series_split))
                            }
                        }
                        IconButton(onClick = { selection = emptySet() }) { Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.cancel)) }
                    },
                )
            } else {
                AppBar(
                    title = manifest?.shoot?.name ?: stringResource(R.string.shoot_title),
                    subtitle = manifest?.let { m ->
                        listOfNotNull(
                            pluralStringResource(R.plurals.frames, m.photos.size, m.photos.size),
                            m.shoot.first?.let { Format.date(it) },
                        ).joinToString(" · ")
                    },
                    onBack = onBack,
                    actions = {
                        IconButton(onClick = { manifest?.let { onAtlas(it.shoot.name) } }, enabled = manifest != null) { Icon(Icons.Filled.Map, contentDescription = stringResource(R.string.atlas_title)) }
                        IconButton(onClick = { export = true }, enabled = manifest != null) { Icon(Icons.Filled.IosShare, contentDescription = stringResource(R.string.export_title)) }
                        if (dev) IconButton(onClick = { journal = true }, enabled = manifest != null) { Icon(Icons.Filled.AccountTree, contentDescription = stringResource(R.string.journal_title)) }
                        IconButton(onClick = { menu = true }) { Icon(Icons.Filled.MoreVert, contentDescription = null) }
                        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                            DropdownMenuItem(text = { Text(stringResource(R.string.shoot_add_photos)) }, leadingIcon = { Icon(Icons.Filled.AddPhotoAlternate, null) }, onClick = { menu = false; onAddPhotos() })
                            DropdownMenuItem(text = { Text(stringResource(R.string.refresh)) }, leadingIcon = { Icon(Icons.Filled.Refresh, null) }, onClick = { menu = false; vm.repo?.refresh(full = true) })
                        }
                    },
                )
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            state.analyzing?.let { job ->
                Column(Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer).padding(16.dp, 8.dp)) {
                    Text(
                        listOfNotNull(jobKind(job.kind), if (job.total > 0) "${job.done}/${job.total}" else null, job.message).joinToString(" · "),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                        maxLines = 2,
                    )
                    if (job.total > 0) {
                        LinearProgressIndicator(progress = { job.done.toFloat() / job.total }, modifier = Modifier.fillMaxWidth().padding(top = 6.dp))
                    } else {
                        LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 6.dp))
                    }
                }
            }
            if (manifest == null) {
                if (state.error != null) {
                    Placeholder(title = stringResource(R.string.shoot_load_failed), text = state.error, action = stringResource(R.string.retry), onAction = { vm.repo?.refresh(full = true) })
                } else {
                    Loading(text = stringResource(R.string.shoot_loading))
                }
                return@Column
            }
            if (selection.isNotEmpty()) {
                SelectionBar(
                    onChoose = { choice -> for (id in selection) vm.repo?.decide(id, choice, clear = choice == null, rating = null); selection = emptySet() },
                )
            } else {
                FilterRow(filter, counts, manifest.photos.size, onSelect = vm::setFilter)
            }
            if (manifest.photos.isEmpty()) {
                Placeholder(title = stringResource(R.string.shoot_empty_title), text = stringResource(R.string.shoot_empty_text), action = stringResource(R.string.shoot_add_photos), onAction = onAddPhotos)
                return@Column
            }
            if (blocks.isEmpty()) {
                Placeholder(title = stringResource(R.string.shoot_filter_empty))
                return@Column
            }
            LazyVerticalGrid(
                columns = GridCells.Fixed(3),
                contentPadding = PaddingValues(2.dp, 4.dp, 2.dp, 24.dp),
                horizontalArrangement = Arrangement.spacedBy(2.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp),
                modifier = Modifier.fillMaxSize(),
            ) {
                blocks.forEachIndexed { bi, block ->
                    val seriesId = block.seriesId
                    if (seriesId != null) {
                        val prev = blocks.subList(0, bi).lastOrNull { it.seriesId != null }?.seriesId
                        item(key = "h-$seriesId", span = { GridItemSpan(maxLineSpan) }) {
                            SeriesHeader(
                                block,
                                canMerge = prev != null && filter == Filter.ALL,
                                onMerge = { prev?.let { p -> edit { vm.repo!!.mergeSeries(seriesId, p) } } },
                            )
                        }
                    }
                    for (p in block.photos) {
                        item(key = p.photoId) {
                            Tile(
                                photo = p,
                                url = api.previewUrl(p.photoId, 320),
                                loader = loader,
                                selected = p.photoId in selection,
                                selecting = selection.isNotEmpty(),
                                onClick = {
                                    if (selection.isNotEmpty()) selection = if (p.photoId in selection) selection - p.photoId else selection + p.photoId
                                    else onOpenPhoto(p.photoId, filter.name)
                                },
                                onLongClick = { selection = selection + p.photoId },
                            )
                        }
                    }
                }
            }
        }
    }

    if (export && manifest != null) {
        ExportSheet(server = server, shootId = shootId, manifest = manifest, onMessage = { scope.launch { snackbar.showSnackbar(it) } }, onDismiss = { export = false })
    }
    if (journal && manifest != null) {
        // ревизия и ход заданий — хроника дописывается, пока идёт анализ или вопрос консультанту
        val live = manifest.revision to state.jobs.values.map { Triple(it.id, it.done, it.message) }
        JournalSheet(
            api = api,
            shootId = shootId,
            liveKey = live,
            onOpen = { photoId -> journal = false; onOpenPhoto(photoId, "ALL") },
            onDismiss = { journal = false },
        )
    }
}

@Composable
private fun SelectionBar(onChoose: (String?) -> Unit) {
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(12.dp, 6.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for ((value, label) in listOf("best" to R.string.decision_best, "keep" to R.string.decision_keep, "reject" to R.string.decision_reject)) {
            val c = Decisions.colors.of(value)
            FilterChip(selected = false, onClick = { onChoose(value) }, label = { Text(stringResource(label)) }, leadingIcon = { Box(Modifier.size(10.dp).clip(CircleShape).background(c)) })
        }
        FilterChip(selected = false, onClick = { onChoose(null) }, label = { Text(stringResource(R.string.decision_clear)) })
    }
}

@Composable
private fun FilterRow(filter: Filter, counts: Map<String, Int>, total: Int, onSelect: (Filter) -> Unit) {
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(12.dp, 6.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        for (f in Filter.entries) {
            val n = when (f) {
                Filter.ALL -> total
                else -> f.values!!.sumOf { counts[it] ?: 0 }
            }
            if (f != Filter.ALL && n == 0) continue
            val label = when (f) {
                Filter.ALL -> stringResource(R.string.filter_all)
                Filter.BEST -> stringResource(R.string.decision_best_pl)
                Filter.REVIEW -> stringResource(R.string.decision_review_pl)
                Filter.KEEP -> stringResource(R.string.decision_keep_pl)
                Filter.REJECT -> stringResource(R.string.decision_reject_pl)
            }
            FilterChip(selected = filter == f, onClick = { onSelect(f) }, label = { Text("$label · $n") })
        }
    }
}

@Composable
private fun SeriesHeader(block: SeriesBlock, canMerge: Boolean, onMerge: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    Row(Modifier.fillMaxWidth().padding(10.dp, 6.dp, 4.dp, 0.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(
            block.name ?: (Format.clock(block.time) + " · " + pluralStringResource(R.plurals.frames, block.size, block.size)),
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (block.contested) {
            Spacer(Modifier.width(8.dp))
            Text(stringResource(R.string.series_contested), style = MaterialTheme.typography.labelMedium, color = Decisions.colors.review)
        }
        Spacer(Modifier.weight(1f))
        if (canMerge) {
            IconButton(onClick = { menu = true }, modifier = Modifier.size(32.dp)) { Icon(Icons.Filled.MoreVert, contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant) }
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(text = { Text(stringResource(R.string.series_merge_prev)) }, leadingIcon = { Icon(Icons.AutoMirrored.Filled.CallMerge, null) }, onClick = { menu = false; onMerge() })
            }
        }
    }
}

@Composable
private fun Tile(photo: Photo, url: String, loader: coil3.ImageLoader, selected: Boolean, selecting: Boolean, onClick: () -> Unit, onLongClick: () -> Unit) {
    val decided = photo.decision.system != null || photo.decision.user?.value != null
    val color = Decisions.colors.of(photo.decision.value)
    Box(
        Modifier
            .aspectRatio(1f)
            .clip(RoundedCornerShape(4.dp))
            .background(MaterialTheme.colorScheme.surfaceContainerHigh)
            .combinedClickable(onClick = onClick, onLongClick = onLongClick)
            .then(if (selected) Modifier.border(3.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(4.dp)) else Modifier),
    ) {
        AsyncImage(model = url, imageLoader = loader, contentDescription = photo.fileName, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
        if (photo.decision.value == "reject" || photo.decision.value == "duplicate") {
            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.35f)))
        }
        if (selecting && !selected) Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.25f)))
        if (decided) {
            Row(Modifier.align(Alignment.BottomStart).padding(4.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                DecisionBadge(photo.decision.value, compact = true, user = photo.decision.source == "user")
                photo.rankText()?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = Color.White, fontWeight = FontWeight.Medium) }
            }
        }
        if (photo.decision.rating > 0) {
            Stars(photo.decision.rating, size = 9, modifier = Modifier.align(Alignment.TopStart).padding(4.dp))
        }
        Row(Modifier.align(Alignment.TopEnd).padding(5.dp), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
            photo.decision.color?.let { Box(Modifier.size(8.dp).clip(CircleShape).background(labelColor(it))) }
            if (photo.decision.source == "user") Box(Modifier.size(8.dp).clip(CircleShape).background(color))
        }
        if (!decided && photo.analysis.status != "done") {
            Text(decisionText(photo.decision.value).lowercase(), style = MaterialTheme.typography.labelSmall, color = Color.White.copy(alpha = 0.7f), modifier = Modifier.align(Alignment.BottomStart).padding(5.dp))
        }
    }
}
