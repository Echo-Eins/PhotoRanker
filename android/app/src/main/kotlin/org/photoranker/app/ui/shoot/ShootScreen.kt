package org.photoranker.app.ui.shoot

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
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
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.DecisionBadge
import org.photoranker.app.ui.components.Loading
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.ui.components.Stars
import org.photoranker.app.ui.components.decisionText
import org.photoranker.app.ui.library.jobKind
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.app.util.Format
import org.photoranker.core.manifest.Filter
import org.photoranker.core.manifest.Order
import org.photoranker.core.manifest.Photo
import org.photoranker.core.manifest.SeriesBlock
import org.photoranker.core.manifest.rankText

/** Сетка съёмки по сериям: лучший первым, решение — цветом и подписью, фильтры по итогу. */
@Composable
fun ShootScreen(
    serverId: String,
    shootId: String,
    onOpenPhoto: (String, String) -> Unit,
    onAddPhotos: () -> Unit,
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
    val snackbar = remember { SnackbarHostState() }
    val manifest = state.manifest
    val counts = remember(manifest) { manifest?.let { Order.counts(it) } ?: emptyMap() }
    val blocks = remember(manifest, filter) { manifest?.let { Order.blocks(it, filter) } ?: emptyList() }

    LaunchedEffect(state.error) {
        val text = state.error ?: return@LaunchedEffect
        if (!state.unauthorized) {
            snackbar.showSnackbar(text)
            vm.repo?.clearError()
        }
    }

    Scaffold(
        topBar = {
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
                    IconButton(onClick = { vm.repo?.refresh(full = true) }) { Icon(Icons.Filled.Refresh, contentDescription = stringResource(R.string.refresh)) }
                    IconButton(onClick = onAddPhotos) { Icon(Icons.Filled.AddPhotoAlternate, contentDescription = stringResource(R.string.shoot_add_photos)) }
                },
            )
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
            FilterRow(filter, counts, manifest.photos.size, onSelect = vm::setFilter)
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
                for (block in blocks) {
                    if (block.seriesId != null) {
                        item(key = "h-" + block.seriesId, span = { GridItemSpan(maxLineSpan) }) { SeriesHeader(block) }
                    }
                    for (p in block.photos) {
                        item(key = p.photoId) {
                            Tile(
                                photo = p,
                                url = api.previewUrl(p.photoId, 320),
                                loader = loader,
                                onClick = { onOpenPhoto(p.photoId, filter.name) },
                            )
                        }
                    }
                }
            }
        }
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
private fun SeriesHeader(block: SeriesBlock) {
    Row(Modifier.fillMaxWidth().padding(10.dp, 10.dp, 10.dp, 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(
            block.name ?: (Format.clock(block.time) + " · " + pluralStringResource(R.plurals.frames, block.size, block.size)),
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (block.contested) {
            Spacer(Modifier.width(8.dp))
            Text(stringResource(R.string.series_contested), style = MaterialTheme.typography.labelMedium, color = Decisions.colors.review)
        }
    }
}

@Composable
private fun Tile(photo: Photo, url: String, loader: coil3.ImageLoader, onClick: () -> Unit) {
    val decided = photo.decision.system != null || photo.decision.user?.value != null
    val color = Decisions.colors.of(photo.decision.value)
    Box(
        Modifier.aspectRatio(1f).clip(RoundedCornerShape(4.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh).clickable(onClick = onClick),
    ) {
        AsyncImage(model = url, imageLoader = loader, contentDescription = photo.fileName, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
        if (photo.decision.value == "reject" || photo.decision.value == "duplicate") {
            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.35f)))
        }
        if (decided) {
            Row(Modifier.align(Alignment.BottomStart).padding(4.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                DecisionBadge(photo.decision.value, compact = true, user = photo.decision.source == "user")
                photo.rankText()?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = Color.White, fontWeight = FontWeight.Medium) }
            }
        }
        if (photo.decision.rating > 0) {
            Stars(photo.decision.rating, size = 9, modifier = Modifier.align(Alignment.TopStart).padding(4.dp))
        }
        if (photo.decision.source == "user") {
            Box(Modifier.align(Alignment.TopEnd).padding(5.dp).size(8.dp).clip(CircleShape).background(color))
        }
        if (!decided && photo.analysis.status != "done") {
            Text(decisionText(photo.decision.value).lowercase(), style = MaterialTheme.typography.labelSmall, color = Color.White.copy(alpha = 0.7f), modifier = Modifier.align(Alignment.BottomStart).padding(5.dp))
        }
    }
}
