package org.photoranker.app.ui.compare

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.SwapHoriz
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.res.stringResource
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
import org.photoranker.app.ui.photo.ZoomableImage
import org.photoranker.app.ui.photo.rememberZoomState
import org.photoranker.app.ui.shoot.ShootViewModel
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.core.manifest.Order
import org.photoranker.core.manifest.Photo
import org.photoranker.core.manifest.rankText

/**
 * Сравнение двух кадров: общий масштаб и сдвиг (щипок двигает оба), «100 %» — пиксель в
 * пиксель по превью 2560, решения для каждого, замена второго кадра соседом по серии.
 */
@Composable
fun CompareScreen(serverId: String, shootId: String, photoA: String, photoB: String, onBack: () -> Unit) {
    val graph = LocalGraph.current
    val vm: ShootViewModel = viewModel(key = "$serverId/$shootId") { ShootViewModel(graph, serverId, shootId) }
    val server = vm.server
    val stateFlow = vm.state
    if (server == null || stateFlow == null) {
        Placeholder(title = stringResource(R.string.library_no_server), action = stringResource(R.string.back), onAction = onBack)
        return
    }
    val state by stateFlow.collectAsState()
    val manifest = state.manifest
    if (manifest == null) {
        Loading(text = stringResource(R.string.shoot_loading))
        return
    }
    var aId by rememberSaveable { mutableStateOf(photoA) }
    var bId by rememberSaveable { mutableStateOf(photoB) }
    val byId = remember(manifest) { manifest.photos.associateBy { it.photoId } }
    val a = byId[aId]
    val b = byId[bId]
    if (a == null || b == null) {
        Placeholder(title = stringResource(R.string.compare_missing), action = stringResource(R.string.back), onAction = onBack)
        return
    }
    val api = remember(server) { graph.api(server) }
    val loader = remember(server) { graph.imageLoader(server) }
    val zoom = rememberZoomState()
    val landscape = LocalConfiguration.current.screenWidthDp > LocalConfiguration.current.screenHeightDp
    // соседи по серии первого кадра — кандидаты на замену второго
    val candidates = remember(manifest, aId) {
        val series = a.series?.id
        val flat = Order.flat(manifest)
        if (series != null) flat.filter { it.series?.id == series && it.photoId != aId } else flat.filter { it.photoId != aId }.take(12)
    }
    var hundred by remember { mutableStateOf(false) }

    Scaffold(
        topBar = {
            AppBar(
                title = stringResource(R.string.compare_title),
                subtitle = "${a.fileName} · ${b.fileName}",
                onBack = onBack,
                actions = {
                    IconButton(onClick = {
                        val t = aId
                        aId = bId
                        bId = t
                    }) { Icon(Icons.Filled.SwapHoriz, contentDescription = stringResource(R.string.compare_swap)) }
                    FilterChip(
                        selected = hundred,
                        onClick = {
                            hundred = !hundred
                            if (hundred) {
                                // пиксель превью 2560 — в пиксель экрана
                                val fitted = zoom.fitted.width
                                val target = if (fitted > 0) (minOf(a.image.width, 2560).toFloat() / fitted).coerceIn(1f, 8f) else 2f
                                zoom.zoomTo(target, androidx.compose.ui.geometry.Offset(zoom.box.width / 2, zoom.box.height / 2))
                            } else {
                                zoom.reset()
                            }
                        },
                        label = { Text("100 %") },
                        modifier = Modifier.padding(end = 8.dp),
                    )
                },
            )
        },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            val pane: @Composable (Photo, Modifier) -> Unit = { p, m ->
                Column(m.background(Color.Black)) {
                    Box(Modifier.weight(1f).fillMaxWidth()) {
                        ZoomableImage(
                            model = api.previewUrl(p.photoId, 2560),
                            imageLoader = loader,
                            imageWidth = p.image.width,
                            imageHeight = p.image.height,
                            regions = emptyList(),
                            showRegions = false,
                            onZoomed = {},
                            state = zoom,
                        )
                    }
                    Row(
                        Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer).padding(10.dp, 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        DecisionBadge(p.decision.value, user = p.decision.source == "user")
                        p.rankText()?.let { Text(it, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant) }
                        Text(p.decision.system?.reason ?: "", style = MaterialTheme.typography.bodySmall, maxLines = 1, modifier = Modifier.weight(1f))
                        Stars(p.decision.user?.rating?.takeIf { it > 0 } ?: 0, size = 12, onRate = { vm.rate(p.photoId, it) })
                    }
                    Row(Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer).padding(10.dp, 0.dp, 10.dp, 6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        val user = p.decision.user?.value
                        for ((value, label) in listOf("best" to R.string.decision_best, "keep" to R.string.decision_keep, "reject" to R.string.decision_reject)) {
                            val c = Decisions.colors.of(value)
                            FilterChip(
                                selected = user == value,
                                onClick = { vm.choose(p.photoId, user, value) },
                                label = { Text(stringResource(label)) },
                                colors = androidx.compose.material3.FilterChipDefaults.filterChipColors(selectedContainerColor = c, selectedLabelColor = Color(0xFF111315)),
                            )
                        }
                    }
                }
            }
            if (landscape) {
                Row(Modifier.weight(1f).fillMaxWidth()) {
                    pane(a, Modifier.weight(1f).fillMaxSize())
                    Spacer(Modifier.width(2.dp))
                    pane(b, Modifier.weight(1f).fillMaxSize())
                }
            } else {
                Column(Modifier.weight(1f).fillMaxWidth()) {
                    pane(a, Modifier.weight(1f).fillMaxWidth())
                    Spacer(Modifier.height(2.dp))
                    pane(b, Modifier.weight(1f).fillMaxWidth())
                }
            }
            if (candidates.isNotEmpty()) {
                Text(stringResource(R.string.compare_pick_second), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(12.dp, 6.dp, 12.dp, 2.dp))
                LazyRow(contentPadding = PaddingValues(horizontal = 10.dp), horizontalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.padding(bottom = 8.dp)) {
                    items(candidates, key = { it.photoId }) { p ->
                        val selected = p.photoId == bId
                        Box(
                            Modifier
                                .height(64.dp)
                                .aspectRatio(1f)
                                .clip(RoundedCornerShape(6.dp))
                                .background(if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainerHigh)
                                .padding(if (selected) 2.dp else 0.dp)
                                .clip(RoundedCornerShape(5.dp))
                                .clickable { bId = p.photoId },
                        ) {
                            AsyncImage(model = api.previewUrl(p.photoId, 128), imageLoader = loader, contentDescription = p.fileName, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
                        }
                    }
                }
            }
        }
    }
}
