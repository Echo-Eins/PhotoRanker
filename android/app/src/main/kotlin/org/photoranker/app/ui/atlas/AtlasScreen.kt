package org.photoranker.app.ui.atlas

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ViewInAr
import androidx.compose.material.icons.outlined.OpenInFull
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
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
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.core.atlas.AtlasModel
import org.photoranker.core.atlas.GraphLayout

/**
 * Атлас: карта кластеров (узлы — группы раскладки, кадры — диском или блоком), вход в группу —
 * вид группы по порядку, из него — башня. Выбранный кадр — панель внизу с решениями.
 */
@Composable
fun AtlasScreen(
    serverId: String,
    scope: String,
    title: String,
    onOpenPhoto: (shootId: String, photoId: String) -> Unit,
    onTower: (scope: String, hub: Int, order: String) -> Unit,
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
    val camera = remember(scope) { MapCamera() }
    val snackbar = remember { SnackbarHostState() }
    val colors = Decisions.colors
    var hubHint by remember { mutableStateOf(-1) }

    LaunchedEffect(state.error) {
        val e = state.error ?: return@LaunchedEffect
        snackbar.showSnackbar(e)
        vm.clearError()
    }

    Scaffold(
        topBar = {
            AppBar(
                title = if (state.focus != null) state.focusName else title,
                subtitle = state.model?.let { m -> stringResource(R.string.atlas_frames, m.n) + if (!m.snapshot.exact) " · " + stringResource(R.string.atlas_inexact) else "" },
                onBack = { if (state.focus != null) vm.leave() else onBack() },
                actions = {
                    if (state.focus != null) {
                        IconButton(onClick = { onTower(scope, state.focus!!, state.order) }) {
                            Icon(Icons.Filled.ViewInAr, contentDescription = stringResource(R.string.atlas_tower))
                        }
                    }
                    IconButton(onClick = { state.layout?.let { camera.fit(it.bounds) } }) {
                        Icon(Icons.Outlined.OpenInFull, contentDescription = stringResource(R.string.atlas_fit))
                    }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            val model = state.model
            val layout = state.layout
            if (model == null) {
                if (state.error != null && !state.loading) Placeholder(title = stringResource(R.string.atlas_failed), text = state.error, action = stringResource(R.string.retry), onAction = vm::load)
                else Loading(text = stringResource(R.string.atlas_loading))
                return@Column
            }
            if (model.n == 0) {
                Placeholder(title = stringResource(R.string.atlas_empty))
                return@Column
            }
            // раскладки или порядки
            Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(12.dp, 6.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (state.focus == null) {
                    for (l in state.available) {
                        val label = when (l.name) {
                            "similarity" -> stringResource(R.string.layout_similarity)
                            "time" -> stringResource(R.string.layout_time)
                            "people" -> stringResource(R.string.layout_people)
                            "places" -> stringResource(R.string.layout_places)
                            "quality" -> stringResource(R.string.layout_quality)
                            else -> l.name
                        }
                        FilterChip(selected = state.mode == l.name, onClick = { if (l.available) vm.setMode(l.name) }, enabled = l.available, label = { Text(label) })
                    }
                } else {
                    // башня — первой и с подписью: значок в шапке легко не заметить
                    androidx.compose.material3.AssistChip(
                        onClick = { onTower(scope, state.focus!!, state.order) },
                        label = { Text(stringResource(R.string.atlas_tower)) },
                        leadingIcon = { Icon(Icons.Filled.ViewInAr, contentDescription = null, Modifier.size(18.dp)) },
                    )
                    for ((key, name) in GraphLayout.ORDERS) {
                        if (key == "similar" && model.sim == null) continue
                        FilterChip(selected = state.order == key, onClick = { vm.setOrder(key) }, label = { Text(name) })
                    }
                }
            }
            if (state.layoutBusy) LinearProgressIndicator(Modifier.fillMaxWidth())
            Box(Modifier.weight(1f).fillMaxWidth().background(MaterialTheme.colorScheme.background)) {
                if (layout != null) {
                    AtlasCanvas(
                        vm = vm,
                        model = model,
                        layout = layout,
                        camera = camera,
                        colors = colors,
                        selected = state.selected,
                        onTapFrame = { vm.select(if (state.selected == it) -1 else it); hubHint = -1 },
                        onTapHub = { k ->
                            // перелёт к узлу и кнопка входа
                            val h = layout.hubs[k]
                            camera.cx = h.x.toFloat()
                            camera.cy = h.y.toFloat()
                            camera.scale = (minOf(camera.viewW, camera.viewH) / (h.r.toFloat() * 2 + 4)).coerceIn(2f, 160f)
                            hubHint = if (state.focus == null) k else -1
                        },
                        onEnterHub = { k -> if (state.focus == null) { hubHint = -1; vm.enter(k) } },
                    )
                }
                val hint = layout?.hubs?.getOrNull(hubHint)
                if (state.focus == null && hint != null) {
                    androidx.compose.material3.AssistChip(
                        onClick = { hubHint = -1; vm.enter(hubHint.let { layout.hubs.indexOf(hint) }) },
                        label = { Text(stringResource(R.string.atlas_enter, hint.name)) },
                        modifier = Modifier.align(Alignment.TopStart).padding(8.dp),
                    )
                } else if (state.focus == null && layout != null && layout.hubs.size > 1) {
                    Text(
                        stringResource(R.string.atlas_hint),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.align(Alignment.TopEnd).padding(8.dp),
                    )
                }
            }
            val sel = state.selected
            if (sel in 0 until model.n) SelectedPanel(vm, model, sel, onOpenPhoto = onOpenPhoto, onClose = { vm.select(-1) })
        }
    }
}

@Composable
fun SelectedPanel(vm: AtlasViewModel, model: AtlasModel, i: Int, onOpenPhoto: (String, String) -> Unit, onClose: () -> Unit) {
    val id = model.ids[i]
    val decision = model.decisionName(i)
    val shootId = vm.shootIdOf(i)
    val hub = model.photoGroups[i].map { model.groups.getOrNull(it) }.firstOrNull { it != null && it.kind == "series" }
    Row(
        Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer).padding(12.dp, 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            Modifier.size(72.dp).clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh)
                .clickable(enabled = shootId != null) { shootId?.let { onOpenPhoto(it, id) } },
        ) {
            AsyncImage(model = vm.api.previewUrl(id, 320), imageLoader = vm.loader, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                DecisionBadge(decision)
                if (model.rating[i] > 0) Text("★ ${model.rating[i]}", style = MaterialTheme.typography.labelMedium, color = Decisions.colors.star)
                hub?.let { Text(it.name, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1) }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                for ((value, label) in listOf("best" to R.string.decision_best, "keep" to R.string.decision_keep, "reject" to R.string.decision_reject)) {
                    val c = Decisions.colors.of(value)
                    FilterChip(
                        selected = decision == value,
                        enabled = shootId != null,
                        onClick = { vm.decide(i, value, clear = false, rating = null) },
                        label = { Text(stringResource(label)) },
                        colors = androidx.compose.material3.FilterChipDefaults.filterChipColors(selectedContainerColor = c, selectedLabelColor = androidx.compose.ui.graphics.Color(0xFF111315)),
                    )
                }
            }
            if (shootId != null) {
                TextButton(onClick = { onOpenPhoto(shootId, id) }, contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)) { Text(stringResource(R.string.atlas_open_photo)) }
            }
        }
        IconButton(onClick = onClose) { Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.cancel)) }
    }
    Spacer(Modifier.height(0.dp))
}
