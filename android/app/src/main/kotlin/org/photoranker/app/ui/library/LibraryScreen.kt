package org.photoranker.app.ui.library

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.CloudUpload
import androidx.compose.material.icons.filled.Dns
import androidx.compose.material.icons.filled.Map
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.PushPin
import androidx.compose.material.icons.filled.Insights
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import coil3.compose.AsyncImage
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.data.ImportState
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.util.Format
import org.photoranker.core.api.ShootSummary
import org.photoranker.core.api.Job as ServerJob

/** Библиотека сервера: съёмки с ходом анализа; отсюда — новая съёмка и отправки. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LibraryScreen(
    serverId: String,
    onServers: () -> Unit,
    onNewShoot: () -> Unit,
    onUploads: () -> Unit,
    onOpenShoot: (String) -> Unit,
    onPairAgain: (String) -> Unit,
    onAtlas: (String) -> Unit,
    onStatus: () -> Unit,
) {
    val graph = LocalGraph.current
    val vm: LibraryViewModel = viewModel(key = serverId) { LibraryViewModel(graph, serverId) }
    val state by vm.state.collectAsState()
    val imports by graph.imports.state.collectAsState()
    val active = remember(imports) { imports.count { it.spec.serverId == serverId && (it.state == ImportState.RUNNING || it.state == ImportState.QUEUED) } }
    val snackbar = remember { SnackbarHostState() }
    val server = state.server
    var archive by rememberSaveable(serverId) { mutableStateOf(false) }
    val archivedCount = state.shoots.count { it.archived }
    val showArchive = archive && archivedCount > 0
    val visible = remember(state.shoots, showArchive) {
        state.shoots.filter { it.archived == showArchive }.sortedByDescending { it.pinned }
    }

    LaunchedEffect(state.error) {
        val text = state.error ?: return@LaunchedEffect
        if (!state.unauthorized) {
            snackbar.showSnackbar(text)
            vm.clearError()
        }
    }

    Scaffold(
        topBar = {
            AppBar(
                title = server?.name ?: stringResource(R.string.library_title),
                subtitle = server?.url?.removePrefix("https://")?.let { if (state.connected) it else stringResource(R.string.library_offline, it) },
                actions = {
                    val libraryTitle = stringResource(R.string.atlas_library)
                    IconButton(onClick = { onAtlas(libraryTitle) }, enabled = server != null && !state.unauthorized) {
                        Icon(Icons.Filled.Map, contentDescription = stringResource(R.string.atlas_title))
                    }
                    IconButton(onClick = onUploads) {
                        BadgedBox(badge = { if (active > 0) Badge { Text(active.toString()) } }) {
                            Icon(Icons.Filled.CloudUpload, contentDescription = stringResource(R.string.uploads_title))
                        }
                    }
                    IconButton(onClick = onStatus, enabled = server != null && !state.unauthorized) { Icon(Icons.Filled.Insights, contentDescription = stringResource(R.string.status_title)) }
                    IconButton(onClick = onServers) { Icon(Icons.Filled.Dns, contentDescription = stringResource(R.string.servers_title)) }
                },
            )
        },
        floatingActionButton = {
            if (server != null && !state.unauthorized) {
                ExtendedFloatingActionButton(
                    onClick = onNewShoot,
                    icon = { Icon(Icons.Filled.Add, contentDescription = null) },
                    text = { Text(stringResource(R.string.library_new_shoot)) },
                )
            }
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { padding ->
        when {
            server == null -> Placeholder(
                title = stringResource(R.string.library_no_server),
                action = stringResource(R.string.servers_title),
                onAction = onServers,
                modifier = Modifier.padding(padding),
            )
            state.unauthorized -> Placeholder(
                title = stringResource(R.string.library_unauthorized_title),
                text = stringResource(R.string.library_unauthorized_text),
                action = stringResource(R.string.library_pair_again),
                onAction = { onPairAgain(server.url) },
                modifier = Modifier.padding(padding),
            )
            else -> PullToRefreshBox(
                isRefreshing = state.loading && state.shoots.isNotEmpty(),
                onRefresh = vm::refresh,
                modifier = Modifier.padding(padding).fillMaxSize(),
            ) {
                if (state.shoots.isEmpty()) {
                    if (state.loading) {
                        Box(Modifier.fillMaxSize())
                    } else {
                        Placeholder(
                            title = stringResource(R.string.library_empty_title),
                            text = state.error ?: stringResource(R.string.library_empty_text),
                            action = if (state.error != null) stringResource(R.string.retry) else stringResource(R.string.library_new_shoot),
                            onAction = if (state.error != null) vm::refresh else onNewShoot,
                        )
                    }
                } else {
                    LazyColumn(
                        Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(16.dp, 8.dp, 16.dp, 96.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        if (archivedCount > 0) {
                            item(key = "collections") {
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    FilterChip(selected = !showArchive, onClick = { archive = false },
                                        label = { Text(stringResource(R.string.library_title)) })
                                    FilterChip(selected = showArchive, onClick = { archive = true },
                                        label = { Text(stringResource(R.string.library_archive_count, archivedCount)) })
                                }
                            }
                        }
                        items(visible, key = { it.id }) { s ->
                            ShootCard(
                                modifier = Modifier.animateItem(),
                                shoot = s,
                                job = state.jobOf(s.id),
                                coverUrl = s.cover?.let { graph.api(server).previewUrl(it, 320) },
                                imageLoader = graph.imageLoader(server),
                                onClick = { onOpenShoot(s.id) },
                                onAnalyze = { vm.analyze(s.id) },
                                onPin = { vm.updateLibrary(s.id, pinned = !s.pinned) },
                                onArchive = { vm.updateLibrary(s.id, archived = !s.archived) },
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ShootCard(
    modifier: Modifier,
    shoot: ShootSummary,
    job: ServerJob?,
    coverUrl: String?,
    imageLoader: coil3.ImageLoader,
    onClick: () -> Unit,
    onAnalyze: () -> Unit,
    onPin: () -> Unit,
    onArchive: () -> Unit,
) {
    var menu by remember { mutableStateOf(false) }
    Card(
        modifier.fillMaxWidth().clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    ) {
        Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(72.dp).clip(RoundedCornerShape(10.dp)).background(MaterialTheme.colorScheme.surfaceContainerHighest)) {
                if (coverUrl != null) {
                    AsyncImage(model = coverUrl, imageLoader = imageLoader, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
                }
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    if (shoot.pinned) Icon(Icons.Filled.PushPin, stringResource(R.string.library_pinned),
                        Modifier.size(15.dp), tint = MaterialTheme.colorScheme.primary)
                    Text(shoot.name, style = MaterialTheme.typography.titleMedium, maxLines = 2)
                }
                val when_ = listOfNotNull(shoot.first?.let { Format.date(it) }).joinToString()
                Text(
                    listOf(pluralStringResource(R.plurals.frames, shoot.photos, shoot.photos), when_).filter { it.isNotEmpty() }.joinToString(" · "),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                when {
                    job != null -> {
                        val text = when (job.state) {
                            "queued" -> stringResource(R.string.job_queued, jobKind(job.kind))
                            else -> listOfNotNull(jobKind(job.kind), if (job.total > 0) "${job.done}/${job.total}" else null, job.message).joinToString(" · ")
                        }
                        Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary, maxLines = 2)
                        if (job.total > 0) {
                            LinearProgressIndicator(progress = { job.done.toFloat() / job.total }, modifier = Modifier.fillMaxWidth().padding(top = 4.dp))
                        } else {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth().padding(top = 4.dp))
                        }
                    }
                    shoot.assessment == "stale" -> Text(stringResource(R.string.assessment_stale), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    shoot.assessment == "analysis" || shoot.assessment == "none" && shoot.photos > 0 -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(R.string.assessment_needed), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        TextButton(onClick = onAnalyze, contentPadding = PaddingValues(horizontal = 8.dp)) { Text(stringResource(R.string.analyze)) }
                    }
                    shoot.assessment == "error" -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(R.string.assessment_error), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                        TextButton(onClick = onAnalyze, contentPadding = PaddingValues(horizontal = 8.dp)) { Text(stringResource(R.string.retry)) }
                    }
                    else -> {
                        val parts = ArrayList<String>()
                        if (shoot.picks > 0) parts += stringResource(R.string.picks_n, shoot.picks)
                        if (shoot.rejects > 0) parts += stringResource(R.string.rejects_n, shoot.rejects)
                        if (shoot.errors > 0) parts += stringResource(R.string.errors_n, shoot.errors)
                        if (parts.isNotEmpty()) {
                            Text(parts.joinToString(" · "), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        if (shoot.photos > 0) {
                            val done = shoot.picks + shoot.rejects
                            val progress by animateFloatAsState(
                                (done.toFloat() / shoot.photos).coerceIn(0f, 1f),
                                animationSpec = tween(220), label = "selection",
                            )
                            LinearProgressIndicator(
                                progress = { progress }, modifier = Modifier.fillMaxWidth().padding(top = 5.dp),
                                color = MaterialTheme.colorScheme.tertiary,
                                trackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                            )
                            Text(stringResource(R.string.library_pending, (shoot.photos - done).coerceAtLeast(0)),
                                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
            Box {
                IconButton(onClick = { menu = true }) {
                    Icon(Icons.Filled.MoreVert, stringResource(R.string.library_manage))
                }
                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                    DropdownMenuItem(
                        text = { Text(stringResource(if (shoot.pinned) R.string.library_unpin else R.string.library_pin)) },
                        onClick = { menu = false; onPin() },
                    )
                    DropdownMenuItem(
                        text = { Text(stringResource(if (shoot.archived) R.string.library_restore else R.string.library_archive)) },
                        onClick = { menu = false; onArchive() },
                    )
                }
            }
        }
    }
}

@Composable
fun jobKind(kind: String): String = when (kind) {
    "analyze" -> stringResource(R.string.job_analyze)
    "assess" -> stringResource(R.string.job_assess)
    "groups" -> stringResource(R.string.job_groups)
    "atlas" -> stringResource(R.string.job_atlas)
    "refine" -> stringResource(R.string.job_refine)
    "ingest" -> stringResource(R.string.job_ingest)
    "export" -> stringResource(R.string.job_export)
    else -> kind
}
