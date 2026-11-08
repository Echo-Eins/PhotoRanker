package org.photoranker.app.ui.status

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.Loading
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.ui.library.jobKind
import org.photoranker.app.util.Format
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.ServerEnv
import org.photoranker.core.api.ServerStatus

/** Экран «Сервер»: очередь заданий, модели, видеокарта, место, хранилище (SERVER.md, раздел 11). */
@Composable
fun StatusScreen(serverId: String, onBack: () -> Unit) {
    val graph = LocalGraph.current
    val server = graph.servers.get(serverId)
    var status by remember { mutableStateOf<ServerStatus?>(null) }
    var env by remember { mutableStateOf<ServerEnv?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var busy by remember { mutableStateOf(false) }

    LaunchedEffect(serverId) {
        val api = server?.let { graph.api(it) } ?: return@LaunchedEffect
        while (isActive) {
            try {
                val s = withContext(Dispatchers.IO) { api.status() }
                val e = env ?: withContext(Dispatchers.IO) { api.env() }
                status = s
                env = e
                error = null
            } catch (e: ApiError) {
                error = e.message
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                error = e.message ?: e.javaClass.simpleName
            }
            delay(5_000) // очередь и видеопамять меняются во время анализа
        }
    }

    Scaffold(topBar = { AppBar(title = stringResource(R.string.status_title), subtitle = server?.name, onBack = onBack) }) { padding ->
        val s = status
        if (server == null) {
            Placeholder(title = stringResource(R.string.library_no_server), modifier = Modifier.padding(padding))
            return@Scaffold
        }
        if (s == null) {
            if (error != null) Placeholder(title = stringResource(R.string.status_failed), text = error, modifier = Modifier.padding(padding))
            else Loading(Modifier.padding(padding))
            return@Scaffold
        }
        Column(
            Modifier.fillMaxSize().padding(padding).verticalScroll(rememberScrollState()).padding(16.dp, 8.dp, 16.dp, 24.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
            Section(stringResource(R.string.status_server)) {
                Line(stringResource(R.string.status_version), s.version)
                Line(stringResource(R.string.status_uptime), Format.duration(s.uptimeS))
                Line(stringResource(R.string.status_address), server.url.removePrefix("https://"))
                Line(stringResource(R.string.status_device), server.deviceName)
            }
            Section(stringResource(R.string.status_jobs)) {
                Line(stringResource(R.string.status_queued), s.jobs.queued.toString())
                if (s.jobs.running.isEmpty()) {
                    Text(stringResource(R.string.status_idle), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                for (j in s.jobs.running) {
                    Text(listOfNotNull(jobKind(j.kind), j.title, if (j.total > 0) "${j.done}/${j.total}" else null, j.message).joinToString(" · "), style = MaterialTheme.typography.bodyMedium)
                    if (j.total > 0) LinearProgressIndicator(progress = { j.done.toFloat() / j.total }, modifier = Modifier.fillMaxWidth()) else LinearProgressIndicator(Modifier.fillMaxWidth())
                }
                for (j in s.jobs.failed.take(5)) {
                    Text("${jobKind(j.kind)}: ${j.error ?: ""}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
            }
            Section(stringResource(R.string.status_models)) {
                Line(stringResource(R.string.status_models_available), if (s.models.available) stringResource(R.string.yes) else stringResource(R.string.no))
                env?.let { e ->
                    Line(stringResource(R.string.status_device_requested), e.models.deviceRequested ?: "—")
                    Line(stringResource(R.string.status_workers), e.workers?.toString() ?: "—")
                    Line(stringResource(R.string.status_vlm), if (e.capabilities.vlm) stringResource(R.string.yes) else stringResource(R.string.no))
                }
                for (w in s.models.warnings) Text(w, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (s.gpu.isNotEmpty()) {
                Section(stringResource(R.string.status_gpu)) {
                    for (g in s.gpu) {
                        Text(g.name, style = MaterialTheme.typography.bodyMedium)
                        val used = g.memoryUsedMb
                        val total = g.memoryTotalMb
                        if (used != null && total != null && total > 0) {
                            LinearProgressIndicator(progress = { used.toFloat() / total }, modifier = Modifier.fillMaxWidth())
                            Line(stringResource(R.string.status_vram), "$used / $total МБ" + (g.utilization?.let { " · $it %" } ?: ""))
                        }
                    }
                }
            }
            Section(stringResource(R.string.status_disk)) {
                val d = s.disk
                if (d.totalBytes > 0) LinearProgressIndicator(progress = { 1f - d.freeBytes.toFloat() / d.totalBytes }, modifier = Modifier.fillMaxWidth())
                Line(stringResource(R.string.status_free), "${Format.bytes(d.freeBytes)} / ${Format.bytes(d.totalBytes)}")
                Line(stringResource(R.string.status_reserve), Format.bytes(d.reserveBytes))
                Line(stringResource(R.string.status_catalog), Format.bytes(s.sizes.catalogBytes))
                Line(stringResource(R.string.status_objects), "${s.uploads.objects} · ${Format.bytes(s.sizes.objectsBytes)}")
                if (s.sizes.partsBytes > 0 || s.uploads.openBatches > 0) {
                    Line(stringResource(R.string.status_parts), "${Format.bytes(s.sizes.partsBytes)} · ${stringResource(R.string.status_open_batches, s.uploads.openBatches)}")
                }
                if (s.uploads.unreadable > 0) Line(stringResource(R.string.status_unreadable), s.uploads.unreadable.toString())
            }
            // журнал решений в кадре и в съёмке (ANDROID.md, раздел 5в) — для разбора и показа
            val dev by graph.dev.on.collectAsState()
            Section(stringResource(R.string.dev_mode)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.dev_mode_text), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
                    Switch(checked = dev, onCheckedChange = { graph.dev.set(it) })
                }
            }
            val scope = androidx.compose.runtime.rememberCoroutineScope()
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextButton(
                    onClick = {
                        busy = true
                        scope.launch(Dispatchers.IO) {
                            runCatching { graph.api(server).bytes(graph.api(server).url("/api/v1/atlas/refresh")) }
                            busy = false
                        }
                    },
                    enabled = !busy,
                ) { Text(stringResource(R.string.status_refresh_atlas)) }
            }
        }
    }
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
        Column(Modifier.padding(16.dp, 12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            content()
        }
    }
}

@Composable
private fun Line(label: String, value: String) {
    Row(Modifier.fillMaxWidth()) {
        Text(label, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
        Text(value, style = MaterialTheme.typography.bodyMedium)
    }
}
