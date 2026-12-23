package org.photoranker.app.ui.uploads

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.data.ImportRecord
import org.photoranker.app.data.ImportState
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.util.Format
import org.photoranker.core.upload.Phase
import org.photoranker.core.upload.Progress

/** Отправки на этот сервер: ход текущей, очередь, итоги прошлых. */
@Composable
fun UploadsScreen(serverId: String, onOpenShoot: (String) -> Unit, onBack: () -> Unit) {
    val graph = LocalGraph.current
    val imports by graph.imports.state.collectAsState()
    val progress by graph.uploads.progress.collectAsState()
    val mine = imports.filter { it.spec.serverId == serverId }

    Scaffold(topBar = { AppBar(title = stringResource(R.string.uploads_title), onBack = onBack) }) { padding ->
        if (mine.isEmpty()) {
            Placeholder(title = stringResource(R.string.uploads_empty), modifier = Modifier.padding(padding))
            return@Scaffold
        }
        LazyColumn(
            Modifier.fillMaxSize().padding(padding),
            contentPadding = PaddingValues(16.dp, 8.dp, 16.dp, 24.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            items(mine, key = { it.id }) { r ->
                ImportCard(
                    record = r,
                    progress = progress[r.id],
                    paused = graph.uploads.isPaused(r.id),
                    onPause = { graph.uploads.pause(r.id) },
                    onResume = { graph.uploads.resume(r.id) },
                    onCancel = { graph.uploads.cancel(r.id) },
                    onRemove = { graph.imports.remove(r.id) },
                    onOpen = { r.shootId?.let(onOpenShoot) },
                )
            }
        }
    }
}

@Composable
private fun ImportCard(
    record: ImportRecord,
    progress: Progress?,
    paused: Boolean,
    onPause: () -> Unit,
    onResume: () -> Unit,
    onCancel: () -> Unit,
    onRemove: () -> Unit,
    onOpen: () -> Unit,
) {
    val context = LocalContext.current
    var showErrors by remember { mutableStateOf(false) }
    Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
        Column(Modifier.padding(16.dp, 14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(record.spec.shootName, style = MaterialTheme.typography.titleMedium)
            Text(
                record.spec.sourceLabel + " · " + pluralStringResource(R.plurals.frames, record.spec.items.size, record.spec.items.size) + " · " + Format.bytes(record.spec.bytes),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            when (record.state) {
                ImportState.QUEUED -> Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.upload_queued), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                    TextButton(onClick = onResume) { Text(stringResource(R.string.resume)) }
                    TextButton(onClick = onCancel) { Text(stringResource(R.string.cancel)) }
                }
                ImportState.RUNNING -> {
                    val p = progress ?: Progress()
                    val line = when (p.phase) {
                        Phase.HASHING -> stringResource(R.string.upload_hashing, p.hashed, p.files)
                        Phase.PAUSED -> p.message ?: stringResource(R.string.upload_paused)
                        Phase.WAITING -> p.message ?: stringResource(R.string.upload_waiting)
                        else -> buildString {
                            append(Format.bytes(p.bytesSent)).append(" / ").append(Format.bytes(p.bytesTotal - p.bytesPresent))
                            if (p.speed > 0) append(" · ").append(Format.speed(p.speed))
                            Format.eta(context, p.etaSeconds)?.let { append(" · ").append(it) }
                        }
                    }
                    if (p.bytesTotal > 0) {
                        LinearProgressIndicator(progress = { p.fraction }, modifier = Modifier.fillMaxWidth())
                    } else {
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                    }
                    Text(line, style = MaterialTheme.typography.bodyMedium)
                    if (p.present > 0) {
                        Text(stringResource(R.string.upload_present, p.present), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        if (paused || p.phase == Phase.PAUSED) {
                            TextButton(onClick = onResume) { Text(stringResource(R.string.resume)) }
                        } else {
                            TextButton(onClick = onPause) { Text(stringResource(R.string.pause)) }
                        }
                        TextButton(onClick = onCancel) { Text(stringResource(R.string.cancel)) }
                    }
                }
                ImportState.DONE -> {
                    val rep = record.report
                    Text(
                        if (rep != null) stringResource(R.string.upload_done_text, rep.frames, rep.errors.size) else stringResource(R.string.upload_done),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    if (rep != null && rep.presentBefore > 0) {
                        Text(stringResource(R.string.upload_present, rep.presentBefore), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    Row {
                        if (record.shootId != null) TextButton(onClick = onOpen) { Text(stringResource(R.string.open_shoot)) }
                        if (rep != null && rep.errors.isNotEmpty()) TextButton(onClick = { showErrors = !showErrors }) { Text(stringResource(R.string.errors_n, rep.errors.size)) }
                        Spacer(Modifier.width(4.dp))
                        TextButton(onClick = onRemove) { Text(stringResource(R.string.hide)) }
                    }
                }
                ImportState.CANCELLED, ImportState.FAILED -> {
                    Text(
                        if (record.state == ImportState.CANCELLED) stringResource(R.string.upload_cancelled) else (record.message ?: stringResource(R.string.upload_failed)),
                        style = MaterialTheme.typography.bodyMedium,
                        color = if (record.state == ImportState.FAILED) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface,
                    )
                    Row {
                        if (record.shootId != null) TextButton(onClick = onOpen) { Text(stringResource(R.string.open_shoot)) }
                        TextButton(onClick = onRemove) { Text(stringResource(R.string.hide)) }
                    }
                }
            }
            if (showErrors) {
                record.report?.errors?.take(50)?.forEach { e ->
                    Text("${e.clientPath}: ${e.message}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
            }
        }
    }
}
