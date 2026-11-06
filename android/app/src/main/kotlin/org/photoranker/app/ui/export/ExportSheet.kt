package org.photoranker.app.ui.export

import android.app.Activity
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.TableChart
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.export.Exporter
import org.photoranker.core.export.Obsidian
import org.photoranker.core.manifest.Manifest
import org.photoranker.core.pair.PairedServer

/**
 * Лист «Экспорт» съёмки: поделиться кадрами, альбом в галерее, брак в корзину, таблица CSV,
 * заметка Obsidian. Долгие действия — с ходом и отменой; итог — строкой снизу.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ExportSheet(server: PairedServer, shootId: String, manifest: Manifest, onMessage: (String) -> Unit, onDismiss: () -> Unit) {
    val graph = LocalGraph.current
    val context = LocalContext.current
    val exporter = remember { Exporter(context.applicationContext, graph) }
    val scope = rememberCoroutineScope()
    var which by remember { mutableStateOf(Exporter.Which.BEST) }
    var attach by remember { mutableStateOf(Obsidian.Attach.PICKS) }
    var job by remember { mutableStateOf<Job?>(null) }
    var progress by remember { mutableStateOf<Triple<Int, Int, String>?>(null) }
    var progressTitle by remember { mutableStateOf("") }
    val best = remember(manifest) { Exporter.Which.BEST.of(manifest).size }
    val picks = remember(manifest) { Exporter.Which.PICKS.of(manifest).size }
    val localRejects = remember(manifest) { exporter.localRejects(server, shootId, manifest) }
    val doneText = stringResource(R.string.export_done)
    val savedText = stringResource(R.string.export_album_saved)
    val csvText = stringResource(R.string.export_csv_saved)
    val obsidianText = stringResource(R.string.export_obsidian_done)
    val trashText = stringResource(R.string.export_trashed)
    val nothingText = stringResource(R.string.export_nothing)

    val trashLauncher = rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { result ->
        onMessage(if (result.resultCode == Activity.RESULT_OK) trashText else nothingText)
        onDismiss()
    }
    val treeLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        runCatching { context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION) }
        progressTitle = obsidianText
        job = scope.launch {
            try {
                val n = exporter.obsidian(server, manifest, uri, attach) { d, t, text -> progress = Triple(d, t, text) }
                onMessage("$obsidianText: $n")
                onDismiss()
            } catch (e: Exception) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                onMessage(Exporter.mapError(e))
            } finally {
                progress = null
            }
        }
    }

    fun run(title: String, block: suspend () -> String?) {
        progressTitle = title
        job = scope.launch {
            try {
                val text = block()
                if (text != null) onMessage(text)
                onDismiss()
            } catch (e: Exception) {
                if (e is kotlinx.coroutines.CancellationException) throw e
                onMessage(Exporter.mapError(e))
            } finally {
                progress = null
            }
        }
    }

    ModalBottomSheet(onDismissRequest = { if (job?.isActive != true) onDismiss() }) {
        Column(Modifier.padding(bottom = 24.dp)) {
            Text(stringResource(R.string.export_title), style = MaterialTheme.typography.titleLarge, modifier = Modifier.padding(20.dp, 0.dp, 20.dp, 8.dp))
            Row(Modifier.padding(horizontal = 20.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(selected = which == Exporter.Which.BEST, onClick = { which = Exporter.Which.BEST }, label = { Text(stringResource(R.string.export_which_best, best)) })
                FilterChip(selected = which == Exporter.Which.PICKS, onClick = { which = Exporter.Which.PICKS }, label = { Text(stringResource(R.string.export_which_picks, picks)) })
            }
            val count = which.of(manifest).size
            ListItem(
                headlineContent = { Text(stringResource(R.string.export_share)) },
                supportingContent = { Text(stringResource(R.string.export_share_text)) },
                leadingContent = { Icon(Icons.Filled.Share, contentDescription = null) },
                modifier = Modifier.clickableIf(count > 0) {
                    run(doneText) {
                        val intent = exporter.share(server, shootId, which.of(manifest)) { d, t, text -> progress = Triple(d, t, text) }
                        withContext(Dispatchers.Main) { context.startActivity(Intent.createChooser(intent, null)) }
                        null
                    }
                },
            )
            ListItem(
                headlineContent = { Text(stringResource(R.string.export_album)) },
                supportingContent = { Text(stringResource(R.string.export_album_text, Obsidian.safeName(manifest.shoot.name))) },
                leadingContent = { Icon(Icons.Filled.PhotoLibrary, contentDescription = null) },
                modifier = Modifier.clickableIf(count > 0) {
                    run(savedText) {
                        val n = exporter.saveAlbum(server, shootId, manifest.shoot.name, which.of(manifest)) { d, t, text -> progress = Triple(d, t, text) }
                        "$savedText: $n"
                    }
                },
            )
            ListItem(
                headlineContent = { Text(stringResource(R.string.export_trash)) },
                supportingContent = {
                    Text(
                        if (android.os.Build.VERSION.SDK_INT < 30) stringResource(R.string.export_trash_old)
                        else if (localRejects == 0) stringResource(R.string.export_trash_none)
                        else pluralStringResource(R.plurals.frames, localRejects, localRejects) + " · " + stringResource(R.string.export_trash_text),
                    )
                },
                leadingContent = { Icon(Icons.Filled.DeleteOutline, contentDescription = null) },
                modifier = Modifier.clickableIf(localRejects > 0 && android.os.Build.VERSION.SDK_INT >= 30) {
                    exporter.trashRequest(server, shootId, manifest)?.let { (sender, _) -> trashLauncher.launch(IntentSenderRequest.Builder(sender).build()) }
                },
            )
            ListItem(
                headlineContent = { Text(stringResource(R.string.export_csv)) },
                supportingContent = { Text(stringResource(R.string.export_csv_text)) },
                leadingContent = { Icon(Icons.Filled.TableChart, contentDescription = null) },
                modifier = Modifier.clickableIf(true) {
                    run(csvText) {
                        val (_, intent) = exporter.saveCsv(server, shootId, manifest.shoot.name)
                        withContext(Dispatchers.Main) { context.startActivity(Intent.createChooser(intent, null)) }
                        csvText
                    }
                },
            )
            ListItem(
                headlineContent = { Text(stringResource(R.string.export_obsidian)) },
                supportingContent = { Text(stringResource(R.string.export_obsidian_text)) },
                leadingContent = { Icon(Icons.Outlined.Description, contentDescription = null) },
                modifier = Modifier.clickableIf(true) { treeLauncher.launch(null) },
            )
            Row(Modifier.padding(horizontal = 20.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(selected = attach == Obsidian.Attach.PICKS, onClick = { attach = Obsidian.Attach.PICKS }, label = { Text(stringResource(R.string.export_attach_picks)) })
                FilterChip(selected = attach == Obsidian.Attach.ALL, onClick = { attach = Obsidian.Attach.ALL }, label = { Text(stringResource(R.string.export_attach_all)) })
                FilterChip(selected = attach == Obsidian.Attach.NONE, onClick = { attach = Obsidian.Attach.NONE }, label = { Text(stringResource(R.string.export_attach_none)) })
            }
        }
    }

    progress?.let { (d, t, text) ->
        AlertDialog(
            onDismissRequest = {},
            title = { Text(progressTitle) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (t > 0) LinearProgressIndicator(progress = { d.toFloat() / t }, modifier = Modifier.fillMaxWidth()) else LinearProgressIndicator(Modifier.fillMaxWidth())
                    Text(if (t > 0) "$d / $t · $text" else text, style = MaterialTheme.typography.bodySmall)
                }
            },
            confirmButton = { TextButton(onClick = { job?.cancel(); progress = null }) { Text(stringResource(R.string.cancel)) } },
        )
    }
}

private fun Modifier.clickableIf(enabled: Boolean, onClick: () -> Unit): Modifier =
    if (enabled) this.clickable(onClick = onClick) else this.alpha(0.45f)
