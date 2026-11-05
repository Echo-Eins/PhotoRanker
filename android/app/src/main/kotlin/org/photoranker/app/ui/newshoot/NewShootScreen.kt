package org.photoranker.app.ui.newshoot

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DatePicker
import androidx.compose.material3.DatePickerDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberDatePickerState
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
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import coil3.compose.AsyncImage
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.util.Format
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle

/** Новая съёмка: что отправить (альбомы и даты галереи или папка) и как назвать. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NewShootScreen(serverId: String, addToShootId: String?, onStarted: () -> Unit, onBack: () -> Unit) {
    val graph = LocalGraph.current
    val vm: NewShootViewModel = viewModel(key = "$serverId/$addToShootId") { NewShootViewModel(graph, serverId, addToShootId) }
    val state by vm.state.collectAsState()
    val context = LocalContext.current
    val resolver = context.contentResolver

    val permission = if (Build.VERSION.SDK_INT >= 33) Manifest.permission.READ_MEDIA_IMAGES else Manifest.permission.READ_EXTERNAL_STORAGE
    val requestPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        if (result.values.any { it }) vm.permissionGranted(resolver)
    }
    val pickTree = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) vm.pickTree(resolver, uri)
    }
    LaunchedEffect(Unit) {
        if (ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED) {
            vm.permissionGranted(resolver)
        } else {
            val wanted = if (Build.VERSION.SDK_INT >= 34) arrayOf(permission, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) else arrayOf(permission)
            requestPermission.launch(wanted)
        }
    }
    LaunchedEffect(state.started) { if (state.started) onStarted() }

    var pickFrom by remember { mutableStateOf(false) }
    var pickTo by remember { mutableStateOf(false) }

    Scaffold(
        topBar = { AppBar(title = if (addToShootId != null) stringResource(R.string.newshoot_add_title) else stringResource(R.string.newshoot_title), onBack = onBack) },
        bottomBar = {
            Surface(color = MaterialTheme.colorScheme.surfaceContainer, tonalElevation = 2.dp) {
                Column(Modifier.padding(16.dp, 12.dp, 16.dp, 16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (addToShootId == null) {
                        OutlinedTextField(
                            value = state.name,
                            onValueChange = vm::setName,
                            label = { Text(stringResource(R.string.newshoot_name)) },
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(
                                if (state.counting) stringResource(R.string.newshoot_counting)
                                else pluralStringResource(R.plurals.frames, state.items.size, state.items.size) + " · " + Format.bytes(state.bytes),
                                style = MaterialTheme.typography.titleSmall,
                            )
                            Text(stringResource(R.string.newshoot_dedupe_hint), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        Spacer(Modifier.width(12.dp))
                        Button(onClick = vm::submit, enabled = state.items.isNotEmpty() && !state.counting && (addToShootId != null || state.name.isNotBlank())) {
                            Text(stringResource(R.string.newshoot_send))
                        }
                    }
                }
            }
        },
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(16.dp, 8.dp)) {
                SegmentedButton(
                    selected = state.mode == SourceMode.GALLERY,
                    onClick = { vm.setMode(SourceMode.GALLERY); vm.loadAlbums(resolver) },
                    shape = SegmentedButtonDefaults.itemShape(0, 2),
                ) { Text(stringResource(R.string.newshoot_gallery)) }
                SegmentedButton(
                    selected = state.mode == SourceMode.FOLDER,
                    onClick = { vm.setMode(SourceMode.FOLDER) },
                    shape = SegmentedButtonDefaults.itemShape(1, 2),
                ) { Text(stringResource(R.string.newshoot_folder)) }
            }
            when (state.mode) {
                SourceMode.GALLERY -> {
                    if (!state.permitted) {
                        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(stringResource(R.string.newshoot_permission_text), style = MaterialTheme.typography.bodyMedium)
                            OutlinedButton(onClick = { requestPermission.launch(arrayOf(permission)) }) { Text(stringResource(R.string.newshoot_permission_button)) }
                        }
                    } else {
                        Row(Modifier.padding(16.dp, 4.dp), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                            Text(stringResource(R.string.newshoot_dates), style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            OutlinedButton(onClick = { pickFrom = true }, contentPadding = PaddingValues(horizontal = 12.dp)) {
                                Text(state.from?.format(DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM)) ?: stringResource(R.string.newshoot_from))
                            }
                            OutlinedButton(onClick = { pickTo = true }, contentPadding = PaddingValues(horizontal = 12.dp)) {
                                Text(state.to?.format(DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM)) ?: stringResource(R.string.newshoot_to))
                            }
                            if (state.from != null || state.to != null) {
                                TextButton(onClick = { vm.setRange(resolver, null, null) }) { Text(stringResource(R.string.newshoot_all_dates)) }
                            }
                        }
                        if (!state.albumsLoaded) {
                            LinearProgressIndicator(Modifier.fillMaxWidth().padding(16.dp))
                        } else if (state.albums.isEmpty()) {
                            Text(stringResource(R.string.newshoot_no_albums), modifier = Modifier.padding(16.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        LazyColumn(Modifier.weight(1f), contentPadding = PaddingValues(bottom = 16.dp)) {
                            items(state.albums, key = { it.bucketId }) { a ->
                                val checked = a.bucketId in state.selected
                                Row(
                                    Modifier.fillMaxWidth().clickable { vm.toggleAlbum(resolver, a.bucketId) }.padding(16.dp, 6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    AsyncImage(
                                        model = a.cover,
                                        contentDescription = null,
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.size(52.dp).clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh),
                                    )
                                    Spacer(Modifier.width(12.dp))
                                    Column(Modifier.weight(1f)) {
                                        Text(a.name, style = MaterialTheme.typography.titleSmall)
                                        Text(
                                            pluralStringResource(R.plurals.frames, a.count, a.count) + " · " + Format.bytes(a.bytes),
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    Checkbox(checked = checked, onCheckedChange = { vm.toggleAlbum(resolver, a.bucketId) })
                                }
                            }
                        }
                    }
                }
                SourceMode.FOLDER -> {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text(stringResource(R.string.newshoot_folder_text), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        OutlinedButton(onClick = { pickTree.launch(null) }) {
                            Icon(Icons.Filled.FolderOpen, contentDescription = null)
                            Spacer(Modifier.width(8.dp))
                            Text(state.treeName?.let { stringResource(R.string.newshoot_folder_chosen, it) } ?: stringResource(R.string.newshoot_choose_folder))
                        }
                        if (state.counting) LinearProgressIndicator(Modifier.fillMaxWidth())
                        state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    }
                    Box(Modifier.weight(1f))
                }
            }
        }
    }

    if (pickFrom || pickTo) {
        val initial = (if (pickFrom) state.from else state.to)?.atStartOfDay(ZoneOffset.UTC)?.toInstant()?.toEpochMilli()
        val pickerState = rememberDatePickerState(initialSelectedDateMillis = initial)
        DatePickerDialog(
            onDismissRequest = { pickFrom = false; pickTo = false },
            confirmButton = {
                TextButton(onClick = {
                    val date = pickerState.selectedDateMillis?.let { Instant.ofEpochMilli(it).atZone(ZoneOffset.UTC).toLocalDate() }
                    if (pickFrom) vm.setRange(resolver, date, state.to) else vm.setRange(resolver, state.from, date)
                    pickFrom = false
                    pickTo = false
                }) { Text(stringResource(R.string.ok)) }
            },
            dismissButton = { TextButton(onClick = { pickFrom = false; pickTo = false }) { Text(stringResource(R.string.cancel)) } },
        ) { DatePicker(state = pickerState) }
    }
}

@Suppress("unused")
private fun LocalDate.epochDayMs(): Long = atStartOfDay(ZoneOffset.UTC).toInstant().toEpochMilli()
