package org.photoranker.app.ui.pair

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.QrCodeScanner
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.FingerprintText

/**
 * Сопряжение (SERVER.md, раздел 10): QR с экрана сервера — адрес, код и отпечаток, ничего
 * вводить не надо; вручную — адрес и код, а отпечаток сертификата показывается словами для
 * сверки с экраном сервера и прикалывается только после согласия.
 */
@Composable
fun PairScreen(link: String?, presetUrl: String?, onPaired: (String) -> Unit, onBack: () -> Unit) {
    val graph = LocalGraph.current
    val vm: PairViewModel = viewModel { PairViewModel(graph) }
    val state by vm.state.collectAsState()
    val context = LocalContext.current

    LaunchedEffect(link) { if (link != null) vm.useLink(link) }
    LaunchedEffect(presetUrl) { if (presetUrl != null) vm.setUrl(presetUrl) }
    LaunchedEffect(state.pairedId) { state.pairedId?.let(onPaired) }

    var scanning by remember { mutableStateOf(false) }
    val cameraDenied = stringResource(R.string.pair_camera_denied)
    val cameraPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) scanning = true else vm.setError(cameraDenied)
    }

    Scaffold(topBar = { AppBar(title = stringResource(R.string.pair_title), onBack = onBack) }) { padding ->
        Column(
            Modifier.fillMaxSize().padding(padding).verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            if (scanning) {
                Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        QrScanner(
                            modifier = Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(12.dp)),
                            onLink = { text ->
                                scanning = false
                                vm.useLink(text)
                            },
                        )
                        Text(stringResource(R.string.pair_scan_hint), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        TextButton(onClick = { scanning = false }) { Text(stringResource(R.string.cancel)) }
                    }
                }
            } else {
                OutlinedButton(
                    onClick = {
                        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                            scanning = true
                        } else {
                            cameraPermission.launch(Manifest.permission.CAMERA)
                        }
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(Icons.Filled.QrCodeScanner, contentDescription = null)
                    Spacer(Modifier.padding(4.dp))
                    Text(stringResource(R.string.pair_scan))
                }
            }

            Text(stringResource(R.string.pair_manual), style = MaterialTheme.typography.titleMedium)
            OutlinedTextField(
                value = state.url,
                onValueChange = vm::setUrl,
                label = { Text(stringResource(R.string.pair_address)) },
                placeholder = { Text("192.168.1.10:8767") },
                singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                modifier = Modifier.fillMaxWidth(),
                enabled = !state.busy,
            )
            OutlinedTextField(
                value = state.code,
                onValueChange = vm::setCode,
                label = { Text(stringResource(R.string.pair_code)) },
                placeholder = { Text("6 цифр") },
                singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword),
                modifier = Modifier.fillMaxWidth(),
                enabled = !state.busy,
            )
            OutlinedTextField(
                value = state.deviceName,
                onValueChange = vm::setDeviceName,
                label = { Text(stringResource(R.string.pair_device_name)) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
                enabled = !state.busy,
            )

            val probe = state.probe
            if (probe != null && state.fingerprint == null) {
                // отпечаток не подтверждён QR или mDNS — сверить глазами
                Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerHigh)) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text(stringResource(R.string.pair_confirm_title, probe.name), style = MaterialTheme.typography.titleMedium)
                        Text(stringResource(R.string.pair_confirm_text), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        FingerprintText(probe.fingerprint)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(onClick = vm::confirmFingerprint, enabled = !state.busy) { Text(stringResource(R.string.pair_confirm_yes)) }
                            TextButton(onClick = vm::rejectFingerprint) { Text(stringResource(R.string.pair_confirm_no)) }
                        }
                    }
                }
            }

            state.error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium) }

            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Button(onClick = vm::connect, enabled = !state.busy && state.canConnect, modifier = Modifier.weight(1f)) {
                    Text(if (state.fingerprint == null && state.probe == null) stringResource(R.string.pair_check) else stringResource(R.string.pair_connect))
                }
                if (state.busy) CircularProgressIndicator(Modifier.height(24.dp))
            }
            Spacer(Modifier.height(24.dp))
            Text(stringResource(R.string.pair_help), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}
