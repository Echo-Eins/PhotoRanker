package org.photoranker.app.ui.servers

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Dns
import androidx.compose.material.icons.filled.Wifi
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.discovery.FoundServer
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.core.pair.PairedServer

/** Серверы: сопряжённые и найденные в сети; вход — сопряжение кодом или QR. */
@Composable
fun ServersScreen(onOpen: (String) -> Unit, onAdd: (String?) -> Unit) {
    val graph = LocalGraph.current
    val state by graph.servers.state.collectAsState()
    val found by remember { graph.discovery.servers().flowOn(Dispatchers.IO) }.collectAsState(initial = emptyList())
    var forget by remember { mutableStateOf<PairedServer?>(null) }
    val scope = rememberCoroutineScope()

    Scaffold(
        topBar = { AppBar(title = stringResource(R.string.servers_title), subtitle = stringResource(R.string.app_name)) },
        floatingActionButton = {
            ExtendedFloatingActionButton(
                onClick = { onAdd(null) },
                icon = { Icon(Icons.Filled.Add, contentDescription = null) },
                text = { Text(stringResource(R.string.servers_add)) },
            )
        },
    ) { padding ->
        val paired = state.servers
        val pairedIds = paired.map { it.id }.toSet()
        val unknown = found.filter { it.serverId !in pairedIds }
        if (paired.isEmpty() && unknown.isEmpty()) {
            Placeholder(
                title = stringResource(R.string.servers_empty_title),
                text = stringResource(R.string.servers_empty_text),
                action = stringResource(R.string.servers_add),
                onAction = { onAdd(null) },
                modifier = Modifier.padding(padding),
            )
            return@Scaffold
        }
        LazyColumn(
            Modifier.fillMaxSize().padding(padding),
            contentPadding = PaddingValues(16.dp, 8.dp, 16.dp, 96.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            if (paired.isNotEmpty()) {
                item { SectionTitle(stringResource(R.string.servers_paired)) }
                items(paired, key = { it.id }) { s ->
                    val online = found.firstOrNull { it.serverId == s.id }
                    ServerCard(
                        name = s.name,
                        line = s.url.removePrefix("https://"),
                        online = online != null,
                        onClick = {
                            // сервер нашёлся по другому адресу — запомнить новый
                            if (online != null && online.url != s.url && online.fp16 != null && s.fingerprint.startsWith(online.fp16)) {
                                graph.servers.moved(s.id, online.url)
                                graph.invalidate(s.id)
                            }
                            graph.servers.setCurrent(s.id)
                            onOpen(s.id)
                        },
                        onForget = { forget = s },
                    )
                }
            }
            if (unknown.isNotEmpty()) {
                item { SectionTitle(stringResource(R.string.servers_found)) }
                items(unknown, key = { it.serviceName + it.host }) { f -> FoundCard(f, onClick = { onAdd(f.url) }) }
            }
            item {
                Text(
                    stringResource(R.string.servers_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(top = 12.dp),
                )
            }
        }
    }

    forget?.let { s ->
        AlertDialog(
            onDismissRequest = { forget = null },
            title = { Text(stringResource(R.string.servers_forget_title, s.name)) },
            text = { Text(stringResource(R.string.servers_forget_text)) },
            confirmButton = {
                TextButton(onClick = {
                    forget = null
                    scope.launch(Dispatchers.IO) {
                        runCatching { graph.api(s).revoke(s.deviceId) } // выход: токен отзывается сразу
                        graph.forget(s)
                    }
                }) { Text(stringResource(R.string.servers_forget)) }
            },
            dismissButton = { TextButton(onClick = { forget = null }) { Text(stringResource(R.string.cancel)) } },
        )
    }
}

@Composable
private fun SectionTitle(text: String) {
    Text(text, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 8.dp, bottom = 2.dp))
}

@Composable
private fun ServerCard(name: String, line: String, online: Boolean, onClick: () -> Unit, onForget: () -> Unit) {
    Card(
        Modifier.fillMaxWidth().clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer),
    ) {
        Row(Modifier.padding(16.dp, 14.dp, 6.dp, 14.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Filled.Dns, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(name, style = MaterialTheme.typography.titleMedium)
                Text(
                    if (online) stringResource(R.string.servers_online, line) else line,
                    style = MaterialTheme.typography.bodySmall,
                    color = if (online) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            IconButton(onClick = onForget) {
                Icon(Icons.Outlined.DeleteOutline, contentDescription = stringResource(R.string.servers_forget), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun FoundCard(f: FoundServer, onClick: () -> Unit) {
    Card(
        Modifier.fillMaxWidth().clickable(onClick = onClick),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
    ) {
        Row(Modifier.padding(16.dp, 14.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Filled.Wifi, contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(f.serviceName, style = MaterialTheme.typography.titleMedium)
                Text("${f.host}:${f.port}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Text(stringResource(R.string.servers_pair), style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
        }
    }
    Spacer(Modifier.height(0.dp))
}
