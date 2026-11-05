package org.photoranker.app.ui.photo

import androidx.compose.foundation.background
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
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Block
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Star
import androidx.compose.material.icons.outlined.CropFree
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.collectAsState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import org.photoranker.app.LocalGraph
import org.photoranker.app.R
import org.photoranker.app.ui.components.AppBar
import org.photoranker.app.ui.components.DecisionBadge
import org.photoranker.app.ui.components.Loading
import org.photoranker.app.ui.components.Placeholder
import org.photoranker.app.ui.components.Stars
import org.photoranker.app.ui.shoot.ShootViewModel
import org.photoranker.app.ui.theme.Decisions
import org.photoranker.app.util.Format
import org.photoranker.core.manifest.Filter
import org.photoranker.core.manifest.Order
import org.photoranker.core.manifest.Photo
import org.photoranker.core.manifest.rankText
import kotlin.math.roundToInt

/**
 * Кадр: снимок с масштабом и областями находок, предложение системы с причиной и вкладами,
 * решение пользователя (лучший / оставить / брак, звёзды), листание по порядку сетки.
 */
@Composable
fun PhotoScreen(serverId: String, shootId: String, photoId: String, filter: String, onBack: () -> Unit) {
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
    val f = remember(filter) { runCatching { Filter.valueOf(filter) }.getOrDefault(Filter.ALL) }
    val photos = remember(manifest, f) { Order.flat(manifest, f).ifEmpty { Order.flat(manifest) } }
    val start = remember(photoId) { photos.indexOfFirst { it.photoId == photoId }.coerceAtLeast(0) }
    val pager = rememberPagerState(initialPage = start) { photos.size }
    val api = remember(server) { graph.api(server) }
    val loader = remember(server) { graph.imageLoader(server) }
    var showRegions by rememberSaveable { mutableStateOf(true) }
    var zoomed by remember { mutableStateOf(false) }
    val current = photos.getOrNull(pager.currentPage)

    Scaffold(
        topBar = {
            AppBar(
                title = stringResource(R.string.photo_n_of, pager.currentPage + 1, photos.size),
                subtitle = current?.fileName,
                onBack = onBack,
                actions = {
                    IconButton(onClick = { showRegions = !showRegions }) {
                        Icon(
                            Icons.Outlined.CropFree,
                            contentDescription = stringResource(R.string.photo_regions),
                            tint = if (showRegions) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
            )
        },
    ) { padding ->
        HorizontalPager(
            state = pager,
            modifier = Modifier.fillMaxSize().padding(padding),
            userScrollEnabled = !zoomed,
            beyondViewportPageCount = 1,
        ) { page ->
            val p = photos[page]
            PhotoPage(
                photo = p,
                previewUrl = api.previewUrl(p.photoId, 1920),
                loader = loader,
                showRegions = showRegions,
                onZoomed = { if (page == pager.currentPage) zoomed = it },
                onChoose = { choice -> vm.choose(p.photoId, p.decision.user?.value, choice) },
                onRate = { stars -> vm.rate(p.photoId, stars) },
            )
        }
    }
}

@Composable
private fun PhotoPage(
    photo: Photo,
    previewUrl: String,
    loader: coil3.ImageLoader,
    showRegions: Boolean,
    onZoomed: (Boolean) -> Unit,
    onChoose: (String) -> Unit,
    onRate: (Int) -> Unit,
) {
    val colors = Decisions.colors
    val regions = remember(photo) {
        photo.findings.mapNotNull { f ->
            f.region?.let { Region(it, if (f.effect == "reject") colors.reject else if (f.effect == "warn") colors.review else colors.keep, f.text) }
        } + listOfNotNull(
            photo.main?.subject?.let { idx -> photo.subjects.firstOrNull { it.index == idx }?.face ?: photo.subjects.firstOrNull { it.index == idx }?.box }
                ?.let { Region(it, colors.best.copy(alpha = 0.9f), "") },
        )
    }
    Column(Modifier.fillMaxSize()) {
        // снимку — не меньше 55 % высоты; сведения под ним листаются
        Box(Modifier.fillMaxWidth().weight(1.1f).background(Color.Black)) {
            ZoomableImage(
                model = previewUrl,
                imageLoader = loader,
                imageWidth = photo.image.width,
                imageHeight = photo.image.height,
                regions = regions,
                showRegions = showRegions,
                onZoomed = onZoomed,
            )
        }
        Column(
            Modifier
                .fillMaxWidth()
                .weight(0.9f, fill = false)
                .background(MaterialTheme.colorScheme.surfaceContainer)
                .verticalScroll(rememberScrollState())
                .padding(16.dp, 12.dp, 16.dp, 20.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            // решение пользователя — главнее системы
            val user = photo.decision.user?.value
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                ChoiceChip(stringResource(R.string.decision_best), user == "best", colors.best, Icons.Filled.Star) { onChoose("best") }
                ChoiceChip(stringResource(R.string.decision_keep), user == "keep", colors.keep, Icons.Filled.Check) { onChoose("keep") }
                ChoiceChip(stringResource(R.string.decision_reject), user == "reject", colors.reject, Icons.Filled.Block) { onChoose("reject") }
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Stars(photo.decision.user?.rating?.takeIf { it > 0 } ?: 0, size = 18, onRate = onRate)
                Spacer(Modifier.width(8.dp))
                if ((photo.decision.user?.rating ?: 0) == 0 && photo.decision.system != null && photo.decision.system!!.rating > 0) {
                    Text(stringResource(R.string.photo_suggested_stars, photo.decision.system!!.rating), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            HorizontalDivider(color = colors.hairline)
            // предложение системы
            val sys = photo.decision.system
            if (sys != null) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(stringResource(R.string.photo_system), style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    DecisionBadge(sys.value)
                    photo.rankText()?.let { Text(stringResource(R.string.photo_rank, it), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
                    if (sys.contested) Text(stringResource(R.string.series_contested), style = MaterialTheme.typography.labelMedium, color = colors.review)
                }
                sys.reason?.let { Text(it, style = MaterialTheme.typography.bodyMedium) }
            } else {
                Text(
                    if (photo.analysis.status == "done") stringResource(R.string.photo_no_assessment) else stringResource(R.string.photo_not_analyzed),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (photo.findings.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    for (f in photo.findings) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            val c = when (f.effect) { "reject" -> colors.reject; "warn" -> colors.review; else -> colors.muted }
                            Box(Modifier.size(8.dp).clip(CircleShape).background(c))
                            Spacer(Modifier.width(8.dp))
                            Text(f.text.ifEmpty { f.code }, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                            Text("${(f.severity * 100).roundToInt()} %", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
            if (photo.contributions.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(stringResource(R.string.photo_contributions), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    val locale = LocalConfiguration.current.locales[0]
                    for (c in photo.contributions) {
                        val rounded = (c.amount * 100).roundToInt() / 100.0
                        Row {
                            Text(c.text.ifEmpty { c.code }, style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f), color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Text(
                                (if (rounded > 0) "+" else "") + String.format(locale, "%.2f", rounded),
                                style = MaterialTheme.typography.bodySmall,
                                color = when {
                                    rounded < 0 -> colors.reject
                                    rounded > 0 -> colors.best
                                    else -> MaterialTheme.colorScheme.onSurfaceVariant
                                },
                                fontWeight = FontWeight.Medium,
                            )
                        }
                    }
                }
            }
            HorizontalDivider(color = colors.hairline)
            val cap = photo.capture
            val tech = listOfNotNull(
                cap.camera,
                cap.lens,
                cap.focalMm?.let { "${it.roundToInt()} мм" },
                cap.fNumber?.let { "f/$it" },
                Format.exposure(cap.exposureS),
                cap.iso?.let { "ISO $it" },
            ).joinToString(" · ")
            Text(
                listOfNotNull(Format.time(cap.time).ifEmpty { null }, "${photo.image.width}×${photo.image.height}", photo.image.format.uppercase().ifEmpty { null }).joinToString(" · "),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (tech.isNotEmpty()) Text(tech, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            photo.people?.let { ppl ->
                if (ppl.count > 0) {
                    Text(stringResource(R.string.photo_people, ppl.count, ppl.eyesClosed, ppl.smiling), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Spacer(Modifier.height(4.dp))
        }
    }
}

@Composable
private fun ChoiceChip(label: String, selected: Boolean, color: Color, icon: androidx.compose.ui.graphics.vector.ImageVector, onClick: () -> Unit) {
    FilterChip(
        selected = selected,
        onClick = onClick,
        label = { Text(label) },
        leadingIcon = { Icon(icon, contentDescription = null, modifier = Modifier.size(16.dp)) },
        colors = FilterChipDefaults.filterChipColors(
            selectedContainerColor = color,
            selectedLabelColor = Color(0xFF111315),
            selectedLeadingIconColor = Color(0xFF111315),
        ),
    )
}
