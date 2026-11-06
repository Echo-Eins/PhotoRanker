package org.photoranker.app.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Star
import androidx.compose.material.icons.outlined.StarOutline
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import org.photoranker.app.R
import org.photoranker.app.ui.theme.Decisions

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppBar(
    title: String,
    subtitle: String? = null,
    onBack: (() -> Unit)? = null,
    actions: @Composable () -> Unit = {},
) {
    TopAppBar(
        title = {
            Column {
                Text(title, style = MaterialTheme.typography.titleLarge, maxLines = 1)
                if (subtitle != null) {
                    Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
                }
            }
        },
        navigationIcon = {
            if (onBack != null) {
                IconButton(onClick = onBack) {
                    Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = stringResource(R.string.back))
                }
            }
        },
        actions = { actions() },
        colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
    )
}

/** Пустое состояние или ошибка на весь экран: заголовок, пояснение, действие. */
@Composable
fun Placeholder(
    title: String,
    modifier: Modifier = Modifier,
    text: String? = null,
    action: String? = null,
    onAction: (() -> Unit)? = null,
) {
    Box(modifier.fillMaxSize().padding(32.dp), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(title, style = MaterialTheme.typography.headlineSmall, textAlign = TextAlign.Center)
            if (text != null) {
                Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
            }
            if (action != null && onAction != null) {
                Spacer(Modifier.height(8.dp))
                Button(onClick = onAction) { Text(action) }
            }
        }
    }
}

@Composable
fun Loading(modifier: Modifier = Modifier, text: String? = null) {
    Box(modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
            CircularProgressIndicator()
            if (text != null) Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

/** Бейдж решения: цвет постоянный, подпись дублирует цвет (UI_DESIGN: не только цветом). */
@Composable
fun DecisionBadge(value: String, modifier: Modifier = Modifier, compact: Boolean = false, user: Boolean = false) {
    val color = Decisions.colors.of(value)
    val label = decisionText(value)
    Row(
        modifier
            .clip(RoundedCornerShape(6.dp))
            .background(color.copy(alpha = if (user) 1f else 0.18f))
            .then(if (user) Modifier else Modifier.border(1.dp, color.copy(alpha = 0.6f), RoundedCornerShape(6.dp)))
            .padding(horizontal = if (compact) 5.dp else 8.dp, vertical = if (compact) 1.dp else 3.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            label,
            style = if (compact) MaterialTheme.typography.labelSmall else MaterialTheme.typography.labelMedium,
            color = if (user) Color(0xFF111315) else color,
            maxLines = 1,
        )
    }
}

@Composable
fun decisionText(value: String): String = when (value) {
    "best" -> stringResource(R.string.decision_best)
    "keep" -> stringResource(R.string.decision_keep)
    "review" -> stringResource(R.string.decision_review)
    "reject" -> stringResource(R.string.decision_reject)
    "duplicate" -> stringResource(R.string.decision_duplicate)
    else -> value
}

/** Звёзды 0…5; −1 (брак) — ни одной. */
@Composable
fun Stars(rating: Int, modifier: Modifier = Modifier, size: Int = 14, onRate: ((Int) -> Unit)? = null) {
    val star = Decisions.colors.star
    Row(modifier, horizontalArrangement = Arrangement.spacedBy(0.dp)) {
        for (i in 1..5) {
            val filled = i <= rating
            val icon = if (filled) Icons.Filled.Star else Icons.Outlined.StarOutline
            if (onRate != null) {
                IconButton(onClick = { onRate(if (rating == i) 0 else i) }, modifier = Modifier.size((size + 22).dp)) {
                    Icon(icon, contentDescription = pluralStringResource(R.plurals.stars_n, i, i), tint = if (filled) star else MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.size((size + 8).dp))
                }
            } else {
                Icon(icon, contentDescription = null, tint = if (filled) star else MaterialTheme.colorScheme.outline, modifier = Modifier.size(size.dp))
            }
        }
    }
}

/** Цветные метки Lightroom (пять): постоянные цвета, независимые от темы. */
val LABEL_COLORS: List<Pair<String, Color>> = listOf(
    "red" to Color(0xFFE5484D),
    "yellow" to Color(0xFFF2C94C),
    "green" to Color(0xFF46B870),
    "blue" to Color(0xFF4C8DF5),
    "purple" to Color(0xFFA56EE0),
)

fun labelColor(name: String): Color = LABEL_COLORS.firstOrNull { it.first == name }?.second ?: Color.Gray

/** Отпечаток сертификата группами по четыре — сверить с экраном сервера. */
@Composable
fun FingerprintText(fingerprint: String, modifier: Modifier = Modifier) {
    val groups = fingerprint.chunked(4)
    Column(modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        groups.chunked(4).forEach { row ->
            Text(
                row.joinToString("  "),
                style = MaterialTheme.typography.bodyLarge.copy(fontFamily = FontFamily.Monospace),
                textAlign = TextAlign.Center,
            )
        }
    }
}
