package org.photoranker.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * Цвета страницы отбора (docs/UI_DESIGN.md, `ui/studio.css`): нейтральный графит вокруг
 * фотографии, прохладный акцент навигации, у решения — постоянный цвет, который дублируется
 * подписью или знаком. Тёмная тема — основная (фотографии смотрят на тёмном); светлая —
 * те же роли на светлом графите.
 */
@Immutable
data class DecisionColors(
    val best: Color,
    val keep: Color,
    val review: Color,
    val reject: Color,
    val star: Color,
    val muted: Color,
    val faint: Color,
    val hairline: Color,
) {
    fun of(value: String): Color = when (value) {
        "best" -> best
        "keep" -> keep
        "review" -> review
        "reject", "duplicate" -> reject
        else -> muted
    }
}

val DarkDecisions = DecisionColors(
    best = Color(0xFF86D9B7),
    keep = Color(0xFFA9CAFF),
    review = Color(0xFFE8C488),
    reject = Color(0xFFF499A2),
    star = Color(0xFFEBCD8F),
    muted = Color(0xFFAAB3BE),
    faint = Color(0xFF89929E),
    hairline = Color(0x0DFFFFFF),
)

val LightDecisions = DecisionColors(
    best = Color(0xFF1E8A5E),
    keep = Color(0xFF2F5FB3),
    review = Color(0xFFA36D0B),
    reject = Color(0xFFBF3B4A),
    star = Color(0xFFB08A2E),
    muted = Color(0xFF5B6470),
    faint = Color(0xFF7D8793),
    hairline = Color(0x14000000),
)

val LocalDecisionColors = staticCompositionLocalOf { DarkDecisions }

private val DarkScheme: ColorScheme = darkColorScheme(
    primary = Color(0xFFA9CAFF),
    onPrimary = Color(0xFF111D31),
    primaryContainer = Color(0xFF2C323A),
    onPrimaryContainer = Color(0xFFF1F2F4),
    secondary = Color(0xFFAAB3BE),
    onSecondary = Color(0xFF101214),
    secondaryContainer = Color(0xFF202429),
    onSecondaryContainer = Color(0xFFF1F2F4),
    tertiary = Color(0xFF86D9B7),
    onTertiary = Color(0xFF0E2A20),
    background = Color(0xFF101214),
    onBackground = Color(0xFFF1F2F4),
    surface = Color(0xFF101214),
    onSurface = Color(0xFFF1F2F4),
    surfaceVariant = Color(0xFF202429),
    onSurfaceVariant = Color(0xFFAAB3BE),
    surfaceContainer = Color(0xFF181B1E),
    surfaceContainerLow = Color(0xFF15181B),
    surfaceContainerHigh = Color(0xFF202429),
    surfaceContainerHighest = Color(0xFF2C323A),
    outline = Color(0xFF343A41),
    outlineVariant = Color(0xFF262B32),
    error = Color(0xFFF499A2),
    onError = Color(0xFF3A1016),
    errorContainer = Color(0xFF4A1E25),
    onErrorContainer = Color(0xFFF8C9CE),
    inverseSurface = Color(0xFFF1F2F4),
    inverseOnSurface = Color(0xFF181B1E),
    scrim = Color(0xFF000000),
)

private val LightScheme: ColorScheme = lightColorScheme(
    primary = Color(0xFF2F5FB3),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFDCE7FF),
    onPrimaryContainer = Color(0xFF0E2454),
    secondary = Color(0xFF5B6470),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE4E7EC),
    onSecondaryContainer = Color(0xFF1A1F26),
    tertiary = Color(0xFF1E8A5E),
    onTertiary = Color(0xFFFFFFFF),
    background = Color(0xFFF4F5F7),
    onBackground = Color(0xFF15181B),
    surface = Color(0xFFF4F5F7),
    onSurface = Color(0xFF15181B),
    surfaceVariant = Color(0xFFE4E7EC),
    onSurfaceVariant = Color(0xFF5B6470),
    surfaceContainer = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF9FAFB),
    surfaceContainerHigh = Color(0xFFEDEFF2),
    surfaceContainerHighest = Color(0xFFE4E7EC),
    outline = Color(0xFFC9CED6),
    outlineVariant = Color(0xFFDEE2E8),
    error = Color(0xFFBF3B4A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFADCDF),
    onErrorContainer = Color(0xFF5A1620),
)

private val PhotoRankerTypography = Typography(
    displaySmall = TextStyle(fontWeight = FontWeight.SemiBold, fontSize = 34.sp, lineHeight = 40.sp, letterSpacing = (-0.5).sp),
    headlineMedium = TextStyle(fontWeight = FontWeight.SemiBold, fontSize = 26.sp, lineHeight = 32.sp, letterSpacing = (-0.3).sp),
    headlineSmall = TextStyle(fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 28.sp),
    titleLarge = TextStyle(fontWeight = FontWeight.SemiBold, fontSize = 19.sp, lineHeight = 26.sp),
    titleMedium = TextStyle(fontWeight = FontWeight.Medium, fontSize = 16.sp, lineHeight = 22.sp),
    titleSmall = TextStyle(fontWeight = FontWeight.Medium, fontSize = 14.sp, lineHeight = 20.sp),
    bodyLarge = TextStyle(fontWeight = FontWeight.Normal, fontSize = 16.sp, lineHeight = 24.sp),
    bodyMedium = TextStyle(fontWeight = FontWeight.Normal, fontSize = 14.sp, lineHeight = 20.sp),
    bodySmall = TextStyle(fontWeight = FontWeight.Normal, fontSize = 12.sp, lineHeight = 16.sp),
    labelLarge = TextStyle(fontWeight = FontWeight.Medium, fontSize = 14.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontWeight = FontWeight.Medium, fontSize = 12.sp, lineHeight = 16.sp),
    labelSmall = TextStyle(fontWeight = FontWeight.Medium, fontSize = 11.sp, lineHeight = 14.sp, letterSpacing = 0.3.sp),
)

@Composable
fun PhotoRankerTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalDecisionColors provides if (dark) DarkDecisions else LightDecisions) {
        MaterialTheme(
            colorScheme = if (dark) DarkScheme else LightScheme,
            typography = PhotoRankerTypography,
            content = content,
        )
    }
}

object Decisions {
    val colors: DecisionColors
        @Composable get() = LocalDecisionColors.current
}
