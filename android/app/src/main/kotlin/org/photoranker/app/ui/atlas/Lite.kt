package org.photoranker.app.ui.atlas

import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.collectAsState
import kotlinx.coroutines.flow.StateFlow

/** Короткое имя для collectAsState у счётчиков версий кэшей (читаются в фазе рисования). */
@Composable
fun <T> StateFlow<T>.collectAsStateWithLifecycleLite(): State<T> = collectAsState()
