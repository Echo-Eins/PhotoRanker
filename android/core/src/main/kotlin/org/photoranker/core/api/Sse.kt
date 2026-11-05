package org.photoranker.core.api

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.job
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import okio.BufferedSource
import java.io.IOException

/** Событие сервера (SERVER.md, раздел 9): номер, вид, данные. */
data class ServerEvent(val id: String?, val type: String, val data: JsonElement) {
    companion object {
        /** Своё событие потока: соединение потеряно и будет восстановлено. */
        const val DISCONNECTED = "disconnected"
        const val CONNECTED = "connected"

        /** От сервера: пропущено больше буфера — перечитать состояние. */
        const val RESET = "reset"
    }
}

object Sse {
    /** Одно событие из потока `text/event-stream` (`id:`, `event:`, `data:`); null — поток кончился. */
    fun readOne(source: BufferedSource, lastId: String?): ServerEvent? {
        var id: String? = lastId
        var type = "message"
        val data = StringBuilder()
        while (true) {
            val line = source.readUtf8Line() ?: return null
            if (line.isEmpty()) {
                if (data.isEmpty()) continue // пустые строки между служебными полями (retry:)
                val json = runCatching { JSON.parseToJsonElement(data.toString()) }.getOrDefault(JsonNull)
                return ServerEvent(id, type, json)
            }
            if (line.startsWith(":")) continue // комментарий-пульс
            val colon = line.indexOf(':')
            val field = if (colon < 0) line else line.substring(0, colon)
            var value = if (colon < 0) "" else line.substring(colon + 1)
            if (value.startsWith(" ")) value = value.substring(1)
            when (field) {
                "id" -> id = value
                "event" -> type = value
                "data" -> {
                    if (data.isNotEmpty()) data.append('\n')
                    data.append(value)
                }
            }
        }
    }

    /** Все события потока до его конца. */
    fun readAll(source: BufferedSource): List<ServerEvent> {
        val out = ArrayList<ServerEvent>()
        var last: String? = null
        while (true) {
            val e = readOne(source, last) ?: return out
            last = e.id
            out.add(e)
        }
    }
}

/**
 * События сервера с восстановлением: обрыв — пауза и подключение с `Last-Event-ID`,
 * пропущенное приходит из буфера сервера; `reset` сервер шлёт сам. Отозванный токен (401)
 * и чужой сертификат — поток завершается ошибкой: дальше нужно сопряжение, а не повтор.
 */
fun Api.events(lastId: String? = null, retryMs: Long = 3_000): Flow<ServerEvent> = flow {
    var last = lastId
    while (true) {
        val (call, response) = try {
            openEvents(last)
        } catch (e: ApiError) {
            if (e.unauthorized || e is ApiError.Pinning) throw e
            emit(ServerEvent(null, ServerEvent.DISCONNECTED, JsonNull))
            delay(retryMs)
            continue
        }
        // отмена сборщика — закрыть соединение, иначе блокирующее чтение переживёт его
        val handle = currentCoroutineContext().job.invokeOnCompletion { call.cancel() }
        try {
            emit(ServerEvent(null, ServerEvent.CONNECTED, JsonNull))
            response.body.source().use { source ->
                while (true) {
                    val e = Sse.readOne(source, last) ?: break
                    last = e.id
                    emit(e)
                }
            }
        } catch (_: IOException) {
            // обрыв: ниже переподключение
        } finally {
            handle.dispose()
            call.cancel()
            response.close()
        }
        emit(ServerEvent(null, ServerEvent.DISCONNECTED, JsonNull))
        delay(retryMs)
    }
}.flowOn(Dispatchers.IO)
