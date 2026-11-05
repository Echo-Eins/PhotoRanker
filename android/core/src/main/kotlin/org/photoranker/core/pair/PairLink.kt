package org.photoranker.core.pair

import org.photoranker.core.api.Endpoint
import java.net.URI
import java.net.URLDecoder

/**
 * Ссылка сопряжения со страницы сервера (QR, кнопка):
 * `photoranker://pair?code=…&name=…&fp=…&port=…&hosts=…` (SERVER.md, раздел 10).
 * Отпечаток из ссылки прикалывается без вопросов: QR показан на экране самого сервера.
 */
data class PairLink(
    val code: String,
    val name: String,
    val fingerprint: String?,
    val port: Int?,
    val hosts: List<String>,
) {
    /** Адреса сервера из ссылки — пробовать по очереди. */
    fun urls(): List<String> {
        val p = port ?: return emptyList()
        return hosts.map { h -> if (h.contains(':')) "https://[$h]:$p" else "https://$h:$p" }
    }

    companion object {
        fun parse(link: String): PairLink {
            val text = link.trim()
            val uri = runCatching { URI(text) }.getOrNull()
            if (uri == null || uri.scheme != "photoranker" || (uri.host ?: uri.authority) != "pair") {
                throw PairError("это не ссылка сопряжения PhotoRanker")
            }
            val query = (uri.rawQuery ?: "").split('&').filter { it.isNotEmpty() }.associate { part ->
                val eq = part.indexOf('=')
                val k = if (eq < 0) part else part.substring(0, eq)
                val v = if (eq < 0) "" else part.substring(eq + 1)
                URLDecoder.decode(k, "UTF-8") to URLDecoder.decode(v.replace("+", "%2B"), "UTF-8")
            }
            val code = query["code"] ?: ""
            if (!validCode(code)) throw PairError("в ссылке нет кода сопряжения")
            val fp = query["fp"]?.lowercase()?.takeIf { it.isNotEmpty() }
            if (fp != null && !Endpoint.isFingerprint(fp)) throw PairError("отпечаток в ссылке испорчен")
            return PairLink(
                code = code,
                name = query["name"] ?: "",
                fingerprint = fp,
                port = query["port"]?.toIntOrNull(),
                hosts = (query["hosts"] ?: "").split(',').map { it.trim() }.filter { it.isNotEmpty() },
            )
        }

        fun validCode(code: String): Boolean = code.length == 6 && code.all { it in '0'..'9' }

        fun isPairLink(text: String): Boolean = text.trim().startsWith("photoranker://pair")
    }
}

class PairError(message: String) : Exception(message)
