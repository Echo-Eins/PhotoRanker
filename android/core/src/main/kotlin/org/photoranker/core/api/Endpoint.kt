package org.photoranker.core.api

import java.net.URI

/**
 * Как обращаться к серверу: `https://адрес:порт` с приколотым отпечатком сертификата
 * (сеть) или `http://127.0.0.1:порт` без него (тот же компьютер — на телефоне не бывает,
 * оставлено для проверок и командной строки ядра).
 */
data class Endpoint(val url: String, val fingerprint: String?) {
    val isHttps: Boolean get() = url.startsWith("https://")
    val isLoopback: Boolean get() = isLoopbackUrl(url)

    init {
        require(isHttps || isLoopback) { "по сети — только HTTPS" }
        require(!isHttps || fingerprint == null || isFingerprint(fingerprint)) {
            "отпечаток сертификата — 64 шестнадцатеричных знака"
        }
    }

    companion object {
        /** `host`, `host:port`, `https://host:port/` → канонический адрес без завершающего `/`. */
        fun normalize(input: String, defaultPort: Int = DEFAULT_PORT): String {
            var s = input.trim().trimEnd('/')
            if (!s.contains("://")) s = "https://$s"
            val uri = URI(s)
            val host = uri.host ?: throw IllegalArgumentException("не разобран адрес сервера: «$input»")
            val port = if (uri.port > 0) uri.port else defaultPort
            val h = if (host.contains(':') && !host.startsWith("[")) "[$host]" else host
            return "${uri.scheme}://$h:$port"
        }

        fun isLoopbackUrl(url: String): Boolean {
            val host = runCatching { URI(url).host }.getOrNull() ?: return false
            return host == "127.0.0.1" || host == "localhost" || host == "[::1]" || host == "::1"
        }

        fun isFingerprint(s: String): Boolean =
            s.length == 64 && s.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }

        const val DEFAULT_PORT = 8767
    }
}
