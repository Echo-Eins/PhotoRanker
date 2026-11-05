package org.photoranker.core.api

import kotlinx.serialization.json.JsonObject

/** Ошибка обращения к серверу — словами для человека; `transient` — стоит повторить. */
sealed class ApiError(message: String, cause: Throwable? = null) : Exception(message, cause) {
    /** Сеть: нет соединения, обрыв, срок. */
    class Network(message: String, cause: Throwable? = null) : ApiError(message, cause)

    /** Сертификат сервера не тот, что приколот: сервер переустановлен или это другой сервер. */
    class Pinning : ApiError("сертификат сервера не совпадает с приколотым при сопряжении")

    /** Ответ сервера с ошибкой; `body` — JSON ответа, если был. */
    class Http(override val status: Int, message: String, val body: JsonObject? = null) : ApiError(message)

    /** Код HTTP у ответа сервера; null у сетевых ошибок и отказа прикола. */
    open val status: Int? get() = null

    /** 401: токен отозван или сопряжения не было — нужно сопряжение заново. */
    val unauthorized: Boolean get() = status == 401

    /** Повтор имеет смысл: сеть, срок (408), занято (429), сбой сервера (5xx). */
    val transient: Boolean
        get() = when (this) {
            is Network -> true
            is Pinning -> false
            is Http -> status == 408 || status == 429 || status >= 500
        }
}
