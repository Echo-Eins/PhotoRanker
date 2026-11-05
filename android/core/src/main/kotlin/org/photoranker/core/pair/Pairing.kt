package org.photoranker.core.pair

import kotlinx.serialization.Serializable
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.Endpoint

/** Сопряжённый сервер: что приложение хранит (токен — отдельно, в хранилище секретов). */
@Serializable
data class PairedServer(
    /** `server_id` сервера: по нему сервер узнаётся при смене адреса (mDNS). */
    val id: String,
    val name: String,
    val url: String,
    val fingerprint: String,
    val deviceId: String,
    val deviceName: String,
    val pairedAt: String,
) {
    val endpoint: Endpoint get() = Endpoint(url, fingerprint)
}

object Pairing {
    /**
     * Обменять код на токен: соединение — только с сервером, чей сертификат имеет этот
     * отпечаток (из QR, из mDNS или подтверждённый человеком). Токен возвращается один
     * раз — сохранить сразу.
     */
    suspend fun pair(url: String, fingerprint: String, code: String, deviceName: String, now: String): Pair<PairedServer, String> {
        if (!PairLink.validCode(code)) throw PairError("код сопряжения — 6 цифр с экрана сервера")
        val endpoint = Endpoint(Endpoint.normalize(url), fingerprint.lowercase())
        val anonymous = Api(endpoint, null)
        val paired = try {
            anonymous.pair(code, deviceName)
        } catch (e: ApiError.Http) {
            throw PairError(
                when (e.status) {
                    403 -> "неверный или истёкший код"
                    429 -> "слишком много неверных кодов; попробуйте через час"
                    else -> e.message ?: "сервер отказал"
                },
            )
        }
        val info = anonymous.withToken(paired.token).server()
        val server = PairedServer(
            id = info.serverId,
            name = info.name,
            url = endpoint.url,
            fingerprint = endpoint.fingerprint!!,
            deviceId = paired.device.id,
            deviceName = paired.device.name,
            pairedAt = now,
        )
        return server to paired.token
    }

    /** По ссылке сопряжения: адреса из ссылки по очереди, первый ответивший — сервер. */
    suspend fun pairByLink(link: PairLink, deviceName: String, now: String, extraUrl: String? = null): Pair<PairedServer, String> {
        val fp = link.fingerprint ?: throw PairError("в ссылке нет отпечатка сертификата")
        val urls = (link.urls() + listOfNotNull(extraUrl)).distinct()
        if (urls.isEmpty()) throw PairError("в ссылке нет адреса сервера — введите его вручную")
        var last: Exception? = null
        for (u in urls) {
            try {
                return pair(u, fp, link.code, deviceName, now)
            } catch (e: PairError) {
                throw e // код неверен — другие адреса не помогут
            } catch (e: ApiError) {
                last = e
            }
        }
        throw PairError("сервер не отвечает ни по одному адресу: ${last?.message}")
    }
}
