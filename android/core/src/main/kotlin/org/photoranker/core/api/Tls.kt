package org.photoranker.core.api

import org.photoranker.core.hash.toHex
import java.security.MessageDigest
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import javax.net.ssl.SSLContext
import javax.net.ssl.X509TrustManager

/** SHA-256 DER сертификата строчными шестнадцатеричными — как `tls.Certificate.fingerprint`. */
fun fingerprintOf(der: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(der).toHex()

/** Отпечаток группами по 4 знака — сверить глазами с экраном сервера. */
fun fingerprintText(fp: String): String = fp.chunked(4).joinToString(" ")

/**
 * Проверка сертификата сервера по приколотому отпечатку. Сервер подписывает сертификат
 * сам (SERVER.md, раздел 10), доверенных центров нет: верен ровно тот сертификат, чей
 * отпечаток человек подтвердил при сопряжении или который пришёл в QR.
 *
 * `expected == null` — «запомнить любой»: только чтобы показать отпечаток человеку до
 * сопряжения; по такому соединению ничего тайного не идёт.
 */
class PinnedTrust(private val expected: String?) : X509TrustManager {
    @Volatile
    var seen: String? = null
        private set

    /** Последняя проверка отвергла сертификат: сетевую ошибку поверх неё считать отказом прикола. */
    @Volatile
    var rejected: Boolean = false
        private set

    override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
        if (chain.isEmpty()) throw CertificateException("сервер не предъявил сертификат")
        val got = fingerprintOf(chain[0].encoded)
        seen = got
        val exp = expected
        if (exp != null && !MessageDigest.isEqual(exp.lowercase().toByteArray(), got.toByteArray())) {
            rejected = true
            throw CertificateException(PINNING)
        }
        rejected = false
    }

    override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) {
        throw CertificateException("сертификаты клиентов не используются")
    }

    override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()

    fun socketFactory() = SSLContext.getInstance("TLS").also { it.init(null, arrayOf(this), null) }.socketFactory

    companion object {
        const val PINNING = "pinning"
    }
}
