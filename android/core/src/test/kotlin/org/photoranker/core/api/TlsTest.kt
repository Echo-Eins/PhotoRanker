package org.photoranker.core.api

import kotlinx.coroutines.test.runTest
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** Сервер подписывает сертификат сам; приложение верит только отпечатку, приколотому при сопряжении. */
class TlsTest {
    private fun https(): Pair<MockWebServer, String> {
        val held = HeldCertificate.Builder().commonName("photoranker").addSubjectAlternativeName("localhost").build()
        val certs = HandshakeCertificates.Builder().heldCertificate(held).build()
        val server = MockWebServer()
        server.useHttps(certs.sslSocketFactory())
        server.enqueue(MockResponse(body = """{"status":"ok","version":"0.1","name":"Тест"}"""))
        server.start()
        return server to fingerprintOf(held.certificate.encoded)
    }

    @Test
    fun `probe reports the fingerprint of a self-signed server`() = runTest {
        val (server, fp) = https()
        server.use {
            val probe = Api.probe(server.url("/").toString().trimEnd('/'))
            assertEquals("Тест", probe.health.name)
            assertEquals(fp, probe.fingerprint)
            assertEquals(64, fp.length)
        }
    }

    @Test
    fun `pinned fingerprint accepts the right certificate and rejects another`() = runTest {
        val (server, fp) = https()
        server.use {
            val base = server.url("/").toString().trimEnd('/')
            assertEquals("ok", Api(Endpoint(base, fp), null).health().status)
            val wrong = "0".repeat(64)
            assertFailsWith<ApiError.Pinning> { Api(Endpoint(base, wrong), null).health() }
        }
    }

    @Test
    fun `fingerprint text groups by four`() {
        assertEquals("0123 4567 89ab", fingerprintText("0123456789ab"))
    }
}
