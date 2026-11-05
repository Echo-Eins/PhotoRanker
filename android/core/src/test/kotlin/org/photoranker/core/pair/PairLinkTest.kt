package org.photoranker.core.pair

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class PairLinkTest {
    private val fp = "0123456789abcdef".repeat(4)

    @Test
    fun `full link from the server page`() {
        val link = PairLink.parse(
            "photoranker://pair?code=123456&name=%D0%94%D0%BE%D0%BC-%D0%9F%D0%9A&fp=${fp.uppercase()}" +
                "&port=8767&hosts=192.168.1.5,fd00::1",
        )
        assertEquals("123456", link.code)
        assertEquals("Дом-ПК", link.name)
        assertEquals(fp, link.fingerprint)
        assertEquals(8767, link.port)
        assertEquals(listOf("192.168.1.5", "fd00::1"), link.hosts)
        assertEquals(listOf("https://192.168.1.5:8767", "https://[fd00::1]:8767"), link.urls())
    }

    @Test
    fun `link without certificate (server without network listener)`() {
        val link = PairLink.parse("photoranker://pair?code=000001&name=x")
        assertNull(link.fingerprint)
        assertNull(link.port)
        assertEquals(emptyList(), link.urls())
    }

    @Test
    fun `rejects foreign links, bad codes and bad fingerprints`() {
        assertFailsWith<PairError> { PairLink.parse("https://example.com/?code=123456") }
        assertFailsWith<PairError> { PairLink.parse("photoranker://pair?code=12345") }
        assertFailsWith<PairError> { PairLink.parse("photoranker://pair?code=123456&fp=zz") }
        assertFailsWith<PairError> { PairLink.parse("not a link") }
    }

    @Test
    fun `code validation`() {
        assertEquals(true, PairLink.validCode("042137"))
        assertEquals(false, PairLink.validCode("04213"))
        assertEquals(false, PairLink.validCode("04213a"))
    }
}
