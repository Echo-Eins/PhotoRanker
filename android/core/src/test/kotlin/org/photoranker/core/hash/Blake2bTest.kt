package org.photoranker.core.hash

import java.io.ByteArrayInputStream
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals

/** Векторы — `hashlib.blake2b(data, digest_size=16)` (Python 3.14), как `content_id` сервера. */
class Blake2bTest {
    private fun pattern(n: Int) = ByteArray(n) { i -> ((i * 7 + 3) and 0xff).toByte() }

    @Test
    fun `known vectors with digest size 16`() {
        assertEquals("cae66941d9efbd404e4d88758ea67670", Blake2b.hash128(ByteArray(0)))
        assertEquals("cf4ab791c62b8d2b2109c90275287816", Blake2b.hash128("abc".toByteArray()))
        assertEquals(
            "249df9a49f517ddcd37f5c897620ec73",
            Blake2b.hash128("The quick brown fox jumps over the lazy dog".toByteArray()),
        )
        val bytes = ByteArray(1280) { (it % 256).toByte() }
        assertEquals("825c7cfa8fc12c18f57b6046a548db9f", Blake2b.hash128(bytes))
    }

    @Test
    fun `block boundaries`() {
        val expected = mapOf(
            1 to "71b186b851e866e71be237342976049a",
            127 to "e00ab0ead4d729de8fbe7745d642e416",
            128 to "8e0cf9bb1b36fa6c42aa6490f719b575",
            129 to "6cefde50e4008690e61cf8225d101256",
            255 to "b1bce9f0dc0bec101cd5e09b7961937c",
            256 to "ac60b0f8b3227af67328401630cd4dfa",
            257 to "7e5b16bfede2940cbed4da50b56da597",
            4096 to "841d3a813a6e9ac44a70b8765c20be8d",
            1 shl 20 to "7d4651d0ad0bd206ee8ea6c9b2b6a311",
        )
        for ((n, hex) in expected) assertEquals(hex, Blake2b.hash128(pattern(n)), "длина $n")
    }

    @Test
    fun `digest size 64 matches the standard BLAKE2b-512`() {
        assertEquals("786a02f742015903c6c6fd852552d272", Blake2b(64).update(ByteArray(0)).hex().take(32))
        assertEquals("ba80a53f981c4d0d6a2797b69f12f6e9", Blake2b(64).update("abc".toByteArray()).hex().take(32))
    }

    @Test
    fun `streaming in arbitrary pieces equals one shot`() {
        val rnd = Random(7)
        val data = ByteArray(300_001).also { rnd.nextBytes(it) }
        val whole = Blake2b.hash128(data)
        repeat(5) {
            val d = Blake2b(16)
            var o = 0
            while (o < data.size) {
                val n = minOf(rnd.nextInt(1, 5000), data.size - o)
                d.update(data, o, n)
                o += n
            }
            assertEquals(whole, d.hex())
        }
        assertEquals(whole, Blake2b.hash128(ByteArrayInputStream(data)))
    }
}
