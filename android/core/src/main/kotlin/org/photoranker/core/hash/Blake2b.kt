package org.photoranker.core.hash

import java.io.InputStream

/**
 * BLAKE2b с длиной результата в параметрах (RFC 7693) — тот же хэш, что `content_id`
 * сервера (`hashlib.blake2b(digest_size=16)`): по нему сервер узнаёт уже полученные кадры,
 * и повторная загрузка не передаёт ни байта. Без ключа, дерево не используется.
 *
 * Своя реализация, а не библиотека: нужны ровно 150 строк, а BouncyCastle — 6 МБ в APK.
 */
class Blake2b(private val digestLength: Int = 16) {
    init {
        require(digestLength in 1..64) { "длина результата BLAKE2b — от 1 до 64 байт" }
    }

    private val h = LongArray(8)
    private val buffer = ByteArray(BLOCK)
    private var buffered = 0
    private var t0 = 0L
    private var t1 = 0L
    private val m = LongArray(16)
    private val v = LongArray(16)

    init {
        reset()
    }

    fun reset() {
        IV.copyInto(h)
        // блок параметров: длина результата, без ключа, fanout 1, depth 1
        h[0] = h[0] xor (0x01010000L or digestLength.toLong())
        buffered = 0
        t0 = 0
        t1 = 0
    }

    fun update(data: ByteArray, offset: Int = 0, length: Int = data.size - offset): Blake2b {
        var o = offset
        var n = length
        if (n <= 0) return this
        if (buffered > 0) {
            val take = minOf(BLOCK - buffered, n)
            data.copyInto(buffer, buffered, o, o + take)
            buffered += take
            o += take
            n -= take
            // полный буфер не сжимается, пока не известно, последний ли он
            if (n == 0) return this
            compress(buffer, 0, BLOCK, last = false)
            buffered = 0
        }
        while (n > BLOCK) {
            compress(data, o, BLOCK, last = false)
            o += BLOCK
            n -= BLOCK
        }
        data.copyInto(buffer, 0, o, o + n)
        buffered = n
        return this
    }

    /** Результат; состояние сбрасывается — объект годится для следующего сообщения. */
    fun digest(): ByteArray {
        buffer.fill(0, buffered, BLOCK)
        compress(buffer, 0, buffered, last = true)
        val out = ByteArray(digestLength)
        for (i in 0 until digestLength) {
            out[i] = (h[i ushr 3] ushr ((i and 7) shl 3)).toByte()
        }
        reset()
        return out
    }

    fun hex(): String = digest().toHex()

    private fun compress(block: ByteArray, offset: Int, count: Int, last: Boolean) {
        t0 += count
        if (java.lang.Long.compareUnsigned(t0, count.toLong()) < 0) t1++
        for (i in 0 until 16) m[i] = block.le64(offset + (i shl 3))
        h.copyInto(v, 0)
        IV.copyInto(v, 8)
        v[12] = v[12] xor t0
        v[13] = v[13] xor t1
        if (last) v[14] = v[14].inv()
        for (round in 0 until 12) {
            val s = SIGMA[round % 10]
            g(0, 4, 8, 12, m[s[0]], m[s[1]])
            g(1, 5, 9, 13, m[s[2]], m[s[3]])
            g(2, 6, 10, 14, m[s[4]], m[s[5]])
            g(3, 7, 11, 15, m[s[6]], m[s[7]])
            g(0, 5, 10, 15, m[s[8]], m[s[9]])
            g(1, 6, 11, 12, m[s[10]], m[s[11]])
            g(2, 7, 8, 13, m[s[12]], m[s[13]])
            g(3, 4, 9, 14, m[s[14]], m[s[15]])
        }
        for (i in 0 until 8) h[i] = h[i] xor v[i] xor v[i + 8]
    }

    @Suppress("NOTHING_TO_INLINE")
    private inline fun g(a: Int, b: Int, c: Int, d: Int, x: Long, y: Long) {
        v[a] = v[a] + v[b] + x
        v[d] = (v[d] xor v[a]).rotateRight(32)
        v[c] = v[c] + v[d]
        v[b] = (v[b] xor v[c]).rotateRight(24)
        v[a] = v[a] + v[b] + y
        v[d] = (v[d] xor v[a]).rotateRight(16)
        v[c] = v[c] + v[d]
        v[b] = (v[b] xor v[c]).rotateRight(63)
    }

    companion object {
        const val BLOCK = 128

        private val IV = longArrayOf(
            0x6a09e667f3bcc908L, -0x4498517a7b3558c5L, 0x3c6ef372fe94f82bL, -0x5ab00ac5a0e2c90fL,
            0x510e527fade682d1L, -0x64fa9773d4c193e1L, 0x1f83d9abfb41bd6bL, 0x5be0cd19137e2179L,
        )

        private val SIGMA = arrayOf(
            intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            intArrayOf(14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
            intArrayOf(11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4),
            intArrayOf(7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
            intArrayOf(9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13),
            intArrayOf(2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
            intArrayOf(12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11),
            intArrayOf(13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
            intArrayOf(6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5),
            intArrayOf(10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0),
        )

        /** BLAKE2b-128 данных — 32 шестнадцатеричных знака, как `photo_id`. */
        fun hash128(data: ByteArray): String = Blake2b(16).update(data).hex()

        /** BLAKE2b-128 потока; читается блоками по мегабайту, поток закрывается. */
        fun hash128(stream: InputStream, onBytes: ((Long) -> Unit)? = null): String {
            val digest = Blake2b(16)
            val buf = ByteArray(1 shl 20)
            stream.use { input ->
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    digest.update(buf, 0, n)
                    onBytes?.invoke(n.toLong())
                }
            }
            return digest.hex()
        }
    }
}

private fun ByteArray.le64(at: Int): Long {
    var r = 0L
    for (i in 7 downTo 0) r = (r shl 8) or (this[at + i].toLong() and 0xff)
    return r
}

private const val HEX = "0123456789abcdef"

fun ByteArray.toHex(): String {
    val out = CharArray(size * 2)
    for (i in indices) {
        val b = this[i].toInt() and 0xff
        out[i * 2] = HEX[b ushr 4]
        out[i * 2 + 1] = HEX[b and 0xf]
    }
    return String(out)
}
