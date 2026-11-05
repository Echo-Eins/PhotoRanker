package org.photoranker.core.upload

import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import mockwebserver3.Dispatcher
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import mockwebserver3.RecordedRequest
import org.photoranker.core.api.Api
import org.photoranker.core.api.Endpoint
import org.photoranker.core.api.JSON
import org.photoranker.core.api.ShootRef
import org.photoranker.core.hash.Blake2b
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Файл в памяти с путём клиента. */
private class MemFile(override val clientPath: String, val bytes: ByteArray) : SourceFile {
    override val size: Long get() = bytes.size.toLong()
    override val mtime: String = "2026-11-06T10:00:00+03:00"
    override val cacheKey: String? = null
    val hash: String = Blake2b.hash128(bytes)
    override fun open(offset: Long): InputStream = ByteArrayInputStream(bytes, offset.toInt(), bytes.size - offset.toInt())
}

/**
 * Сервер загрузки в памяти по SERVER.md, раздел 6: пакеты, куски с Content-Range и
 * продолжением, сверка хэша, закрытие с `missing`. Сбои — по заказу теста.
 */
private class FakeServer : Dispatcher() {
    val received = ConcurrentHashMap<String, ByteArray>()
    val sizes = ConcurrentHashMap<String, Long>()
    val present: MutableSet<String> = ConcurrentHashMap.newKeySet()
    val declared = CopyOnWriteArrayList<JsonObject>()
    val committed = CopyOnWriteArrayList<String>()
    val aborted = CopyOnWriteArrayList<String>()
    val putCount = ConcurrentHashMap<String, AtomicInteger>()
    val batchObjects = ConcurrentHashMap<String, Set<String>>()
    private val batches = AtomicInteger()

    /** Первый кусок этого объекта — 503 (один раз). */
    @Volatile var failOnceFor: String? = null

    /** Второй кусок этого объекта — «потерян»: 409 с принятым смещением (один раз). */
    @Volatile var loseOnceFor: String? = null

    /** Этот объект сервер не принимает — 415. */
    @Volatile var rejectFor: String? = null

    override fun dispatch(request: RecordedRequest): MockResponse {
        val path = request.url.encodedPath
        val method = request.method
        return when {
            method == "POST" && path == "/api/v1/batches" -> declare(request)
            method == "PUT" && path.startsWith("/api/v1/objects/") -> put(path.substringAfterLast('/'), request)
            method == "HEAD" && path.startsWith("/api/v1/objects/") -> head(path.substringAfterLast('/'))
            method == "POST" && path.endsWith("/commit") -> commit(path.removePrefix("/api/v1/batches/").removeSuffix("/commit"))
            method == "DELETE" && path.startsWith("/api/v1/batches/") -> {
                val id = path.substringAfterLast('/')
                aborted.add(id)
                json(200, batchJson(id, "aborted"))
            }
            method == "GET" && path.startsWith("/api/v1/batches/") -> json(200, batchJson(path.substringAfterLast('/'), "open"))
            else -> MockResponse.Builder().code(404).body("""{"error":"нет $method $path"}""").build()
        }
    }

    private fun declare(request: RecordedRequest): MockResponse {
        val body = JSON.parseToJsonElement(request.body!!.utf8()).jsonObject
        declared.add(body)
        val id = "b${batches.incrementAndGet()}"
        val ids = LinkedHashSet<String>()
        for (f in body["files"]!!.jsonArray) {
            val o = f.jsonObject
            val role = o["role"]?.jsonPrimitive?.content ?: "primary"
            if (role != "primary") continue
            val oid = o["blake2b"]!!.jsonPrimitive.content
            sizes[oid] = o["size"]!!.jsonPrimitive.long
            ids.add(oid)
        }
        batchObjects[id] = ids
        return json(200, batchJson(id, "open"))
    }

    private fun objectJson(id: String): JsonObject {
        val size = sizes[id] ?: 0
        val got = received[id]?.size?.toLong() ?: 0
        val state = when {
            id in present -> "present"
            got > 0 -> "partial"
            else -> "needed"
        }
        return buildJsonObject {
            put("state", JsonPrimitive(state))
            put("offset", JsonPrimitive(if (state == "present") size else got))
            put("size", JsonPrimitive(size))
        }
    }

    private fun batchJson(id: String, state: String): JsonObject {
        val ids = batchObjects[id] ?: emptySet()
        return buildJsonObject {
            put(
                "batch",
                buildJsonObject {
                    put("id", JsonPrimitive(id))
                    put("shoot_id", JsonPrimitive("shoot-1"))
                    put("state", JsonPrimitive(if (id in committed) "committed" else state))
                    put("files", JsonPrimitive(ids.size))
                    put("objects", JsonObject(ids.associateWith { objectJson(it) }))
                    put("bytes_total", JsonPrimitive(ids.sumOf { sizes[it] ?: 0 }))
                    put("bytes_needed", JsonPrimitive(ids.filter { it !in present }.sumOf { (sizes[it] ?: 0) - (received[it]?.size ?: 0) }))
                    put("imported", JsonPrimitive(ids.count { it in present }))
                    put("failed", JsonArray(emptyList()))
                },
            )
        }
    }

    private fun put(id: String, request: RecordedRequest): MockResponse {
        val size = sizes[id] ?: return json(409, buildJsonObject { put("error", JsonPrimitive("объект не объявлен")) })
        val n = putCount.getOrPut(id) { AtomicInteger() }.incrementAndGet()
        if (id == rejectFor) return json(415, buildJsonObject { put("error", JsonPrimitive("это не снимок")) })
        if (n == 1 && id == failOnceFor) {
            failOnceFor = null
            return json(503, buildJsonObject { put("error", JsonPrimitive("занят")) })
        }
        val range = Regex("bytes (\\d+)-(\\d+)/(\\d+)").find(request.headers["Content-Range"] ?: "")
            ?: return json(400, buildJsonObject { put("error", JsonPrimitive("нужен Content-Range")) })
        val (s, e, t) = range.destructured.toList().map { it.toLong() }
        val body = request.body!!.toByteArray()
        check(body.size.toLong() == e - s + 1) { "длина тела ${body.size} ≠ ${e - s + 1}" }
        check(t == size) { "в пакете объявлен размер $size, в Content-Range — $t" }
        val got = received[id] ?: ByteArray(0)
        if (s != got.size.toLong()) {
            return MockResponse.Builder().code(409).addHeader("Upload-Offset", got.size.toString())
                .addHeader("Upload-State", if (id in present) "present" else "partial").body("""{"error":"не то смещение"}""").build()
        }
        if (s > 0 && id == loseOnceFor) {
            loseOnceFor = null
            return MockResponse.Builder().code(409).addHeader("Upload-Offset", got.size.toString())
                .addHeader("Upload-State", "partial").body("""{"error":"кусок потерян"}""").build()
        }
        val next = got + body
        received[id] = next
        if (next.size.toLong() == size) {
            if (Blake2b.hash128(next) != id) {
                received.remove(id)
                return json(422, buildJsonObject { put("error", JsonPrimitive("хэш не сошёлся")) })
            }
            present.add(id)
        }
        return MockResponse.Builder().code(200)
            .addHeader("Upload-Offset", next.size.toString())
            .addHeader("Upload-State", if (id in present) "present" else "partial")
            .body(buildJsonObject { put("object", objectJson(id)) }.toString()).build()
    }

    private fun head(id: String): MockResponse {
        val o = objectJson(id)
        return MockResponse.Builder().code(200)
            .addHeader("Upload-Offset", o["offset"]!!.jsonPrimitive.content)
            .addHeader("Upload-State", o["state"]!!.jsonPrimitive.content)
            .addHeader("Upload-Length", o["size"]!!.jsonPrimitive.content).build()
    }

    private fun commit(id: String): MockResponse {
        val ids = batchObjects[id] ?: return json(404, buildJsonObject { put("error", JsonPrimitive("нет пакета")) })
        val missing = ids.filter { it !in present }
        if (missing.isNotEmpty()) {
            return json(409, buildJsonObject { put("error", JsonPrimitive("не все объекты на месте")); put("missing", JsonArray(missing.map { JsonPrimitive(it) })) })
        }
        committed.add(id)
        return json(200, batchJson(id, "committed"))
    }

    private fun json(code: Int, body: JsonObject) =
        MockResponse.Builder().code(code).addHeader("Content-Type", "application/json").body(body.toString()).build()
}

class UploaderTest {
    private val rnd = Random(11)
    private fun bytes(n: Int) = ByteArray(n).also { rnd.nextBytes(it) }
    private val options = Uploader.Options(maxChunk = 1024, minChunk = 128, parallelObjects = 2, portionFiles = 3, portionMs = 50, firstBackoffMs = 10, maxBackoffMs = 40)

    private fun server(): Pair<MockWebServer, FakeServer> {
        val fake = FakeServer()
        val server = MockWebServer()
        server.dispatcher = fake
        server.start()
        return server to fake
    }

    private fun api(server: MockWebServer) = Api(Endpoint(server.url("/").toString().trimEnd('/'), null), "tok")

    @Test
    fun `declares in portions, uploads only the missing, pairs RAW and marks copies`() = runTest {
        val (server, fake) = server()
        server.use {
            val a = MemFile("Camera/a.jpg", bytes(3000))
            val b = MemFile("Camera/b.jpg", bytes(5000))
            val bCopy = MemFile("Backup/b.jpg", b.bytes)
            val cJpg = MemFile("Camera/c.jpg", bytes(1500))
            val cRaw = MemFile("Camera/c.dng", bytes(4000))
            val d = MemFile("Camera/d.jpg", bytes(2000))
            fake.sizes[d.hash] = d.size
            fake.received[d.hash] = d.bytes
            fake.present.add(d.hash)
            val files = listOf(cRaw, a, b, bCopy, cJpg, d)
            val up = Uploader(api(server), files, ShootRef(name = "Съёмка"), options = options)
            val report = up.run()

            assertEquals(emptyList(), report.errors)
            assertEquals("shoot-1", report.shootId)
            assertEquals(6, report.frames)
            assertEquals(1, report.presentBefore)
            assertEquals(a.size + b.size + cJpg.size, report.uploadedBytes)
            for (f in listOf(a, b, cJpg, d)) assertContentEquals(f.bytes, fake.received[f.hash], f.clientPath)
            assertEquals(null, fake.putCount[d.hash], "уже бывшее на сервере не передаётся")
            assertEquals(null, fake.putCount[cRaw.hash], "спутник RAW не объект")

            val decls = fake.declared.flatMap { it["files"]!!.jsonArray.map { f -> f.jsonObject } }
            val byPath = decls.associateBy { it["client_path"]!!.jsonPrimitive.content }
            assertEquals("copy", byPath["Backup/b.jpg"]!!["role"]!!.jsonPrimitive.content)
            assertEquals("raw", byPath["Camera/c.dng"]!!["role"]!!.jsonPrimitive.content)
            assertEquals(cJpg.hash, byPath["Camera/c.dng"]!!["photo"]!!.jsonPrimitive.content)
            assertEquals("primary", byPath["Camera/a.jpg"]!!["role"]!!.jsonPrimitive.content)
            assertEquals("Съёмка", fake.declared.first()["shoot"]!!.jsonObject["name"]!!.jsonPrimitive.content)
            assertTrue(fake.declared.size >= 2, "порции: ${fake.declared.size}")
            assertEquals("shoot-1", fake.declared.last()["shoot"]!!.jsonObject["id"]!!.jsonPrimitive.content, "следующие порции — в ту же съёмку по id")
            assertEquals(fake.declared.size, fake.committed.size)
            assertEquals(Phase.DONE, up.progress.value.phase)
            assertEquals(1f, up.progress.value.fraction)
        }
    }

    @Test
    fun `retries a failed chunk, resumes a partial object and resyncs after a lost chunk`() = runTest {
        val (server, fake) = server()
        server.use {
            val a = MemFile("a.jpg", bytes(2500))
            val b = MemFile("b.jpg", bytes(4096))
            val c = MemFile("c.jpg", bytes(3000))
            fake.failOnceFor = a.hash
            fake.sizes[b.hash] = b.size
            fake.received[b.hash] = b.bytes.copyOf(1500) // докачать с 1500
            fake.loseOnceFor = c.hash
            val up = Uploader(api(server), listOf(a, b, c), ShootRef(name = "s"), options = options)
            val report = up.run()
            assertEquals(emptyList(), report.errors)
            for (f in listOf(a, b, c)) assertContentEquals(f.bytes, fake.received[f.hash], f.clientPath)
            assertEquals(a.size + (b.size - 1500) + c.size, report.uploadedBytes)
            assertTrue(fake.putCount[a.hash]!!.get() >= 4, "повтор после 503 и куски по 1024 → ${fake.putCount[a.hash]}")
            assertEquals(1, fake.committed.size)
        }
    }

    @Test
    fun `a file the server refuses is reported, the rest is committed`() = runTest {
        val (server, fake) = server()
        server.use {
            val good = MemFile("good.jpg", bytes(1200))
            val bad = MemFile("bad.jpg", bytes(900))
            fake.rejectFor = bad.hash
            val up = Uploader(api(server), listOf(good, bad), ShootRef(name = "s"), options = options.copy(portionFiles = 1))
            val report = up.run()
            assertEquals(listOf("bad.jpg"), report.errors.map { it.clientPath })
            assertTrue(report.errors[0].message.contains("не снимок"), report.errors[0].message)
            assertContentEquals(good.bytes, fake.received[good.hash])
            assertEquals(1, fake.committed.size, "порция с хорошим файлом закрыта")
            assertEquals(1, fake.aborted.size, "порция с отвергнутым файлом брошена")
            assertEquals(Phase.DONE, up.progress.value.phase)
        }
    }

    @Test
    fun `cancel before start`() = runTest {
        val (server, _) = server()
        server.use {
            val up = Uploader(api(server), listOf(MemFile("a.jpg", bytes(10))), ShootRef(name = "s"), options = options)
            up.control.cancel()
            val report = up.run()
            assertTrue(report.cancelled)
            assertEquals(Phase.CANCELLED, up.progress.value.phase)
        }
    }

    @Test
    fun `raw companions and copies`() {
        val paths = listOf("DCIM/IMG_1.CR3", "DCIM/IMG_1.JPG", "DCIM/IMG_2.CR3", "DCIM/img_3.jpg", "DCIM/IMG_3.heic", "other/IMG_1.JPG")
        val c = Kinds.rawCompanions(paths)
        assertEquals(mapOf("DCIM/IMG_1.CR3" to "DCIM/IMG_1.JPG"), c)
        assertTrue(Kinds.isPhoto("x/y.HEIC") && Kinds.isRaw("a.dng") && !Kinds.isPhoto("notes.txt"))
    }
}
