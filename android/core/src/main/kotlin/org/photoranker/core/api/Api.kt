package org.photoranker.core.api

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.DeserializationStrategy
import kotlinx.serialization.SerializationStrategy
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.photoranker.core.manifest.Manifest
import java.io.IOException
import java.net.Proxy
import java.time.Duration
import javax.net.ssl.SSLException

/** JSON сервера: незнакомые поля пропускаются — сервер новее приложения бывает. */
val JSON: Json = Json {
    ignoreUnknownKeys = true
    explicitNulls = false
    coerceInputValues = true
    encodeDefaults = true // роль primary и прочие умолчания — явно на проводе
}

private val JSON_TYPE = "application/json; charset=utf-8".toMediaType()
private val OCTETS = "application/octet-stream".toMediaType()

/** Результат куска: принято байт (`Upload-Offset`); 409 — сервер ждёт другое смещение. */
data class ChunkResult(val status: Int, val offset: Long, val state: String?)

/** Манифест с ETag; `manifest == null` — 304, прежний годится. */
data class ManifestFetch(val manifest: Manifest?, val etag: String?)

/**
 * API v1 сервера (docs/SERVER.md): HTTPS с приколотым сертификатом, токен устройства в
 * `Authorization`, `X-PhotoRanker` на изменяющих запросах. Один объект — один сервер; клиент
 * OkHttp общий для всех запросов, включая превью (Coil берёт `http`).
 */
class Api(
    val endpoint: Endpoint,
    val token: String?,
    userAgent: String = "photoranker-core/$VERSION",
    configure: (OkHttpClient.Builder) -> Unit = {},
) {
    val trust: PinnedTrust? = if (endpoint.isHttps) PinnedTrust(endpoint.fingerprint) else null

    val http: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(Duration.ofSeconds(10))
        .readTimeout(Duration.ofSeconds(90))
        .writeTimeout(Duration.ofSeconds(120))
        .proxy(Proxy.NO_PROXY) // домашняя сеть: системный прокси увёл бы запросы наружу
        .apply {
            trust?.let {
                sslSocketFactory(it.socketFactory(), it)
                // имя в сертификате не проверяется: сервер узнаётся по отпечатку
                hostnameVerifier { _, _ -> true }
            }
            addInterceptor { chain ->
                val b = chain.request().newBuilder().header("User-Agent", userAgent)
                token?.let { t -> b.header("Authorization", "Bearer $t") }
                if (chain.request().method !in SAFE) b.header("X-PhotoRanker", "1")
                chain.proceed(b.build())
            }
            configure(this)
        }
        .build()

    fun withToken(token: String?): Api = Api(endpoint, token)

    fun url(path: String): String = endpoint.url + path

    // -- система и сопряжение --

    suspend fun health(): Health = get("/api/v1/health", Health.serializer())

    suspend fun server(): ServerInfo = get("/api/v1/server", ServerInfo.serializer())

    suspend fun pair(code: String, deviceName: String): Paired {
        val body = buildJsonObject {
            put("code", JsonPrimitive(code))
            put("name", JsonPrimitive(deviceName))
            put("kind", JsonPrimitive("app"))
        }
        return post("/api/v1/pair", JsonObject.serializer(), body, Paired.serializer())
    }

    suspend fun revoke(deviceId: String) {
        call(request("DELETE", "/api/v1/devices/$deviceId", EMPTY)) {}
    }

    // -- съёмки и манифест --

    suspend fun shoots(): List<ShootSummary> = get("/api/v1/shoots", ShootsOut.serializer()).shoots

    suspend fun manifest(shootId: String, since: Long? = null, etag: String? = null): ManifestFetch {
        var path = "/api/v1/shoots/$shootId/manifest?format=json"
        if (since != null) path += "&since=$since"
        val b = Request.Builder().url(url(path))
        etag?.let { b.header("If-None-Match", it) }
        return call(b.build()) { r ->
            if (r.code == 304) ManifestFetch(null, etag)
            else ManifestFetch(JSON.decodeFromString(Manifest.serializer(), r.body.string()), r.header("ETag"))
        }
    }

    suspend fun decide(shootId: String, items: List<DecisionIn>): DecisionsOut {
        val body = buildJsonObject { put("items", JsonArray(items.map { it.toJson() })) }
        return put("/api/v1/shoots/$shootId/decisions", JsonObject.serializer(), body, DecisionsOut.serializer())
    }

    suspend fun feedback(shootId: String, item: FeedbackIn): JsonObject =
        post("/api/v1/shoots/$shootId/feedback", FeedbackIn.serializer(), item, JsonObject.serializer())

    suspend fun analyze(shootId: String, params: AnalyzeIn = AnalyzeIn()): Job =
        post("/api/v1/shoots/$shootId/analyze", AnalyzeIn.serializer(), params, JobOut.serializer()).job

    // -- задания --

    suspend fun jobs(): List<Job> = get("/api/v1/jobs", JobsOut.serializer()).jobs

    suspend fun job(id: Long): Job = get("/api/v1/jobs/$id", JobOut.serializer()).job

    // -- загрузка --

    suspend fun declare(batch: BatchIn): Batch =
        post("/api/v1/batches", BatchIn.serializer(), batch, BatchOut.serializer()).batch

    suspend fun batch(id: String): Batch = get("/api/v1/batches/$id", BatchOut.serializer()).batch

    suspend fun openBatches(): List<Batch> = get("/api/v1/batches?state=open", BatchesOut.serializer()).batches

    suspend fun commit(batchId: String): Batch =
        call(request("POST", "/api/v1/batches/$batchId/commit", EMPTY)) { r ->
            JSON.decodeFromString(BatchOut.serializer(), r.body.string()).batch
        }

    suspend fun abort(batchId: String): Batch =
        call(request("DELETE", "/api/v1/batches/$batchId", EMPTY)) { r ->
            JSON.decodeFromString(BatchOut.serializer(), r.body.string()).batch
        }

    /** Сколько байт объекта сервер уже принял (HEAD). */
    suspend fun objectStatus(objectId: String): ObjectState =
        call(request("HEAD", "/api/v1/objects/$objectId", null)) { r ->
            ObjectState(
                state = r.header("Upload-State") ?: "needed",
                offset = r.header("Upload-Offset")?.toLongOrNull() ?: 0,
                size = r.header("Upload-Length")?.toLongOrNull(),
            )
        }

    /**
     * Кусок объекта: байты `start until start+length` из `total`. 409 — не ошибка, а другое
     * ожидаемое смещение (`Upload-Offset`): продолжать с него.
     */
    suspend fun putChunk(objectId: String, start: Long, total: Long, data: ByteArray, length: Int): ChunkResult {
        val end = start + length
        val range = if (length == 0) "bytes */$total" else "bytes $start-${end - 1}/$total"
        val request = Request.Builder()
            .url(url("/api/v1/objects/$objectId"))
            .header("Content-Range", range)
            .put(data.toRequestBody(OCTETS, 0, length))
            .build()
        return withContext(Dispatchers.IO) {
            val call = http.newCall(request)
            val response = try {
                call.execute()
            } catch (e: IOException) {
                throw network(e)
            }
            response.use { r ->
                val offset = r.header("Upload-Offset")?.toLongOrNull()
                when {
                    r.isSuccessful -> ChunkResult(r.code, offset ?: end, r.header("Upload-State"))
                    r.code == 409 && offset != null -> ChunkResult(409, offset, r.header("Upload-State"))
                    else -> throw httpError(r)
                }
            }
        }
    }

    // -- события --

    /** Открытый поток SSE; читать через [Sse.read]. Закрыть — `Response.close()`. */
    fun openEvents(lastId: String?): Pair<Call, Response> {
        val b = Request.Builder().url(url("/api/v1/events")).header("Accept", "text/event-stream")
        lastId?.let { b.header("Last-Event-ID", it) }
        // пульс каждые 15 с: чтение без ответа дольше — соединение мертво
        val client = http.newBuilder().readTimeout(Duration.ofSeconds(45)).build()
        val call = client.newCall(b.build())
        val response = try {
            call.execute()
        } catch (e: IOException) {
            throw network(e)
        }
        if (!response.isSuccessful) response.use { throw httpError(it) }
        return call to response
    }

    // -- изображения --

    fun previewUrl(photoId: String, max: Int): String = url("/api/v1/photos/$photoId/preview?max=$max")

    fun originalUrl(photoId: String): String = url("/api/v1/photos/$photoId/original")

    // -- общее --

    private fun request(method: String, path: String, body: RequestBody?): Request =
        Request.Builder().url(url(path)).method(method, body).build()

    private suspend fun <T> get(path: String, out: DeserializationStrategy<T>): T =
        call(request("GET", path, null)) { JSON.decodeFromString(out, it.body.string()) }

    private suspend fun <B, T> post(path: String, inS: SerializationStrategy<B>, body: B, out: DeserializationStrategy<T>): T =
        call(request("POST", path, JSON.encodeToString(inS, body).toRequestBody(JSON_TYPE))) {
            JSON.decodeFromString(out, it.body.string())
        }

    private suspend fun <B, T> put(path: String, inS: SerializationStrategy<B>, body: B, out: DeserializationStrategy<T>): T =
        call(request("PUT", path, JSON.encodeToString(inS, body).toRequestBody(JSON_TYPE))) {
            JSON.decodeFromString(out, it.body.string())
        }

    private suspend fun <T> call(request: Request, read: (Response) -> T): T = withContext(Dispatchers.IO) {
        val response = try {
            http.newCall(request).execute()
        } catch (e: IOException) {
            throw network(e)
        }
        response.use { r ->
            if (!r.isSuccessful && r.code != 304) throw httpError(r)
            read(r)
        }
    }

    private fun network(e: IOException): ApiError {
        // отказ прикола приходит как ошибка соединения: ищем свой текст по причинам и
        // подавленным исключениям (OkHttp пробует адреса параллельно и отдаёт первое)
        if (mentionsPinning(e, 0)) return ApiError.Pinning()
        if (trust?.rejected == true) return ApiError.Pinning()
        if (e is SSLException && trust?.seen != null && endpoint.fingerprint != null) return ApiError.Pinning()
        return ApiError.Network(describe(e), e)
    }

    private fun mentionsPinning(t: Throwable, depth: Int): Boolean {
        if (depth > 8) return false
        if (t.message?.contains(PinnedTrust.PINNING) == true) return true
        if (t.suppressed.any { mentionsPinning(it, depth + 1) }) return true
        return t.cause?.let { it !== t && mentionsPinning(it, depth + 1) } == true
    }

    companion object {
        const val VERSION = "0.1.0"
        private val SAFE = setOf("GET", "HEAD", "OPTIONS")
        private val EMPTY: RequestBody = ByteArray(0).toRequestBody(null)

        /** Текст ошибки сервера: `{error}` — свой, `{detail}` — FastAPI (валидация). */
        fun httpError(r: Response): ApiError.Http {
            val text = runCatching { r.body.string() }.getOrDefault("")
            val obj = runCatching { JSON.parseToJsonElement(text).jsonObject }.getOrNull()
            val message = obj?.get("error")?.jsonPrimitive?.contentOrNull
                ?: obj?.get("detail")?.let { d ->
                    (d as? JsonPrimitive)?.contentOrNull ?: d.toString().take(300)
                }
                ?: text.take(300).ifBlank { "HTTP ${r.code}" }
            return ApiError.Http(r.code, message, obj)
        }

        fun describe(e: IOException): String {
            val m = e.message ?: e.javaClass.simpleName
            return when {
                e is java.net.UnknownHostException -> "сервер не найден: $m"
                e is java.net.ConnectException -> "нет соединения с сервером"
                e is java.net.SocketTimeoutException -> "сервер не отвечает"
                else -> m
            }
        }

        /**
         * Сервер по адресу без сопряжения: здоровье и отпечаток сертификата — показать
         * человеку для сверки с экраном сервера перед сопряжением.
         */
        suspend fun probe(url: String): Probe {
            val api = Api(Endpoint(url, null), null)
            val health = api.health()
            return Probe(health, api.trust?.seen)
        }
    }
}

data class Probe(val health: Health, val fingerprint: String?)
