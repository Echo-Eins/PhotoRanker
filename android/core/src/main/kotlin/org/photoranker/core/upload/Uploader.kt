package org.photoranker.core.upload

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.selects.onTimeout
import kotlinx.coroutines.selects.select
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.Batch
import org.photoranker.core.api.BatchIn
import org.photoranker.core.api.FileDecl
import org.photoranker.core.api.ShootRef
import org.photoranker.core.hash.Blake2b
import java.io.EOFException
import java.io.IOException
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.min

/** Пауза и отмена загрузки из интерфейса. */
class Control {
    private val paused = MutableStateFlow(false)

    @Volatile
    var isCancelled: Boolean = false
        private set

    internal var job: Job? = null

    val isPaused: Boolean get() = paused.value

    fun pause() {
        paused.value = true
    }

    fun resume() {
        paused.value = false
    }

    /** Остановить: текущие куски обрываются, принятое сервером остаётся. */
    fun cancel() {
        isCancelled = true
        paused.value = false
        job?.cancel(CancellationException("отменено"))
    }

    /** Ждать, пока не снимут паузу. */
    suspend fun gate() {
        if (paused.value) paused.first { !it }
    }
}

/** Остановка с причиной: нет места, токен отозван, сертификат не тот. */
class UploadStopped(message: String) : Exception(message)

/**
 * Импорт источника на сервер (SERVER.md, раздел 6; DESKTOP.md, раздел 5): хэши в 2 потока с
 * кэшем → пакеты порциями по мере хэширования (первые кадры сервер считает через секунды)
 * → недостающие объекты кусками с продолжением с принятого байта → закрытие порции.
 *
 * Сетевые ошибки повторяются бесконечно с паузой 1, 2, 4… до 60 с (связь пропала —
 * ждём, пока вернётся), до «Отмены»; ошибка файла (сервер не принял тип, хэш не сошёлся)
 * — строка отчёта, остальные идут дальше; 507 — нет места: пауза с причиной.
 */
class Uploader(
    private val api: Api,
    private val files: List<SourceFile>,
    private val shoot: ShootRef,
    private val cache: HashCache = HashCache.None,
    private val options: Options = Options(),
) {
    data class Options(
        /** Наибольший кусок; после обрыва — вчетверо меньше, после удачи — вдвое больше. */
        val maxChunk: Int = 8 shl 20,
        val minChunk: Int = 64 shl 10,
        val parallelObjects: Int = 3,
        val hashThreads: Int = 2,
        val portionFiles: Int = 500,
        val portionMs: Long = 10_000,
        val maxBackoffMs: Long = 60_000,
        val firstBackoffMs: Long = 1_000,
    )

    private val _progress = MutableStateFlow(Progress(files = files.size))
    val progress: StateFlow<Progress> = _progress
    val control = Control()

    private val speed = SpeedMeter()
    private val waiting = AtomicInteger(0)

    @Volatile
    private var basePhase = Phase.HASHING

    @Volatile
    private var chunk = options.maxChunk

    @Volatile
    private var shootId: String? = shoot.id

    private val portions = Mutex()
    private val open = HashMap<String, Portion>() // batchId → порция
    private val objectPortion = HashMap<String, String>() // objectId → batchId
    private val failed = HashSet<String>() // объекты, которые сервер не примет

    private class Portion(val batchId: String, val remaining: MutableSet<String>, val files: List<FileDecl>)

    private class ObjectTask(val id: String, val size: Long, val offset: Long, val file: SourceFile)

    private class Hashed(val file: SourceFile, val hash: String)

    suspend fun run(): Report {
        control.job = currentCoroutineContext().job
        try {
            if (control.isCancelled) throw CancellationException("отменено")
            coroutineScope { work() }
            basePhase = Phase.DONE
            publish { copy(message = null) }
        } catch (e: CancellationException) {
            if (!control.isCancelled) throw e
            basePhase = Phase.CANCELLED
            publish { copy(message = "остановлено") }
        } catch (e: UploadStopped) {
            basePhase = Phase.FAILED
            publish { copy(message = e.message) }
        } catch (e: ApiError) {
            basePhase = Phase.FAILED
            publish { copy(message = e.message) }
        }
        val p = _progress.value
        return Report(
            shootId = p.shootId,
            batches = p.batches,
            frames = p.declared,
            uploadedBytes = p.bytesSent,
            presentBefore = p.present,
            errors = p.errors,
            cancelled = p.phase == Phase.CANCELLED,
        )
    }

    private suspend fun CoroutineScope.work() {
        val companions = Kinds.rawCompanions(files.map { it.clientPath })
        // спутники хэшируются после основных: их объявление ждёт хэш основного
        val ordered = files.sortedBy { if (it.clientPath in companions) 1 else 0 }
        val toHash = Channel<SourceFile>(options.hashThreads * 2)
        val hashed = Channel<Hashed>(Channel.UNLIMITED)
        val toUpload = Channel<ObjectTask>(Channel.UNLIMITED)

        val feeder = launch {
            for (f in ordered) toHash.send(f)
            toHash.close()
        }
        val hashers = List(options.hashThreads) {
            launch(Dispatchers.IO) {
                for (f in toHash) {
                    control.gate()
                    val h = hashOf(f) ?: continue
                    hashed.send(Hashed(f, h))
                    publish { copy(hashed = this.hashed + 1) }
                }
            }
        }
        launch {
            feeder.join()
            hashers.forEach { it.join() }
            hashed.close()
        }
        val uploaders = List(options.parallelObjects) {
            launch {
                for (task in toUpload) {
                    uploadObject(task)
                    objectDone(task.id)
                }
            }
        }
        declareLoop(hashed, toUpload, companions)
        basePhase = Phase.UPLOADING
        publish { this }
        toUpload.close()
        uploaders.forEach { it.join() }
        // всё, что не закрылось по ходу (ошибки файлов), — последняя попытка
        val rest = portions.withLock { open.values.toList() }
        for (p in rest) commitPortion(p)
    }

    private fun hashOf(f: SourceFile): String? {
        val key = f.cacheKey
        key?.let { cache.get(it) }?.let { return it }
        return try {
            val h = Blake2b.hash128(f.open())
            key?.let { cache.put(it, h) }
            h
        } catch (e: IOException) {
            fileError(f.clientPath, "не читается: ${e.message ?: e.javaClass.simpleName}")
            null
        }
    }

    /** Порции: до [Options.portionFiles] файлов или [Options.portionMs] от первого в порции. */
    @OptIn(kotlinx.coroutines.ExperimentalCoroutinesApi::class)
    private suspend fun declareLoop(hashed: Channel<Hashed>, toUpload: Channel<ObjectTask>, companions: Map<String, String>) {
        val hashes = HashMap<String, String>() // путь → хэш (для спутников)
        val seenPrimary = HashMap<String, SourceFile>() // хэш → первый файл с ним
        val heldRaws = ArrayList<Hashed>() // спутники, чей основной ещё не хэширован
        var portion = ArrayList<Hashed>()
        var portionStart = 0L
        var closed = false
        while (!closed) {
            val item: Hashed? = if (portion.isEmpty()) {
                hashed.receiveCatching().getOrNull().also { if (it == null) closed = true }
            } else {
                val left = portionStart + options.portionMs - System.currentTimeMillis()
                if (left <= 0) null
                else select {
                    hashed.onReceiveCatching { r -> r.getOrNull().also { if (it == null) closed = true } }
                    onTimeout(left) { null }
                }
            }
            if (item != null) {
                if (portion.isEmpty()) portionStart = System.currentTimeMillis()
                hashes[item.file.clientPath] = item.hash
                portion.add(item)
            }
            val due = closed || portion.size >= options.portionFiles ||
                (portion.isNotEmpty() && System.currentTimeMillis() - portionStart >= options.portionMs)
            if (!due) continue
            // спутники без хэша основного держим до следующей порции; в конце — сами себе кадр
            val ready = ArrayList<Hashed>()
            val batch = portion + heldRaws
            heldRaws.clear()
            for (h in batch) {
                val primary = companions[h.file.clientPath]
                if (primary != null && hashes[primary] == null && !closed) heldRaws.add(h) else ready.add(h)
            }
            portion = ArrayList()
            if (ready.isEmpty()) continue
            val decls = ready.map { h ->
                val primary = companions[h.file.clientPath]?.let { hashes[it] }
                val role = when {
                    primary != null -> "raw"
                    seenPrimary.containsKey(h.hash) -> "copy"
                    else -> {
                        seenPrimary[h.hash] = h.file
                        "primary"
                    }
                }
                FileDecl(h.file.clientPath, h.file.size, h.file.mtime, h.hash, role, primary)
            }
            declarePortion(decls, seenPrimary, toUpload)
        }
    }

    private suspend fun declarePortion(decls: List<FileDecl>, filesByHash: Map<String, SourceFile>, toUpload: Channel<ObjectTask>) {
        val ref = shootId?.let { ShootRef(id = it) } ?: shoot
        val batch = retrying("объявление пакета") { api.declare(BatchIn(ref, decls)) }
        shootId = batch.shootId
        val remaining = HashSet<String>()
        var present = 0
        var bytesPresent = 0L
        var bytesTotal = 0L
        val tasks = ArrayList<ObjectTask>()
        for ((id, st) in batch.objects) {
            val size = st.size ?: filesByHash[id]?.size ?: 0
            bytesTotal += size
            if (st.present) {
                present++
                bytesPresent += size
                continue
            }
            val file = filesByHash[id]
            if (file == null) {
                fileError(id, "сервер ждёт объект, которого нет среди файлов")
                continue
            }
            remaining.add(id)
            tasks.add(ObjectTask(id, size, if (st.state == "partial") st.offset else 0, file))
        }
        for (f in batch.failed) fileError(f.clientPath, "сервер не смог прочитать файл: ${f.error}")
        val portion = Portion(batch.id, remaining, decls)
        portions.withLock {
            open[batch.id] = portion
            for (id in remaining) objectPortion[id] = batch.id
        }
        publish {
            copy(
                shootId = batch.shootId,
                declared = declared + decls.size,
                objectsTotal = objectsTotal + remaining.size,
                present = this.present + present,
                bytesTotal = this.bytesTotal + bytesTotal,
                bytesPresent = this.bytesPresent + bytesPresent,
                batches = batches + batch.id,
            )
        }
        if (remaining.isEmpty()) commitPortion(portion) else for (t in tasks) toUpload.send(t)
    }

    private suspend fun uploadObject(task: ObjectTask) {
        var offset = task.offset
        var delayMs = options.firstBackoffMs
        while (offset < task.size) {
            control.gate()
            val len = min(chunk.toLong(), task.size - offset).toInt()
            val data = try {
                readAt(task.file, offset, len)
            } catch (e: IOException) {
                fileError(task.file.clientPath, "не читается: ${e.message ?: e.javaClass.simpleName}")
                return
            }
            val result = try {
                api.putChunk(task.id, offset, task.size, data, len)
            } catch (e: ApiError) {
                when {
                    e.status == 507 -> {
                        // нет места на сервере: встать с причиной, «продолжить» — после очистки
                        publish { copy(message = "на сервере нет места: ${e.message}") }
                        control.pause()
                        continue
                    }
                    e.unauthorized -> throw UploadStopped("сервер больше не узнаёт это устройство — нужно сопряжение заново")
                    e is ApiError.Pinning -> throw UploadStopped(e.message ?: "сертификат сервера не тот")
                    e.status in FILE_ERRORS -> {
                        fileError(task.file.clientPath, e.message ?: "сервер не принял файл")
                        portions.withLock { failed.add(task.id) }
                        return
                    }
                    e.transient -> {
                        chunk = max(options.minChunk, chunk / 4)
                        waitBackoff("загрузка: ${e.message}", delayMs)
                        delayMs = min(delayMs * 2, options.maxBackoffMs)
                        // где сервер остановился — по его слову, а не по своей памяти
                        runCatching { api.objectStatus(task.id) }.getOrNull()?.let { st ->
                            if (st.present) return
                            if (st.offset < offset) addSent(st.offset - offset)
                            offset = st.offset
                        }
                        continue
                    }
                    else -> throw e
                }
            }
            when (result.status) {
                409 -> {
                    // сервер принял другое число байт (обрыв посреди прошлого куска) или
                    // объект идёт в другом соединении: продолжить с его места
                    if (result.offset > offset) addSent(result.offset - offset)
                    if (result.offset == offset) delay(2_000)
                    offset = result.offset
                    if (result.state == "present") return
                }
                else -> {
                    addSent(result.offset - offset)
                    offset = result.offset
                    delayMs = options.firstBackoffMs
                    chunk = min(options.maxChunk, chunk * 2)
                    if (result.state == "present") return
                }
            }
        }
    }

    private suspend fun objectDone(id: String) {
        val portion = portions.withLock {
            val batchId = objectPortion.remove(id) ?: return
            val p = open[batchId] ?: return
            p.remaining.remove(id)
            publish { copy(objectsDone = objectsDone + 1) }
            if (p.remaining.isEmpty() || p.remaining.all { it in failed }) p else null
        } ?: return
        commitPortion(portion)
    }

    /**
     * Закрыть порцию: сервер требует все объекты на месте (409 со списком `missing`). Объекты,
     * которые он не принял (ошибки файлов), на месте не будут никогда — такую порцию бросаем:
     * загруженные кадры в съёмке остаются, пересчёт серий сервер ставит и при отмене пакета.
     */
    private suspend fun commitPortion(portion: Portion) {
        var attempts = 0
        while (true) {
            try {
                val committed = retrying("закрытие пакета") { api.commit(portion.batchId) }
                for (f in committed.failed) fileError(f.clientPath, "сервер не смог прочитать файл: ${f.error}")
                portions.withLock { open.remove(portion.batchId) }
                return
            } catch (e: ApiError.Http) {
                if (e.status != 409) throw e
                val missing = runCatching { api.batch(portion.batchId) }.getOrNull()
                    ?.objects?.filterValues { !it.present }?.keys ?: emptySet()
                val onlyFailed = portions.withLock { missing.all { it in failed } }
                if (onlyFailed || ++attempts >= 5) {
                    retrying("отмена пакета") { api.abort(portion.batchId) }
                    portions.withLock { open.remove(portion.batchId) }
                    if (!onlyFailed) fileError(portion.batchId, "сервер не дождался объектов: ${missing.take(3)}")
                    return
                }
                delay(2_000) // объекты ещё проверяются сервером
            }
        }
    }

    private suspend fun <T> retrying(what: String, block: suspend () -> T): T {
        var delayMs = options.firstBackoffMs
        while (true) {
            control.gate()
            try {
                return block()
            } catch (e: ApiError) {
                when {
                    e.unauthorized -> throw UploadStopped("сервер больше не узнаёт это устройство — нужно сопряжение заново")
                    e is ApiError.Pinning -> throw UploadStopped(e.message ?: "сертификат сервера не тот")
                    e.status == 507 -> throw UploadStopped("на сервере нет места: ${e.message}")
                    !e.transient -> throw e
                }
                waitBackoff("$what: ${e.message}", delayMs)
                delayMs = min(delayMs * 2, options.maxBackoffMs)
            }
        }
    }

    private suspend fun waitBackoff(text: String, delayMs: Long) {
        waiting.incrementAndGet()
        publish { copy(message = "$text — повтор через ${delayMs / 1000.0} с") }
        try {
            delay(delayMs)
        } finally {
            waiting.decrementAndGet()
            publish { copy(message = null) }
        }
    }

    private fun addSent(delta: Long) {
        if (delta > 0) speed.add(delta)
        publish { copy(bytesSent = bytesSent + delta) }
    }

    private fun fileError(path: String, message: String) {
        publish { copy(errors = errors + FileError(path, message)) }
    }

    private fun publish(change: Progress.() -> Progress) {
        _progress.update { p ->
            val next = p.change()
            val bps = speed.bytesPerSecond()
            val phase = when {
                basePhase == Phase.DONE || basePhase == Phase.CANCELLED || basePhase == Phase.FAILED -> basePhase
                control.isPaused -> Phase.PAUSED
                waiting.get() > 0 -> Phase.WAITING
                else -> basePhase
            }
            val eta = if (bps > 1 && phase == Phase.UPLOADING) (next.bytesRemaining / bps).toLong() else null
            next.copy(phase = phase, speed = bps, etaSeconds = eta, shootId = next.shootId ?: shootId)
        }
    }

    companion object {
        private val FILE_ERRORS = setOf(400, 413, 415, 422)

        /** Ровно `len` байт файла с `offset`. */
        suspend fun readAt(file: SourceFile, offset: Long, len: Int): ByteArray = withContext(Dispatchers.IO) {
            val buf = ByteArray(len)
            file.open(offset).use { input ->
                var got = 0
                while (got < len) {
                    val n = input.read(buf, got, len - got)
                    if (n < 0) throw EOFException("файл короче объявленного: ${file.clientPath}")
                    got += n
                }
            }
            buf
        }

        /**
         * После перезапуска приложения: незакрытые пакеты этого устройства на сервере — где
         * всё на месте, закрыть; прочие бросить (принятое остаётся и при новом импорте будет
         * `present`). Возвращает (закрыто, брошено).
         */
        suspend fun settleOpenBatches(api: Api): Pair<Int, Int> {
            var committed = 0
            var aborted = 0
            for (b in api.openBatches()) {
                if (b.bytesNeeded == 0L && b.objects.values.all { it.present }) {
                    runCatching { api.commit(b.id) }.onSuccess { committed++ }.onFailure { aborted += abortQuietly(api, b) }
                } else {
                    aborted += abortQuietly(api, b)
                }
            }
            return committed to aborted
        }

        private suspend fun abortQuietly(api: Api, b: Batch): Int =
            runCatching { api.abort(b.id) }.fold({ 1 }, { 0 })
    }
}
