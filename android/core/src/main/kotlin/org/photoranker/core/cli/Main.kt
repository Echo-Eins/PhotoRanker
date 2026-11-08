package org.photoranker.core.cli

import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.Endpoint
import org.photoranker.core.api.ShootRef
import org.photoranker.core.api.events
import org.photoranker.core.api.fingerprintText
import org.photoranker.core.manifest.Order
import org.photoranker.core.pair.PairLink
import org.photoranker.core.pair.Pairing
import org.photoranker.core.upload.FileSource
import org.photoranker.core.upload.Phase
import org.photoranker.core.upload.Uploader
import java.io.File
import java.time.OffsetDateTime
import kotlin.system.exitProcess

/**
 * Та же логика командами — для сквозных проверок без телефона (как `photoranker-desktop`
 * у приложения на ПК). Токен — в переменной окружения PHOTORANKER_TOKEN, отпечаток — в
 * PHOTORANKER_FINGERPRINT.
 *
 *   photoranker-core probe https://host:8767
 *   photoranker-core pair https://host:8767 <fp> <code> [имя]      → JSON {server, token}
 *   photoranker-core pair-link "photoranker://pair?..." [имя]
 *   photoranker-core import https://host:8767 <папка> <имя съёмки> [--wait]
 *   photoranker-core manifest https://host:8767 <shoot_id>
 *   photoranker-core events https://host:8767
 *   photoranker-core trace https://host:8767 <shoot_id> <photo_id>   → шаги выбора кадра
 *   photoranker-core journal https://host:8767 <shoot_id>            → хроника съёмки
 */
fun main(args: Array<String>) {
    if (args.isEmpty()) usage()
    val pretty = Json { prettyPrint = true; encodeDefaults = true }
    try {
        runBlocking {
            when (args[0]) {
                "probe" -> {
                    val p = Api.probe(Endpoint.normalize(arg(args, 1)))
                    println("${p.health.name} ${p.health.version} ${p.health.status}")
                    p.fingerprint?.let { println("отпечаток: ${fingerprintText(it)}") }
                }
                "pair" -> {
                    val (server, token) = Pairing.pair(arg(args, 1), arg(args, 2), arg(args, 3), args.getOrNull(4) ?: "photoranker-core", now())
                    println(pretty.encodeToString(Out.serializer(), Out(server, token)))
                }
                "pair-link" -> {
                    val link = PairLink.parse(arg(args, 1))
                    val (server, token) = Pairing.pairByLink(link, args.getOrNull(2) ?: "photoranker-core", now())
                    println(pretty.encodeToString(Out.serializer(), Out(server, token)))
                }
                "import" -> {
                    val api = api(arg(args, 1))
                    val folder = File(arg(args, 2))
                    val name = arg(args, 3)
                    val wait = "--wait" in args
                    val files = FileSource.scan(folder)
                    System.err.println("файлов: ${files.size}")
                    val up = Uploader(api, files, ShootRef(name = name))
                    val printer = launch {
                        up.progress.takeWhile { !it.finished }.collect { p ->
                            System.err.println("${p.phase} хэш ${p.hashed}/${p.files} объявлено ${p.declared} объектов ${p.objectsDone}/${p.objectsTotal} байт ${p.bytesSent}/${p.bytesTotal - p.bytesPresent} ${p.message ?: ""}")
                        }
                    }
                    val report = up.run()
                    printer.cancel()
                    println(pretty.encodeToString(org.photoranker.core.upload.Report.serializer(), report))
                    if (wait && report.shootId != null) waitAnalysis(api, report.shootId)
                    if (report.errors.isNotEmpty()) exitProcess(2)
                }
                "manifest" -> {
                    val api = api(arg(args, 1))
                    val m = api.manifest(arg(args, 2)).manifest!!
                    println("ревизия ${m.revision}, кадров ${m.photos.size}, групп ${m.groups.size}")
                    for (b in Order.blocks(m)) {
                        println(if (b.seriesId == null) "— одиночный" else "— серия ${b.name ?: b.seriesId} (${b.size})")
                        for (p in b.photos) {
                            println("    ${p.decision.value.padEnd(9)} ${p.decision.rating.toString().padStart(2)} ${p.fileName.padEnd(24)} ${p.decision.system?.reason ?: ""}")
                        }
                    }
                }
                "trace" -> {
                    val t = api(arg(args, 1)).trace(arg(args, 2), arg(args, 3))
                    println("${t.name} · ревизия ${t.revision}")
                    for (j in t.jobs) println("сейчас: ${j.kindText} ${j.message}")
                    for (s in t.steps) println("${s.stage.padEnd(10)} ${s.status.padEnd(8)} ${s.actor}: ${s.summary}")
                    t.result?.let { println("итог: ${it.text} (${it.source})") }
                }
                "journal" -> {
                    val j = api(arg(args, 1)).journal(arg(args, 2))
                    val s = j.summary
                    println("кадров ${s.photos}, видели ${s.perceived}, нейросетей ${s.observers}, серий ${s.series ?: "—"}, сомнений ${s.disputed}, консультант ${s.accepted}/${s.consulted}, человек ${s.human}")
                    for (e in j.entries) println("${e.at.take(19)} ${e.actor}: ${e.text}")
                }
                "events" -> {
                    val api = api(arg(args, 1))
                    api.events().collect { e -> println("${e.id ?: "-"} ${e.type} ${e.data}") }
                }
                else -> usage()
            }
        }
    } catch (e: ApiError) {
        System.err.println("ошибка: ${e.message}")
        exitProcess(1)
    } catch (e: org.photoranker.core.pair.PairError) {
        System.err.println("ошибка: ${e.message}")
        exitProcess(1)
    }
}

@kotlinx.serialization.Serializable
private data class Out(val server: org.photoranker.core.pair.PairedServer, val token: String)

private fun api(url: String): Api {
    val token = System.getenv("PHOTORANKER_TOKEN")
    val fp = System.getenv("PHOTORANKER_FINGERPRINT")
    val normalized = Endpoint.normalize(url)
    val endpoint = Endpoint(normalized, fp?.lowercase())
    if (endpoint.isHttps && fp == null) {
        System.err.println("нужен PHOTORANKER_FINGERPRINT (отпечаток сертификата сервера)")
        exitProcess(1)
    }
    return Api(endpoint, token)
}

private suspend fun waitAnalysis(api: Api, shootId: String) {
    // ждём, пока у съёмки не останется незаконченных заданий; события — по SSE
    api.events().takeWhile { e ->
        if (e.type != "job") return@takeWhile true
        val job = e.data.jsonObject
        val state = job["state"]?.jsonPrimitive?.content
        val kind = job["kind"]?.jsonPrimitive?.content
        val sid = job["shoot_id"]?.jsonPrimitive?.content
        System.err.println("задание $kind $state ${job["done"]}/${job["total"]} ${job["message"] ?: ""}")
        !(sid == shootId && kind == "analyze" && state == "done")
    }.collect()
}

private fun arg(args: Array<String>, i: Int): String = args.getOrNull(i) ?: usage()

private fun now(): String = OffsetDateTime.now().toString()

private fun usage(): Nothing {
    System.err.println("команды: probe | pair | pair-link | import | manifest | trace | journal | events (см. Main.kt)")
    exitProcess(64)
}
