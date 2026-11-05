package org.photoranker.app.ui.pair

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import org.photoranker.app.Graph
import org.photoranker.core.api.Api
import org.photoranker.core.api.ApiError
import org.photoranker.core.api.Endpoint
import org.photoranker.core.pair.PairError
import org.photoranker.core.pair.PairLink
import org.photoranker.core.pair.Pairing
import java.time.OffsetDateTime

class PairViewModel(private val graph: Graph) : ViewModel() {
    data class Probe(val name: String, val version: String, val fingerprint: String)

    data class State(
        val url: String = "",
        val code: String = "",
        val deviceName: String = "",
        /** Отпечаток, которому уже можно верить (QR, mDNS, подтверждение человека). */
        val fingerprint: String? = null,
        /** Сервер по адресу ответил: показать отпечаток на сверку. */
        val probe: Probe? = null,
        val busy: Boolean = false,
        val error: String? = null,
        val pairedId: String? = null,
    ) {
        val canConnect: Boolean get() = url.isNotBlank() && PairLink.validCode(code.trim())
    }

    private val _state = MutableStateFlow(State(deviceName = graph.deviceName))
    val state: StateFlow<State> = _state

    fun setUrl(url: String) = _state.update { it.copy(url = url, probe = null, fingerprint = null, error = null) }
    fun setCode(code: String) = _state.update { it.copy(code = code.filter { c -> c.isDigit() }.take(6), error = null) }
    fun setDeviceName(name: String) = _state.update { it.copy(deviceName = name) }
    fun setError(text: String) = _state.update { it.copy(error = text) }

    /** Ссылка из QR: адрес, код и отпечаток — сразу сопряжение, адреса из ссылки по очереди. */
    fun useLink(text: String) {
        val link = try {
            PairLink.parse(text)
        } catch (e: PairError) {
            _state.update { it.copy(error = e.message) }
            return
        }
        _state.update { it.copy(code = link.code, fingerprint = link.fingerprint, probe = null, error = null, url = link.urls().firstOrNull() ?: it.url) }
        if (link.fingerprint == null) {
            _state.update { it.copy(error = "В ссылке нет отпечатка: сервер без сетевого слушателя") }
            return
        }
        busy {
            val extra = _state.value.url.takeIf { it.isNotBlank() && it !in link.urls() }
            val (server, token) = Pairing.pairByLink(link, _state.value.deviceName.ifBlank { graph.deviceName }, now(), extra)
            finish(server, token)
        }
    }

    /** Кнопка: без доверенного отпечатка — сначала спросить сервер и показать отпечаток. */
    fun connect() {
        val s = _state.value
        val fp = s.fingerprint
        if (fp == null) {
            busy {
                val url = Endpoint.normalize(s.url)
                // в сети виден по mDNS с теми же первыми 16 знаками — отпечаток подтверждён сетью
                val probe = Api.probe(url)
                val got = probe.fingerprint ?: throw PairError("сервер отвечает без HTTPS — по сети так нельзя")
                val found = withTimeoutOrNull(1_500) {
                    graph.discovery.servers().first { list -> list.any { it.fp16 != null && got.startsWith(it.fp16) } }
                }
                if (found != null) {
                    _state.update { it.copy(url = url, fingerprint = got, probe = Probe(probe.health.name, probe.health.version, got)) }
                    pairNow()
                } else {
                    _state.update { it.copy(url = url, probe = Probe(probe.health.name, probe.health.version, got)) }
                }
            }
        } else {
            busy { pairNow() }
        }
    }

    fun confirmFingerprint() {
        val probe = _state.value.probe ?: return
        _state.update { it.copy(fingerprint = probe.fingerprint) }
        busy { pairNow() }
    }

    fun rejectFingerprint() = _state.update { it.copy(probe = null, error = "Отпечаток не совпал — это не тот сервер. Проверьте адрес.") }

    private suspend fun pairNow() {
        val s = _state.value
        val fp = s.fingerprint ?: return
        val (server, token) = Pairing.pair(s.url, fp, s.code.trim(), s.deviceName.ifBlank { graph.deviceName }, now())
        finish(server, token)
    }

    private fun finish(server: org.photoranker.core.pair.PairedServer, token: String) {
        graph.tokens.put(server.id, token)
        graph.servers.put(server)
        graph.invalidate(server.id)
        _state.update { it.copy(pairedId = server.id, busy = false) }
    }

    private fun busy(block: suspend () -> Unit) {
        _state.update { it.copy(busy = true, error = null) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                block()
            } catch (e: PairError) {
                _state.update { it.copy(error = e.message) }
            } catch (e: ApiError) {
                _state.update { it.copy(error = e.message) }
            } catch (e: IllegalArgumentException) {
                _state.update { it.copy(error = e.message) }
            } finally {
                _state.update { it.copy(busy = false) }
            }
        }
    }

    private fun now(): String = OffsetDateTime.now().toString()
}
