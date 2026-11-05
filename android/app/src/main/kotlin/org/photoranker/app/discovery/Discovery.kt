package org.photoranker.app.discovery

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine

/** Сервер в сети, объявленный по mDNS `_photoranker._tcp` (DESKTOP.md, раздел 3). */
data class FoundServer(
    val serviceName: String,
    val host: String,
    val port: Int,
    /** `id` сервера из свойств службы — по нему узнаётся уже сопряжённый при смене адреса. */
    val serverId: String?,
    /** Первые 16 знаков отпечатка сертификата. */
    val fp16: String?,
) {
    val url: String get() = if (host.contains(':')) "https://[$host]:$port" else "https://$host:$port"
}

class Discovery(context: Context) {
    private val nsd = context.applicationContext.getSystemService(Context.NSD_SERVICE) as NsdManager
    private val resolving = Mutex() // NsdManager разрешает по одной службе за раз

    /** Серверы в сети, пока на поток подписаны; список обновляется при появлении и уходе. */
    fun servers(): Flow<List<FoundServer>> = callbackFlow {
        val found = LinkedHashMap<String, FoundServer>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val listener = object : NsdManager.DiscoveryListener {
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                close()
            }

            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {}
            override fun onDiscoveryStarted(serviceType: String) {}
            override fun onDiscoveryStopped(serviceType: String) {}

            override fun onServiceFound(service: NsdServiceInfo) {
                scope.launch {
                    val resolved = resolving.withLock { resolve(service) } ?: return@launch
                    synchronized(found) { found[service.serviceName] = resolved }
                    trySend(synchronized(found) { found.values.toList() })
                }
            }

            override fun onServiceLost(service: NsdServiceInfo) {
                synchronized(found) { found.remove(service.serviceName) }
                trySend(synchronized(found) { found.values.toList() })
            }
        }
        trySend(emptyList())
        nsd.discoverServices(SERVICE, NsdManager.PROTOCOL_DNS_SD, listener)
        awaitClose {
            runCatching { nsd.stopServiceDiscovery(listener) }
            scope.cancel()
        }
    }

    @Suppress("DEPRECATION")
    private suspend fun resolve(service: NsdServiceInfo): FoundServer? = withTimeoutOrNull(5_000) {
        suspendCoroutine { cont ->
            nsd.resolveService(
                service,
                object : NsdManager.ResolveListener {
                    override fun onResolveFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
                        cont.resume(null)
                    }

                    override fun onServiceResolved(serviceInfo: NsdServiceInfo) {
                        val attrs = serviceInfo.attributes.mapValues { (_, v) -> v?.toString(Charsets.UTF_8) }
                        val host = serviceInfo.host?.hostAddress ?: return cont.resume(null)
                        cont.resume(
                            FoundServer(
                                serviceName = serviceInfo.serviceName,
                                host = host.substringBefore('%'), // без индекса интерфейса IPv6
                                port = serviceInfo.port,
                                serverId = attrs["id"],
                                fp16 = attrs["fp"]?.lowercase(),
                            ),
                        )
                    }
                },
            )
        }
    }

    companion object {
        const val SERVICE = "_photoranker._tcp."
    }
}
