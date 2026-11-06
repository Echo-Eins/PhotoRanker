package org.photoranker.app.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.toRoute
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.serialization.Serializable
import org.photoranker.app.LocalGraph
import org.photoranker.app.ui.atlas.AtlasScreen
import org.photoranker.app.ui.atlas.TowerScreen
import org.photoranker.app.ui.compare.CompareScreen
import org.photoranker.app.ui.library.LibraryScreen
import org.photoranker.app.ui.newshoot.NewShootScreen
import org.photoranker.app.ui.pair.PairScreen
import org.photoranker.app.ui.photo.PhotoScreen
import org.photoranker.app.ui.servers.ServersScreen
import org.photoranker.app.ui.shoot.ShootScreen
import org.photoranker.app.ui.status.StatusScreen
import org.photoranker.app.ui.uploads.UploadsScreen

@Serializable
object ServersRoute

@Serializable
data class PairRoute(val link: String? = null, val url: String? = null)

@Serializable
data class LibraryRoute(val serverId: String)

@Serializable
data class NewShootRoute(val serverId: String, val shootId: String? = null)

@Serializable
data class UploadsRoute(val serverId: String)

@Serializable
data class ShootRoute(val serverId: String, val shootId: String)

@Serializable
data class PhotoRoute(val serverId: String, val shootId: String, val photoId: String, val filter: String = "ALL")

@Serializable
data class CompareRoute(val serverId: String, val shootId: String, val a: String, val b: String)

@Serializable
data class AtlasRoute(val serverId: String, val scope: String, val title: String)

@Serializable
data class TowerRoute(val serverId: String, val scope: String, val hub: Int, val order: String)

@Serializable
data class StatusRoute(val serverId: String)

@Composable
fun AppNav(pairLinks: MutableStateFlow<String?>) {
    val graph = LocalGraph.current
    val nav = rememberNavController()
    val start = remember { graph.servers.current()?.let { LibraryRoute(it.id) } ?: ServersRoute }
    val link by pairLinks.collectAsState()
    LaunchedEffect(link) {
        val l = link ?: return@LaunchedEffect
        pairLinks.value = null
        nav.navigate(PairRoute(link = l))
    }
    NavHost(navController = nav, startDestination = start) {
        composable<ServersRoute> {
            ServersScreen(
                onOpen = { id -> nav.navigate(LibraryRoute(id)) { popUpTo(ServersRoute) { inclusive = true } } },
                onAdd = { url -> nav.navigate(PairRoute(url = url)) },
            )
        }
        composable<PairRoute> { entry ->
            val route = entry.toRoute<PairRoute>()
            PairScreen(
                link = route.link,
                presetUrl = route.url,
                onPaired = { id -> nav.navigate(LibraryRoute(id)) { popUpTo(nav.graph.startDestinationId) { inclusive = true } } },
                onBack = { nav.popBackStack() },
            )
        }
        composable<LibraryRoute> { entry ->
            val route = entry.toRoute<LibraryRoute>()
            LibraryScreen(
                serverId = route.serverId,
                onServers = { nav.navigate(ServersRoute) },
                onNewShoot = { nav.navigate(NewShootRoute(route.serverId)) },
                onUploads = { nav.navigate(UploadsRoute(route.serverId)) },
                onOpenShoot = { shootId -> nav.navigate(ShootRoute(route.serverId, shootId)) },
                onPairAgain = { url -> nav.navigate(PairRoute(url = url)) },
                onAtlas = { title -> nav.navigate(AtlasRoute(route.serverId, "library", title)) },
                onStatus = { nav.navigate(StatusRoute(route.serverId)) },
            )
        }
        composable<NewShootRoute> { entry ->
            val route = entry.toRoute<NewShootRoute>()
            NewShootScreen(
                serverId = route.serverId,
                addToShootId = route.shootId,
                onStarted = { nav.navigate(UploadsRoute(route.serverId)) { popUpTo(LibraryRoute(route.serverId)) } },
                onBack = { nav.popBackStack() },
            )
        }
        composable<UploadsRoute> { entry ->
            val route = entry.toRoute<UploadsRoute>()
            UploadsScreen(
                serverId = route.serverId,
                onOpenShoot = { shootId -> nav.navigate(ShootRoute(route.serverId, shootId)) },
                onBack = { nav.popBackStack() },
            )
        }
        composable<ShootRoute> { entry ->
            val route = entry.toRoute<ShootRoute>()
            ShootScreen(
                serverId = route.serverId,
                shootId = route.shootId,
                onOpenPhoto = { photoId, filter -> nav.navigate(PhotoRoute(route.serverId, route.shootId, photoId, filter)) },
                onAddPhotos = { nav.navigate(NewShootRoute(route.serverId, route.shootId)) },
                onAtlas = { title -> nav.navigate(AtlasRoute(route.serverId, "shoot:${route.shootId}", title)) },
                onCompare = { a, b -> nav.navigate(CompareRoute(route.serverId, route.shootId, a, b)) },
                onBack = { nav.popBackStack() },
            )
        }
        composable<PhotoRoute> { entry ->
            val route = entry.toRoute<PhotoRoute>()
            PhotoScreen(
                serverId = route.serverId,
                shootId = route.shootId,
                photoId = route.photoId,
                filter = route.filter,
                onCompare = { a, b -> nav.navigate(CompareRoute(route.serverId, route.shootId, a, b)) },
                onBack = { nav.popBackStack() },
            )
        }
        composable<CompareRoute> { entry ->
            val route = entry.toRoute<CompareRoute>()
            CompareScreen(serverId = route.serverId, shootId = route.shootId, photoA = route.a, photoB = route.b, onBack = { nav.popBackStack() })
        }
        composable<AtlasRoute> { entry ->
            val route = entry.toRoute<AtlasRoute>()
            AtlasScreen(
                serverId = route.serverId,
                scope = route.scope,
                title = route.title,
                onOpenPhoto = { shootId, photoId -> nav.navigate(PhotoRoute(route.serverId, shootId, photoId)) },
                onTower = { scope, hub, order -> nav.navigate(TowerRoute(route.serverId, scope, hub, order)) },
                onBack = { nav.popBackStack() },
            )
        }
        composable<TowerRoute> { entry ->
            val route = entry.toRoute<TowerRoute>()
            TowerScreen(
                serverId = route.serverId,
                scope = route.scope,
                hub = route.hub,
                order = route.order,
                onOpenPhoto = { shootId, photoId -> nav.navigate(PhotoRoute(route.serverId, shootId, photoId)) },
                onBack = { nav.popBackStack() },
            )
        }
        composable<StatusRoute> { entry ->
            val route = entry.toRoute<StatusRoute>()
            StatusScreen(serverId = route.serverId, onBack = { nav.popBackStack() })
        }
    }
}
