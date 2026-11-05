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
import org.photoranker.app.ui.library.LibraryScreen
import org.photoranker.app.ui.newshoot.NewShootScreen
import org.photoranker.app.ui.pair.PairScreen
import org.photoranker.app.ui.photo.PhotoScreen
import org.photoranker.app.ui.servers.ServersScreen
import org.photoranker.app.ui.shoot.ShootScreen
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
                onBack = { nav.popBackStack() },
            )
        }
    }
}
