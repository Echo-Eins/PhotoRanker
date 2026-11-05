package org.photoranker.core.manifest

/**
 * Разница по ревизии (`?since=R`): изменённые записи приходят целиком, убранное — в
 * `removed`. Приложение помнит применённую ревизию и забирает только разницу.
 */
fun Manifest.apply(delta: Manifest): Manifest {
    if (!delta.isDelta) return delta
    if (delta.baseRevision != revision) {
        // разница не от нашей ревизии: применять нельзя, нужен манифест целиком
        throw IllegalArgumentException("разница с ревизии ${delta.baseRevision}, а у нас $revision")
    }
    val removedPhotos = delta.removed.photos.toHashSet()
    val removedGroups = delta.removed.groups.toHashSet()
    val photos = LinkedHashMap<String, Photo>(this.photos.size + delta.photos.size)
    for (p in this.photos) if (p.photoId !in removedPhotos) photos[p.photoId] = p
    for (p in delta.photos) photos[p.photoId] = p
    val groups = LinkedHashMap<String, Group>(this.groups.size + delta.groups.size)
    for (g in this.groups) if (g.id !in removedGroups) groups[g.id] = g
    for (g in delta.groups) groups[g.id] = g
    return delta.copy(
        baseRevision = null,
        photos = photos.values.toList(),
        groups = groups.values.toList(),
        removed = Removed(),
        summary = if (delta.summary.isEmpty()) summary else delta.summary,
    )
}

/** Решение пользователя, применённое на месте — до ответа сервера (оптимистично). */
fun Manifest.withUserChoice(photoId: String, choice: String?, rating: Int?, at: String): Manifest {
    val photos = photos.map { p ->
        if (p.photoId != photoId) return@map p
        val user = p.decision.user ?: UserDecision()
        val newUser = user.copy(
            value = choice,
            rating = rating ?: user.rating,
            at = at,
        )
        val value = choice ?: p.decision.system?.value ?: DecisionValue.REVIEW
        val stars = if (choice == DecisionValue.REJECT) -1 else (rating ?: user.rating).takeIf { it > 0 }
            ?: p.decision.system?.rating ?: 0
        p.copy(
            decision = p.decision.copy(
                value = value,
                rating = stars,
                source = if (choice != null || (rating ?: 0) > 0) "user" else "system",
                user = newUser,
            ),
        )
    }
    return copy(photos = photos)
}
