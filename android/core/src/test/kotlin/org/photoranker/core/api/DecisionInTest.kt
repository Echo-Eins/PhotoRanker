package org.photoranker.core.api

import kotlin.test.Test
import kotlin.test.assertEquals

class DecisionInTest {
    @Test
    fun `absent fields are omitted, clearing sends an explicit null`() {
        assertEquals("""{"photo_id":"a","rating":4}""", DecisionIn("a", rating = 4).toJson().toString())
        assertEquals("""{"photo_id":"a","choice":"best"}""", DecisionIn("a", choice = "best").toJson().toString())
        assertEquals("""{"photo_id":"a","choice":null}""", DecisionIn("a", clearChoice = true).toJson().toString())
        assertEquals(
            """{"photo_id":"a","choice":"reject","color":null}""",
            DecisionIn("a", choice = "reject", clearColor = true).toJson().toString(),
        )
    }
}
