package org.photoranker.core.api

import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okio.Buffer
import kotlin.test.Test
import kotlin.test.assertEquals

class SseTest {
    @Test
    fun `parses ids, types, comments and multi-line data as the server sends them`() {
        val text = "retry: 3000\n\n" +
            ": пульс\n\n" +
            "id: 41\nevent: job\ndata: {\"id\":7,\"state\":\"running\"}\n\n" +
            "id: 42\nevent: revision\ndata: {\"shoot_id\":\"s1\",\ndata: \"revision\":5}\n\n" +
            "event: reset\ndata: {\"reason\":\"x\"}\n\n"
        val events = Sse.readAll(Buffer().writeUtf8(text))
        assertEquals(listOf("job", "revision", "reset"), events.map { it.type })
        assertEquals(listOf("41", "42", "42"), events.map { it.id })
        assertEquals("running", events[0].data.jsonObject["state"]!!.jsonPrimitive.content)
        assertEquals("5", events[1].data.jsonObject["revision"]!!.jsonPrimitive.content)
    }
}
