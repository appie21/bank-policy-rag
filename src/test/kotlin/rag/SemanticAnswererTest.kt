package rag

import kotlin.test.*

/** Uses a tiny hand-made embedder, so the logic is tested without downloading a model. */
class SemanticAnswererTest {
    private val topics = listOf(setOf("card", "plastic"), setOf("loan", "borrow"), setOf("days", "long"))
    private val fake = Embedder { text ->
        val words = Regex("[a-z]+").findAll(text.lowercase()).map { it.value }.toList()
        val v = FloatArray(4) { i -> if (i < 3) words.count { it in topics[i] }.toFloat() else 0.2f }
        val n = kotlin.math.sqrt(v.sumOf { (it * it).toDouble() }).toFloat()
        FloatArray(4) { v[it] / n }
    }
    private val chunks = listOf(
        Chunk("a#0", "a", "Cards", "Card", "The card is blue. A new card takes five days."),
        Chunk("b#0", "b", "Loans", "Loan", "A loan needs income."),
    )
    private val retriever = VectorRetriever(chunks, fake)

    @Test fun `answers a question that shares no words with the policy`() {
        val a = SemanticAnswerer(retriever, fake, 0.6).ask("plastic")
        assertFalse(a.refused)
        assertEquals("Card", a.citations.single().section)
    }
    @Test fun `refuses when nothing is close in meaning`() {
        val a = SemanticAnswerer(retriever, fake, 0.6).ask("weather")
        assertTrue(a.refused)
        assertTrue(a.citations.isEmpty())
    }
    @Test fun `quotes the closest sentence`() {
        val a = SemanticAnswerer(retriever, fake, 0.6, maxSentences = 1).ask("how long for plastic")
        assertEquals("A new card takes five days.", a.text)
    }
    @Test fun `a tied score picks the stricter threshold`() {
        val points = listOf(0.4, 0.5, 0.6).map { Tuning.Point(it, 1, 0, 0, 1, if (it < 0.55) 1.5 else 1.2) }
        assertEquals(0.5, Tuning.choose(points).threshold)
    }
    @Test fun `development and held-out questions do not overlap`() {
        val held = HeldOut.cases().map { Text.norm(it.question) }.toSet()
        val dev = HeldOut.devCases()
        assertEquals(85, dev.size)
        assertTrue(dev.none { Text.norm(it.question) in held })
    }
}
