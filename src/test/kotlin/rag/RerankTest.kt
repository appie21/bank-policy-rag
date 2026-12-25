package rag

import kotlin.test.*

/** Uses a hand-made scorer, so the logic is tested without downloading a model. */
class RerankTest {
    private val chunks = listOf(
        Chunk("a#0", "a", "Cards", "Card", "The card is blue. A new card takes five days."),
        Chunk("b#0", "b", "Loans", "Loan", "A loan needs income."),
        Chunk("c#0", "c", "Fees", "Fee", "A draft costs fifty."),
    )
    private val wrongOrder = Retriever { _, k -> listOf(2, 1, 0).map { Hit(chunks[it], 1.0) }.take(k) }
    private var calls = 0
    private val scorer = PairScorer { q, ps ->
        ps.map { p -> calls++; q.split(' ').count { it in p.lowercase() } * 4.0 - 5.0 }
    }
    private val reranked = RerankingRetriever(wrongOrder, scorer)

    @Test fun `reranking moves the matching section to the top`() {
        assertEquals("a#0", reranked.search("card days", 1).single().chunk.id)
    }
    @Test fun `a section outside the first pass cannot be recovered`() {
        val narrow = RerankingRetriever(wrongOrder, scorer, pool = 2)
        assertTrue(narrow.search("card days", 2).none { it.chunk.id == "a#0" })
    }
    @Test fun `an empty first pass gives no hits and a refusal`() {
        val none = RerankingRetriever({ _, _ -> emptyList() }, scorer)
        assertTrue(none.search("card", 3).isEmpty())
        assertTrue(RerankedAnswerer(none, scorer, 0.0).ask("card").refused)
    }
    @Test fun `quotes the best sentence and cites its section`() {
        val a = RerankedAnswerer(reranked, scorer, 0.0, maxSentences = 1).ask("card days")
        assertEquals("A new card takes five days.", a.text)
        assertEquals("Card", a.citations.single().section)
    }
    @Test fun `refuses below the threshold and keeps the score`() {
        val a = RerankedAnswerer(reranked, scorer, 0.0).ask("weather")
        assertTrue(a.refused && a.citations.isEmpty())
        assertEquals(-5.0, a.coverage)
    }
    @Test fun `tuning picks a threshold that separates covered from uncovered`() {
        val dev = listOf(HeldOutCase("direct", "card days", "Card", "five days"), HeldOutCase("oos", "weather", null, null))
        val p = Rerank.tune(reranked, scorer, dev)
        assertEquals(2.0, p.score)
        assertTrue(p.threshold > -5.0 && p.threshold <= 3.0)
    }
    @Test fun `the cache scores each pair once`() {
        val cached = CachingScorer(scorer)
        val first = cached.score("card", listOf("card x", "loan", "card x"))
        val before = calls
        assertEquals(first, cached.score("card", listOf("card x", "loan", "card x")))
        assertEquals(2, before); assertEquals(before, calls)
    }
    @Test fun `second held-out set is well formed and new`() {
        val second = HeldOut.secondCases()
        assertEquals(36, second.count { it.gold != null }); assertEquals(12, second.count { it.gold == null })
        val seen = (HeldOut.cases() + HeldOut.devCases()).map { Text.norm(it.question) }.toSet()
        assertTrue(second.none { Text.norm(it.question) in seen })
        val all = Corpus.chunks()
        for (c in second.filter { it.gold != null }) {
            assertTrue(all.any { it.heading == c.section && Text.norm(it.text).contains(Text.norm(c.gold!!)) }, c.question)
        }
    }
}
