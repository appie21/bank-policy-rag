package rag

import kotlin.test.*

/** Checks the held-out set and the scorer. It sets no score threshold: tuning to this set would spoil it. */
class HeldOutTest {
    private val chunks = Corpus.chunks()
    private val cases = HeldOut.cases()

    @Test fun `held-out set has 40 covered and 10 uncovered questions`() {
        assertEquals(40, cases.count { it.gold != null })
        assertEquals(10, cases.count { it.gold == null })
    }
    @Test fun `every gold phrase exists in its gold section`() {
        for (c in cases.filter { it.gold != null }) {
            assertTrue(chunks.any { it.heading == c.section && Text.norm(it.text).contains(Text.norm(c.gold!!)) }, c.question)
        }
    }
    @Test fun `held-out questions are not in the development set`() {
        val dev = Corpus.evalCases().map { Text.norm(it.question) }.toSet()
        assertTrue(cases.none { Text.norm(it.question) in dev })
    }
    @Test fun `a right phrase from the wrong section is not a correct answer`() {
        val c = HeldOutCase("direct", "q", "Transaction limits", "INR 5,000")
        val other = chunks.first { it.heading == "International usage" }
        val p = Pipeline("fake", { _, _ -> listOf(Hit(other, 1.0)) }) {
            Answer(other.text, listOf(Citation(other.id, other.docTitle, other.heading)), refused = false, coverage = 1.0)
        }
        val r = HeldOut.run(p, listOf(c)).single()
        assertEquals(Outcome.WRONG_ANSWER, r.outcome)
        assertNull(r.rank)
    }
    @Test fun `wilson interval matches a known value`() {
        val (lo, hi) = HeldOut.wilson(5, 10)
        assertEquals(0.237, lo, 0.001); assertEquals(0.763, hi, 0.001)
    }
}
