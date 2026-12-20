package neural

import rag.*
import kotlin.test.*

class MiniLmTest {
    private val embedder = MiniLmEmbedder()

    @Test fun `paraphrases are closer than unrelated text`() {
        val q = embedder.embed("I lost my debit card")
        assertEquals(384, q.size)
        assertTrue(cosine(q, embedder.embed("Replacing a missing card")) > cosine(q, embedder.embed("Video KYC timings")))
    }
    @Test fun `threshold in code is the one the development set selects`() {
        val points = Tuning.sweep(VectorRetriever(Corpus.chunks(), embedder), embedder, HeldOut.devCases())
        assertEquals(SemanticAnswerer.DEFAULT_MIN_SIMILARITY, Tuning.choose(points).threshold, 0.011)
    }
    @Test fun `retrieval clears the quality gate on the development set`() {
        val rs = HeldOut.run(HeldOut.semanticPipeline(Corpus.chunks(), embedder), HeldOut.devCases())
        val covered = rs.filter { it.case.gold != null }
        assertTrue(covered.count { it.rank == 1 } >= 0.9 * covered.size)
    }
}
