package rag

/**
 * Scores how well each passage answers [query]. Unlike an [Embedder], the model reads question and passage together,
 * which is slower but can tell "about the same topic" from "answers this". Higher is better; the scale is the model's own.
 */
fun interface PairScorer { fun score(query: String, passages: List<String>): List<Double> }

/** Takes a wide first pass from [base], then reorders it with [scorer]. A hit's score is the scorer's. */
class RerankingRetriever(private val base: Retriever, private val scorer: PairScorer, private val pool: Int = 10) : Retriever {
    override fun search(query: String, k: Int): List<Hit> {
        val hits = base.search(query, maxOf(pool, k))
        if (hits.isEmpty()) return hits
        val scores = scorer.score(query, hits.map { it.chunk.indexed })
        check(scores.size == hits.size) { "scorer returned ${scores.size} scores for ${hits.size} passages" }
        return hits.zip(scores) { h, s -> Hit(h.chunk, s) }.sortedByDescending { it.score }.take(k)
    }
}

/**
 * Same contract as [SemanticAnswerer]: quotes the policy, cites the section, refuses when evidence is weak. The evidence
 * is the reranker's score for the best section instead of a cosine similarity. [Answer.coverage] carries that score.
 */
class RerankedAnswerer(
    private val retriever: RerankingRetriever,
    private val scorer: PairScorer,
    private val minScore: Double,
    private val maxSentences: Int = 2,
) {
    fun ask(question: String): Answer {
        val best = retriever.search(question, 1).firstOrNull()
        if (best == null || best.score < minScore) {
            return Answer("I can't answer that from the policy documents I have.", emptyList(), refused = true, coverage = best?.score ?: Double.NEGATIVE_INFINITY)
        }
        val c = best.chunk
        val sentences = Text.sentences(c.text)
        val scores = scorer.score(question, sentences.map { "${c.heading}. $it" })
        val picked = sentences.indices.sortedByDescending { scores[it] }.take(maxSentences).sorted()
        return Answer(picked.joinToString(" ") { sentences[it] }, listOf(Citation(c.id, c.docTitle, c.heading)), refused = false, coverage = best.score)
    }
}

object Rerank {
    /** Raw scores of the MS MARCO cross-encoders run from about -12 to 12. */
    val thresholds: List<Double> = (-120..120).map { it / 10.0 }

    fun pipeline(retriever: RerankingRetriever, scorer: PairScorer, minScore: Double) =
        Pipeline("MiniLM + rerank + score gate", retriever, RerankedAnswerer(retriever, scorer, minScore)::ask)

    /** Picks the refusal threshold on the development set, with the same rule as the similarity threshold. */
    fun tune(retriever: RerankingRetriever, scorer: PairScorer, dev: List<HeldOutCase>): Tuning.Point =
        Tuning.choose(Tuning.sweep(pipeline(retriever, scorer, Double.NEGATIVE_INFINITY), dev, thresholds))

    /**
     * Three steps so each change is visible on its own: embeddings only, reranked order with the old similarity gate,
     * and reranked order with the reranker's score as the gate.
     */
    fun ablation(chunks: List<Chunk>, embedder: Embedder, scorer: PairScorer, minScore: Double): List<Pipeline> {
        val base = VectorRetriever(chunks, embedder)
        val reranked = RerankingRetriever(base, scorer)
        return listOf(
            Pipeline("MiniLM", base, SemanticAnswerer(base, embedder)::ask),
            Pipeline("MiniLM + rerank", reranked, SemanticAnswerer(reranked, embedder)::ask),
            pipeline(reranked, scorer, minScore),
        )
    }
}

/** Remembers scores, so tuning and the eval do not run the model twice on the same pair. */
class CachingScorer(private val inner: PairScorer) : PairScorer {
    private val cache = HashMap<Pair<String, String>, Double>()
    override fun score(query: String, passages: List<String>): List<Double> {
        val missing = passages.distinct().filter { (query to it) !in cache }
        if (missing.isNotEmpty()) missing.zip(inner.score(query, missing)).forEach { (p, s) -> cache[query to p] = s }
        return passages.map { cache.getValue(query to it) }
    }
}
