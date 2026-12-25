package rag

/**
 * Extractive answerer for a sentence-embedding model. Same contract as [Answerer]: it only quotes the
 * policy, cites the section, and refuses when evidence is weak. The evidence test is similarity in
 * meaning to the best sentence, not shared words, so paraphrased questions can pass it.
 *
 * [Answer.coverage] carries that similarity.
 */
class SemanticAnswerer(
    private val retriever: Retriever,
    private val embedder: Embedder,
    private val minSimilarity: Double = DEFAULT_MIN_SIMILARITY,
    private val maxSentences: Int = 2,
) {
    private data class Sentence(val index: Int, val text: String, val vector: FloatArray)
    private val cache = HashMap<String, List<Sentence>>()

    fun ask(question: String): Answer {
        val best = retriever.search(question, 1).firstOrNull()?.chunk ?: return refuse(0.0)
        val q = embedder.embed(question)
        val ranked = sentences(best).map { it to cosine(q, it.vector).toDouble() }.sortedByDescending { it.second }
        val similarity = ranked.firstOrNull()?.second ?: 0.0
        if (similarity < minSimilarity) return refuse(similarity)
        return Answer(
            text = ranked.take(maxSentences).map { it.first }.sortedBy { it.index }.joinToString(" ") { it.text },
            citations = listOf(Citation(best.id, best.docTitle, best.heading)),
            refused = false,
            coverage = similarity,
        )
    }

    /** The heading gives a short sentence its subject, so it is embedded with it. */
    private fun sentences(c: Chunk): List<Sentence> = cache.getOrPut(c.id) {
        Text.sentences(c.text).mapIndexed { i, s -> Sentence(i, s, embedder.embed("${c.heading}. $s")) }
    }

    private fun refuse(similarity: Double) =
        Answer("I can't answer that from the policy documents I have.", emptyList(), refused = true, coverage = similarity)

    companion object {
        /** Chosen by [Tuning] on dev.tsv with all-MiniLM-L6-v2. Re-tune it if the model changes. */
        const val DEFAULT_MIN_SIMILARITY = 0.55
    }
}

/** Picks the refusal threshold on the development set only. */
object Tuning {
    data class Point(val threshold: Double, val correct: Int, val wrong: Int, val wronglyRefused: Int, val correctRefusals: Int, val score: Double)

    /** Score = right answers on covered questions + refusals on uncovered ones, each as a share, equally weighted. */
    fun sweep(retriever: Retriever, embedder: Embedder, dev: List<HeldOutCase>): List<Point> =
        sweep(Pipeline("ungated", retriever, SemanticAnswerer(retriever, embedder, -1.0)::ask), dev, (20..80).map { it / 100.0 })

    /** [ungated] must answer every question; each threshold is then applied to the evidence score it reports. */
    fun sweep(ungated: Pipeline, dev: List<HeldOutCase>, thresholds: List<Double>): List<Point> {
        val open = HeldOut.run(ungated, dev)
        val (covered, uncovered) = open.partition { it.case.gold != null }
        return thresholds.map { t ->
            val answered = covered.filter { it.answer.coverage >= t }
            val correct = answered.count { it.outcome == Outcome.CORRECT }
            val refusals = uncovered.count { it.answer.coverage < t }
            Point(t, correct, answered.size - correct, covered.size - answered.size, refusals,
                correct.toDouble() / covered.size + refusals.toDouble() / uncovered.size)
        }
    }

    /** Ties go to the stricter threshold: for a bank, refusing beats guessing. */
    fun choose(points: List<Point>): Point = points.maxWith(compareBy({ it.score }, { it.threshold }))
}
