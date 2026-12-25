package rag

import kotlin.math.sqrt

/** [section] and [gold] are null for questions the policy does not cover. */
data class HeldOutCase(val type: String, val question: String, val section: String?, val gold: String?)

/** Something that answers questions: lets lexical and neural pipelines share one scorer. */
class Pipeline(val name: String, val retriever: Retriever, val ask: (String) -> Answer)

enum class Outcome { CORRECT, WRONG_ANSWER, WRONGLY_REFUSED, CORRECT_REFUSAL, ANSWERED_OUT_OF_SCOPE }

data class CaseResult(val case: HeldOutCase, val rank: Int?, val answer: Answer, val outcome: Outcome)

/**
 * Stricter than [Eval]: the gold phrase must come from the gold section, because phrases such as
 * "INR 5,000" occur in several policies. It also scores the final answer, not only retrieval.
 */
object HeldOut {
    fun cases(): List<HeldOutCase> = read("heldout.tsv")
    /** Written and committed before the reranker. The first set had already been looked at by then. */
    fun secondCases(): List<HeldOutCase> = read("heldout2.tsv")
    fun devCases(): List<HeldOutCase> = read("dev.tsv")

    private fun read(file: String): List<HeldOutCase> =
        (HeldOut::class.java.getResourceAsStream("/$file") ?: error("missing $file"))
            .bufferedReader().readLines()
            .filter { it.isNotBlank() && !it.startsWith("#") }
            .map { l ->
                val (type, q, section, gold) = l.split('\t')
                HeldOutCase(type, q, section.takeIf { it != "-" }, gold.takeIf { it != "-" })
            }

    fun run(p: Pipeline, cases: List<HeldOutCase> = cases()): List<CaseResult> = cases.map { c ->
        val a = p.ask(c.question)
        if (c.gold == null) {
            CaseResult(c, null, a, if (a.refused) Outcome.CORRECT_REFUSAL else Outcome.ANSWERED_OUT_OF_SCOPE)
        } else {
            val gold = Text.norm(c.gold)
            val rank = p.retriever.search(c.question, 5)
                .indexOfFirst { it.chunk.heading == c.section && Text.norm(it.chunk.text).contains(gold) }
                .takeIf { it >= 0 }?.plus(1)
            val ok = a.citations.any { it.section == c.section } && Text.norm(a.text).contains(gold)
            CaseResult(c, rank, a, if (a.refused) Outcome.WRONGLY_REFUSED else if (ok) Outcome.CORRECT else Outcome.WRONG_ANSWER)
        }
    }

    /** 95% Wilson interval: with 40 questions the uncertainty is wide, so always show it. */
    fun wilson(hits: Int, n: Int): Pair<Double, Double> {
        if (n == 0) return 0.0 to 0.0
        val z = 1.96; val p = hits.toDouble() / n; val d = 1 + z * z / n
        val mid = (p + z * z / (2 * n)) / d
        val half = z * sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / d
        return (mid - half) to (mid + half)
    }

    private fun cell(h: Int, n: Int) = wilson(h, n).let { (lo, hi) -> "$h/$n (${(lo * 100).toInt()}-${(hi * 100).toInt()}%)" }

    fun table(results: Map<String, List<CaseResult>>): String = buildString {
        appendLine("| Pipeline | hit@1 | hit@3 | Correct answer | Wrong answer | Wrongly refused | Out-of-scope refused |")
        appendLine("|---|---|---|---|---|---|---|")
        for ((name, rs) in results) {
            val inScope = rs.filter { it.case.gold != null }; val oos = rs - inScope.toSet()
            fun n(o: Outcome) = rs.count { it.outcome == o }
            appendLine("| $name | ${cell(inScope.count { it.rank == 1 }, inScope.size)} | ${cell(inScope.count { (it.rank ?: 9) <= 3 }, inScope.size)} | " +
                "${cell(n(Outcome.CORRECT), inScope.size)} | ${n(Outcome.WRONG_ANSWER)}/${inScope.size} | ${n(Outcome.WRONGLY_REFUSED)}/${inScope.size} | ${cell(n(Outcome.CORRECT_REFUSAL), oos.size)} |")
        }
    }

    fun byType(rs: List<CaseResult>): String = rs.groupBy { it.case.type }.entries.joinToString("\n") { (t, xs) ->
        val ok = xs.count { it.outcome == Outcome.CORRECT || it.outcome == Outcome.CORRECT_REFUSAL }
        "  %-11s %d/%d right, hit@1 %s".format(t, ok, xs.size, if (t == "oos") "n/a" else "${xs.count { it.rank == 1 }}/${xs.size}")
    }

    fun failures(rs: List<CaseResult>): String = rs
        .filter { it.outcome != Outcome.CORRECT && it.outcome != Outcome.CORRECT_REFUSAL }
        .joinToString("\n") { "  ${it.outcome} rank=${it.rank ?: "-"} cov=${"%.2f".format(it.answer.coverage)} | ${it.case.question} -> ${it.answer.text.take(110)}" }

    /** [embedder] must be a real sentence model; see the neural module. */
    fun semanticPipeline(chunks: List<Chunk>, embedder: Embedder): Pipeline {
        val r = VectorRetriever(chunks, embedder)
        return Pipeline("MiniLM", r, SemanticAnswerer(r, embedder)::ask)
    }

    fun lexicalPipelines(chunks: List<Chunk>): List<Pipeline> {
        val bm25 = Bm25Retriever(chunks); val vec = VectorRetriever(chunks, HashingEmbedder())
        return listOf("bm25" to bm25, "hashed vector" to vec, "hybrid" to HybridRetriever(listOf(bm25, vec)))
            .map { (n, r) -> Answerer(r).let { a -> Pipeline(n, r, a::ask) } }
    }
}
