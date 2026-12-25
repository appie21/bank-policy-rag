package neural

import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel
import rag.*

/** all-MiniLM-L6-v2 (384 dimensions) running in-process on ONNX Runtime. No network call per question. */
class MiniLmEmbedder : Embedder {
    private val model = AllMiniLmL6V2EmbeddingModel()
    override fun embed(text: String): FloatArray = model.embed(text).content().vector()
}

fun main(args: Array<String>) = run(args, MiniLmEmbedder())

fun run(args: Array<String>, embedder: Embedder) {
    val chunks = Corpus.chunks()
    when (args.firstOrNull()) {
        "tune" -> {
            val points = Tuning.sweep(VectorRetriever(chunks, embedder), embedder, HeldOut.devCases())
            println("threshold correct wrong wrongly-refused out-of-scope-refused score   (development set)")
            points.filter { (it.threshold * 100).toInt() in 30..70 }.forEach {
                println("%.2f      %3d     %3d   %3d             %3d                  %.3f"
                    .format(it.threshold, it.correct, it.wrong, it.wronglyRefused, it.correctRefusals, it.score))
            }
            println("chosen %.2f, in code %.2f".format(Tuning.choose(points).threshold, SemanticAnswerer.DEFAULT_MIN_SIMILARITY))
        }
        "dev", "heldout" -> {
            val cases = if (args[0] == "dev") HeldOut.devCases() else HeldOut.cases()
            val all = HeldOut.lexicalPipelines(chunks) + HeldOut.semanticPipeline(chunks, embedder)
            val res = all.associate { it.name to HeldOut.run(it, cases) }
            println(HeldOut.table(res))
            val m = res.getValue("MiniLM")
            println("MiniLM by question type:\n${HeldOut.byType(m)}\n\nMiniLM failures:\n${HeldOut.failures(m)}")
        }
        "rerank" -> {
            // Tune on the development set, then report both held-out sets with that threshold. Nothing is chosen by hand.
            val scorer = CachingScorer(MiniLmCrossEncoder())
            val reranked = RerankingRetriever(VectorRetriever(chunks, embedder), scorer)
            val point = Rerank.tune(reranked, scorer, HeldOut.devCases())
            println("score threshold chosen on the development set: %.1f\n".format(point.threshold))
            val sets = listOf("development set" to HeldOut.devCases(), "second held-out set" to HeldOut.secondCases(), "first held-out set" to HeldOut.cases())
            for ((name, cases) in sets) {
                val res = Rerank.ablation(chunks, embedder, scorer, point.threshold).associate { it.name to HeldOut.run(it, cases) }
                println("## $name\n\n${HeldOut.table(res)}")
                val last = res.values.last()
                println("by question type:\n${HeldOut.byType(last)}\n\nfailures with rerank + score gate:\n${HeldOut.failures(last)}\n")
            }
        }
        "ask" -> {
            val a = HeldOut.semanticPipeline(chunks, embedder).ask(args.drop(1).joinToString(" "))
            println(a.text)
            a.citations.forEach { println("  [source] ${it.doc} / ${it.section} (${it.chunkId})") }
            println("  similarity=%.2f refused=%b".format(a.coverage, a.refused))
        }
        else -> println("usage: ask <question> | tune | dev | heldout | rerank")
    }
}
