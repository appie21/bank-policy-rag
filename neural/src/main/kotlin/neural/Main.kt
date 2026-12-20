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
        "ask" -> {
            val a = HeldOut.semanticPipeline(chunks, embedder).ask(args.drop(1).joinToString(" "))
            println(a.text)
            a.citations.forEach { println("  [source] ${it.doc} / ${it.section} (${it.chunkId})") }
            println("  similarity=%.2f refused=%b".format(a.coverage, a.refused))
        }
        else -> println("usage: ask <question> | tune | dev | heldout")
    }
}
