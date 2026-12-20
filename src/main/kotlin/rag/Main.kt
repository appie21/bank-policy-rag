package rag

fun main(args: Array<String>) {
    val chunks = Corpus.chunks()
    val retriever = HybridRetriever(listOf(Bm25Retriever(chunks), VectorRetriever(chunks, HashingEmbedder())))
    when (args.firstOrNull()) {
        "eval" -> print(Eval.table(Eval.ablation(chunks, Corpus.evalCases())))
        "heldout" -> {
            val res = HeldOut.lexicalPipelines(chunks).associate { it.name to HeldOut.run(it) }
            println(HeldOut.table(res))
            val h = res.getValue("hybrid")
            println("hybrid by question type:\n${HeldOut.byType(h)}\n\nhybrid failures:\n${HeldOut.failures(h)}")
        }
        "ask" -> {
            val a = Answerer(retriever).ask(args.drop(1).joinToString(" "))
            println(a.text)
            a.citations.forEach { println("  [source] ${it.doc} / ${it.section} (${it.chunkId})") }
            println("  coverage=%.2f refused=%b".format(a.coverage, a.refused))
        }
        else -> println("usage: ask <question> | eval | heldout   (${chunks.size} chunks indexed)")
    }
}
