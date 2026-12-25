package neural

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import rag.PairScorer
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

/** ms-marco-MiniLM-L6-v2 (Apache 2.0) on ONNX Runtime. Returns the raw relevance score for each question and passage pair. */
class MiniLmCrossEncoder(dir: Path = Path.of("models", "ms-marco-MiniLM-L6-v2")) : PairScorer, AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val tokenizer = HuggingFaceTokenizer.newInstance(fetch(dir, "tokenizer.json"))
    private val session = env.createSession(fetch(dir, "onnx/model.onnx").toString(), OrtSession.SessionOptions())

    override fun score(query: String, passages: List<String>): List<Double> = passages.map { p ->
        val e = tokenizer.encode(query, p)
        val inputs = mapOf("input_ids" to e.ids, "attention_mask" to e.attentionMask, "token_type_ids" to e.typeIds)
            .filterKeys { it in session.inputNames }
            .mapValues { (_, ids) -> OnnxTensor.createTensor(env, arrayOf(ids)) }
        try {
            session.run(inputs).use { out ->
                @Suppress("UNCHECKED_CAST")
                (out.get(0).value as Array<FloatArray>)[0][0].toDouble()
            }
        } finally { inputs.values.forEach { it.close() } }
    }

    override fun close() { session.close(); tokenizer.close() }

    private companion object {
        const val REPO = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/main/"

        /** Downloads once (about 91 MB in total). Written to a temporary name first, so a broken download is never used. */
        fun fetch(dir: Path, file: String): Path {
            val target = dir.resolve(file.substringAfterLast('/'))
            if (Files.exists(target)) return target
            Files.createDirectories(dir)
            val part = dir.resolve("${target.fileName}.part")
            println("downloading $file")
            val client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()
            val res = client.send(HttpRequest.newBuilder(URI.create(REPO + file)).build(), HttpResponse.BodyHandlers.ofFile(part))
            check(res.statusCode() == 200) { "could not download $file: HTTP ${res.statusCode()}" }
            return Files.move(part, target, StandardCopyOption.REPLACE_EXISTING)
        }
    }
}
