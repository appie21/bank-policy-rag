# bank-policy-rag

Citation-grounded retrieval over bank policy documents in Kotlin/JVM. There is no LLM: it quotes the policy, cites the section, and refuses when the evidence is weak.

## What it does
- Heading-aware chunking of policy text
- **Core (no dependencies):** BM25 plus a hashed-vector index, merged with reciprocal rank fusion, and a word-overlap refusal gate
- **`neural` module:** all-MiniLM-L6-v2 sentence embeddings running in-process on ONNX Runtime, and a similarity-based refusal gate

## Run
```
.\gradlew.bat test
.\gradlew.bat :run "--args=ask <your question>"
.\gradlew.bat :neural:neural "--args=ask <your question>"
.\gradlew.bat :neural:neural "--args=heldout"
```
(On macOS/Linux use `./gradlew`.) Core commands: `ask`, `eval`, `heldout`. Neural commands: `ask`, `tune`, `dev`, `heldout`, `rerank`. The first neural run downloads the model (about 90 MB) from Maven Central.

## Results on 50 held-out questions
40 are covered by the policy and 10 are not.

| Pipeline | hit@1 | hit@3 | Correct answer | Wrong answer | Wrongly refused | Out-of-scope refused |
|---|---|---|---|---|---|---|
| BM25 | 28/40 | 32/40 | 20/40 | 4/40 | 16/40 | 7/10 |
| Hashed vector | 24/40 | 30/40 | 18/40 | 2/40 | 20/40 | 8/10 |
| Hybrid | 27/40 | 30/40 | 19/40 | 4/40 | 17/40 | 7/10 |
| **MiniLM** | **38/40** | **39/40** | **26/40** (95% CI 49-77%) | **1/40** | **13/40** | **9/10** |

- **Lexical search broke on rewording.** Hybrid answered 12 of 14 directly worded questions but 4 of 19 paraphrased ones. "Abroad" does not match "international".
- **Embeddings fixed retrieval.** Paraphrased questions went from 10/19 to 18/19 on hit@1.
- **Refusal is now the bottleneck.** The right passage ranks first for 38 questions, but only 26 are answered. One similarity threshold cannot cleanly separate "covered, worded differently" from "related, but not covered".
- **The threshold is deliberately strict.** It trades missed answers for fewer wrong ones.
- **Known failure:** "What is the home loan interest rate?" is still answered with the personal loan rate.

### How it was measured
- The 50 questions were committed before any run. The threshold (0.55) was fixed on a separate 85-question development set, by a rule in `Tuning`, and committed before the MiniLM held-out run.
- A correct answer must contain the expected phrase and cite the expected section.
- The development questions were written after the first lexical held-out results were known, so the two sets are separate but not fully independent. Questions were drafted with AI help from the policy text, not collected from users.
- 50 questions is a small sample. Read the intervals, not just the counts.

## Next: reranking, built but not yet measured
Refusal is the bottleneck, so the `rerank` command adds a cross-encoder (ms-marco-MiniLM-L6-v2) that reads the question and a section together. It reorders the top 10 sections, and its score replaces the similarity threshold as the test for refusing.
```
.\gradlew.bat :neural:neural "--args=rerank"
```
- It compares three versions: MiniLM alone, MiniLM with reranking and the old threshold, and reranking with the new score gate.
- **The threshold is chosen in code** on the development set, by the same rule as before, and then applied to both held-out sets in the same run.
- **A second held-out set** (36 covered questions, 12 not covered) was committed before the reranker was written, because the first set's failures had already been studied. It was drafted by an AI assistant that had read the policy and the earlier results, so it is new but not independent.
- The first run downloads about 91 MB from Hugging Face. On Windows, `rerank-eval.cmd` runs the tests and this eval.

## Notes
Personal project. All data is synthetic; no real bank documents are included.
