# bank-policy-rag

Citation-grounded retrieval over a bank policy document, in pure Kotlin/JVM with no runtime dependencies and no LLM.

## What it does
- Heading-aware chunking of policy text
- BM25 plus a hashed-vector index, merged with reciprocal rank fusion
- Extractive answers that cite the chunks they came from
- A coverage gate: out-of-scope questions are refused instead of answered

## Run
```
.\gradlew.bat test
.\gradlew.bat run "--args=ask <your question>"
.\gradlew.bat run "--args=eval"
.\gradlew.bat run "--args=heldout"
```
(On macOS/Linux use `./gradlew`.) The first word of `--args` must be a command: `ask`, `eval` or `heldout`.

## Results

### Held-out set (50 questions)
| Pipeline | hit@1 | hit@3 | Correct answer | Wrong answer | Wrongly refused | Out-of-scope refused |
|---|---|---|---|---|---|---|
| BM25 | 28/40 | 32/40 | 20/40 | 4/40 | 16/40 | 7/10 |
| Hashed vector | 24/40 | 30/40 | 18/40 | 2/40 | 20/40 | 8/10 |
| Hybrid (default) | 27/40 | 30/40 | 19/40 (95% CI 32-62%) | 4/40 | 17/40 | 7/10 |

Hybrid by question type: direct wording 12/14, paraphrased 4/19, scenario 3/7.

What this shows:
- **Wording is the weak point.** Both indexes are lexical, so "abroad" does not match "international".
- **The coverage gate costs more than retrieval does.** The right passage was in the top 3 for 30 questions, but only 19 were answered correctly. The gate counts shared words, so it refuses paraphrases.
- **The gate also lets near misses through.** It answered the home loan rate question with the personal loan rate.
- **Hybrid did not beat BM25 here.** Two lexical signals add little to each other.

A correct answer must contain the expected phrase and cite the expected section. The questions were drafted with AI help by reading the policy text, and were committed before the first run. The retriever has not been tuned on them. Per-question failures: `run "--args=heldout"`.

### Development set (25 questions)
hit@3 1.00, out-of-scope refused 5/5, wrongly refused 2/20. This set was used while developing, so it is a sanity check only.

### Next
Implement `Embedder` with a neural sentence model, replace the word-overlap gate, and choose its threshold on a larger development set. Then run the held-out set once more.

## Notes
Personal project. All data is synthetic; no real bank documents are included. 19 unit tests.
