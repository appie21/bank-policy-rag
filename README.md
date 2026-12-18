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
```
(On macOS/Linux use `./gradlew`.) The first word of `--args` must be a command: `ask` or `eval`.

## Results (25-question eval, synthetic policy text)
- hit@3: 1.00
- Out-of-scope questions refused: 5/5
- Known weakness: 2 of 20 valid questions were wrongly refused because of a stemming mismatch

These numbers are measured on the same set used while developing, so treat them as a sanity check, not a held-out benchmark.

## Notes
Personal project. All data is synthetic; no real bank documents are included. 14 unit tests.
