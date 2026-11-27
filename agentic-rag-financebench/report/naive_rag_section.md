# Naive RAG baseline (R1)

## What naive RAG is

Naive RAG is the simplest way to give an LLM access to documents:

1. **Search once.** Turn the question into a vector (384 numbers) with the same embedding model used for the chunks (`bge-small-en-v1.5`), and fetch the **5 most similar chunks** from the FAISS index.
2. **Paste them into the prompt.** Put the 5 chunks above the question, each labelled with its report and page, e.g. `[Source 1: 3M_2018_10K, page 59]`.
3. **Ask once.** Make one call to Qwen3.5-9B and take its answer.

No routing, no filters, no query rewriting, no calculator, no answer checking, no second search. This is the RQ1 baseline that the agentic system (R2) has to beat.

## Why dense search and not BM25

Before building R1 we tested a keyword search (BM25) on the same 150 questions. We measured **Recall@k**: how often at least one correct page is in the top *k* results.

| Retriever | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| BM25 (keywords) | 0.060 | 0.127 | 0.133 | 0.180 |
| Dense (bge-small + FAISS) | 0.140 | 0.260 | 0.320 | 0.453 |

At k = 5, which is what the LLM actually sees, dense search finds a correct page **2.4 times more often**. BM25 almost never finds the page for metrics questions (2% at k = 5), because those answers sit in number-heavy tables that share few words with the question. So R1 uses dense search. BM25 isn't thrown away: the agentic system combines it with dense search (hybrid retrieval).

## Keeping the comparison fair

R0 (no documents) and R1 use **the same instructions**: show any calculation in one line, end with `Final answer:`, and say `I cannot answer` if unsure. The only difference is that R1 also gets the 5 chunks, plus one extra rule: "use only the context below". If R1 beats R0, the gain comes from the documents and not from a different prompt.

The prompt is about 2,000 tokens (5 chunks × ~1,500 characters), well inside the 8,192-token context window.

## How it runs and what it records

- R1 runs over all 150 questions and writes **one JSON line per question** to `runs/R1.jsonl`, with the same fields as R0: answer, prompt and output tokens, latency, error. It also records the 5 retrieved `(report, page)` pairs.
- If Colab disconnects, re-running the cell **skips questions already answered**, so no work is lost.
- The 135 test answers are graded with the same grader as R0. Numeric answers are checked by Python (within 1%, with ×100 and ×1000 unit factors), and text answers are judged by `gpt-oss-120b` on Groq.

## How the errors are analysed

Each wrong R1 answer falls into one of two groups:

- **Retrieval miss.** None of the 5 chunks came from a correct page, so the model never saw the answer. The fix is better search: hybrid BM25 + dense, company/year filters, query rewriting.
- **Hit but wrong.** A correct page was retrieved, but the model misread it or got the arithmetic wrong. The fix is better reasoning: the calculator tool and the answer grader.

This split shows which agentic components should help most, and it is the motivation for each part of R2.

## Results

| Run | Test accuracy | Domain | Metrics | Novel |
|---|---|---|---|---|
| R0: no retrieval | 16.3% | 24% | 4% | 20% |
| R1: naive RAG | _to fill_ | | | |

R1 retrieval hit@5 on test: _to fill_. Retrieval misses: _to fill_. Hit but wrong: _to fill_.
