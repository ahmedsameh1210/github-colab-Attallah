# Naive RAG baselines (R1 and R1-dense)

## What "naive" means here

The main reference (Singh et al., *Agentic RAG survey*) separates two kinds of non-agentic RAG:

- **Naive RAG** finds chunks by **keywords** (TF-IDF / BM25).
- **Advanced RAG** finds chunks by **meaning** (dense embeddings).

So the project has two single-pass baselines that differ **only in the retriever**:

| Run | Retriever | Steps |
|---|---|---|
| **R1**, naive RAG | BM25 (keywords) | search once → top 5 chunks → one LLM call |
| **R1-dense**, single-pass dense RAG | bge-small + FAISS (meaning) | search once → top 5 chunks → one LLM call |

Neither run has routing, metadata filters, query rewriting, a calculator, answer checking or a second search. Those are the agentic parts added in R2. The story for the report: **naive (words) → better search (meaning) → agentic**.

## How the two retrievers compare

**Recall@k**: how often at least one correct page is in the top *k* chunks (all 150 questions).

| Retriever | @1 | @3 | @5 | @10 | metrics @5 |
|---|---|---|---|---|---|
| BM25 | 0.060 | 0.127 | **0.133** | 0.180 | 0.02 |
| Dense | 0.140 | 0.260 | **0.320** | 0.453 | 0.48 |

At k = 5, the number of chunks the LLM actually sees, dense search finds a correct page 2.4 times more often. BM25 is almost blind on metrics questions:
- They ask about "capital expenditure", but the page says "Purchases of property, plant and equipment" (a **synonym problem**).
- Their gold pages are long, number-heavy tables, and BM25's length penalty pushes those down.

On wordy "novel" questions BM25 is about as good as dense (0.28 vs 0.30). The two retrievers fail in different ways, which motivates **hybrid search** in R2.

BM25 was deliberately **not tuned further**: tuning its settings on test questions would be unfair, and naive RAG should stay simple. Two bugs were fixed before measuring:
- A junk "fy" token became a "magnet" for every FY question. Fix: only the digit pieces of mixed tokens are kept, so `fy2018` also adds `2018`.
- The default `epsilon` gave "the" a higher weight than "cash". Fix: `epsilon = 0`.

## Keeping the comparison fair

R0 (no documents), R1 and R1-dense use **the same instructions**:
- show any calculation in one line;
- end with `Final answer:`;
- say `I cannot answer` if the answer isn't known.

The RAG runs add only one rule, "use only the context below", plus the 5 chunks, each labelled with its report and page, e.g. `[Source 1: 3M_2018_10K, page 59]`. So any accuracy gap comes from the retrieved documents, not from a different prompt. The prompt is about 2,000 tokens, well inside the 8,192-token context window.

## How it is implemented (notebook 03)

1. **`dense_search(question)`** embeds the question with the bge query prefix and returns the 5 closest chunks from FAISS. It returns the same format as `bm25_search`, so both retrievers plug into the same loop.
2. **`build_prompt_rag(row, hits)`** builds the shared instructions + context rule + 5 labelled chunks + the question.
3. **`run(run_id, config_name, search)`** is the R0 loop turned into one reusable function. `search=None` means no retrieval (R0); otherwise it retrieves, builds the prompt and makes one LLM call. It writes one JSON line per question to `runs/<run_id>.jsonl` (`R1_bm25`, `R1_dense`), using the same log fields as R0 plus the 5 retrieved `(report, page)` pairs. It **resumes** after a Colab disconnect: questions already answered are skipped, and failed ones are retried.
4. **Log check:** Recall@5 is recomputed from the `retrieved` field and must equal 0.133 (R1) and 0.32 (R1-dense). This proves each run used the intended retriever.
5. **Quick grade** on the 135 test questions, with the same grader as R0: numbers are checked by Python first, then the gpt-oss-120b judge. Saved as `runs/R1_bm25_grades_quick.csv` and `runs/R1_dense_grades_quick.csv`.
6. **Comparison table** R0 / R1 / R1-dense (overall, by question type, refusals) and a bar chart, `figures/baselines_r0_r1.png`.

## How the errors are analysed

Each wrong RAG answer falls into one of two groups:

- **Gold page missed.** The model never saw the answer. The fix is better search: hybrid BM25 + dense, company/year filters, query rewriting.
- **Gold page retrieved but wrong.** The model misread the table or got the arithmetic wrong. The fix is better reasoning: the calculator tool and the answer grader.

This split shows which agentic component should help most, and it motivates each part of R2. With dense Recall@5 at 0.32, about two thirds of questions fall in the first group even before the LLM answers: retrieval is the main bottleneck.

## Results (135 test questions)

| Run | Overall | Domain | Metrics | Novel | Refused |
|---|---|---|---|---|---|
| R0, no retrieval | 16.3% | 24% | 4% | 20% | 17.0% |
| R1, naive (BM25) | _to fill_ | | | | |
| R1-dense | **25.9%** | 15.6% | 37.8% | 24.4% | 56.3% |

R0 domain accuracy is 26.7% in this re-grade (24.4% in the first grading of the same answers). The judge is not deterministic on borderline answers.

### R1-dense: answers by retrieval outcome (135 test questions, test Recall@5 = 33.3%)

| | correct | refused | wrong | total |
|---|---|---|---|---|
| gold page retrieved | 28 | 4 | 13 | 45 |
| gold page missed | 7 | 72 | 11 | 90 |
| total | 35 | 76 | 24 | 135 |

**What this shows**
- **Documents help most where memory fails:** metrics questions go from 4.4% (R0) to 37.8%. The model cannot remember exact figures but reads them correctly from the page.
- **Hallucinations drop sharply:** wrong answers fall from 90 (R0) to 24. The "use only the context" rule turns guesses into honest refusals: 72 of the 90 retrieval misses are refusals.
- **Domain questions drop** (26.7% → 15.6%). They need general financial reasoning, and the model now refuses when the chunks don't state the answer, even when it could reason from memory. Grounding has a cost.
- **Retrieval is the bottleneck.** When a gold page is retrieved, 62% of answers are correct (28/45). For two thirds of questions the gold page never arrives, which motivates hybrid search, company/year filters and query rewriting in R2. The 13 "retrieved but wrong" answers motivate the calculator.
