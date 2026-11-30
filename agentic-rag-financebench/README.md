# When Is Agentic RAG Worth It? — Agentic RAG on FinanceBench

CE893 project. The question: does an **agentic** RAG system (routing, hybrid search, metadata filters, query rewriting, a calculator tool, an answer grader) beat **naive** RAG on financial-report QA, and is the gain worth the extra cost in tokens, latency and LLM calls?

- **Dataset:** [FinanceBench](https://github.com/patronus-ai/financebench) open-source split: 150 questions over 84 public filings (10-K, 10-Q, 8-K, earnings reports).
- **Generator LLM:** Qwen3.5-9B (4-bit) run locally with [Ollama](https://ollama.com) on a free Colab T4 GPU.
- **Judge LLM:** `gpt-oss-120b` on Groq (a different, larger model, so the system does not grade its own answers).
- **Retrieval:** `BAAI/bge-small-en-v1.5` embeddings + FAISS (dense), BM25 (keyword).

Progress report: [`report/project_report.md`](report/project_report.md) · Naive RAG write-up: [`report/naive_rag_section.md`](report/naive_rag_section.md)

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 00 | [`00_setup_smoke_test`](notebooks/00_setup_smoke_test.ipynb) | GPU check, Drive folders, writes `config.py`, installs Ollama, LLM smoke tests (plain, JSON, long prompt), GPU-hour estimate, Groq judge test |
| 01 | [`01_data_and_pdfs`](notebooks/01_data_and_pdfs.ipynb) | Downloads FinanceBench + PDFs, extracts page text, dataset summary, seeded dev/test split (15 / 135), parsing check |
| 02 | [`02_chunks_index_recall`](notebooks/02_chunks_index_recall.ipynb) | Page-level chunking (1,500 chars, 200 overlap → 35,832 chunks), bge-small embeddings, FAISS index, Recall@k |
| 03 | [`03_baselines_R0_R1`](notebooks/03_baselines_R0_R1.ipynb) | **R0** no-retrieval baseline, BM25 index, **R1** naive RAG (BM25 top-5 → one LLM call) and **R1-dense** (FAISS top-5 → one call) via one reusable `run()`, quick grading, comparison, retrieval-miss vs reasoning-error breakdown |
| 04 | [`04_agentic_rag`](notebooks/04_agentic_rag.ipynb) | **R2 agentic RAG** (LangGraph): rule-based company/year filter, retriever comparison (BM25 / dense / RRF hybrid / dedupe), router, corrective retrieval (grade + rewrite), safe Python calculator, R2 run |

## Results so far

**Retrieval (Recall@k: share of questions with at least one gold page in the top k, all 150 questions)**

| Retriever | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| BM25 | 0.060 | 0.127 | 0.133 | 0.180 |
| Dense (bge-small + FAISS) | 0.140 | 0.260 | 0.320 | 0.453 |

With the company/year filter and page de-duplication, dense Recall@5 rises to **0.513** (all 150); R2's corrective loop reaches **0.615** on the 135 test questions (first search 0.533). Full table: [`data/recall_hybrid.csv`](data/recall_hybrid.csv).

**Answer accuracy (135 test questions)**

| Run | Overall | Domain-relevant | Metrics-generated | Novel-generated |
|---|---|---|---|---|
| R0: no retrieval | 16.3% | 26.7% | 4.4% | 17.8% |
| R1: naive RAG (BM25) | 13.3% | 11.1% | 2.2% | 26.7% |
| R1-dense | **25.9%** | 15.6% | 37.8% | 24.4% |
| **R2: agentic RAG** | **45.9%** | 31.1% | 71.1% | 35.6% |

**R2 nearly doubles single-pass dense RAG** (McNemar exact test vs R1-dense: 32 vs 5 discordant questions, p < 0.0001), at about 3.6× the input tokens (4.3 LLM calls, 21 s per question vs 1 call, 10 s). The largest gain is on numeric metrics questions (38% → 71%). R2 refuses far less (21% vs 56%) but answers wrongly more often (33% vs 18%). Full table: [`runs/final_comparison.csv`](runs/final_comparison.csv).

Naive RAG scores *below* no retrieval: BM25 finds a gold page for only 14% of test questions, and the model refuses when the context lacks the answer. When the right page is retrieved, both RAG runs answer 62–68% correctly, so the gap is retrieval. Details: [`report/naive_rag_section.md`](report/naive_rag_section.md).

## Planned runs

| Run | Description |
|---|---|
| R0 | LLM only, no documents (memorisation check) |
| R1 | Naive RAG (survey definition): BM25 top-5, one call |
| R1-dense | Single-pass dense RAG: FAISS top-5, one call |
| R2 | Full agentic system (all switches in `config.py` on) |
| R3–R7 | Ablations: R2 with one component switched off each |

## Repository layout

```
config.py            all settings (paths, models, retrieval, agentic switches) + call_llm()
notebooks/           00 → 03, run in order
data/                small derived files: dev/test split, recall tables, parsing check
runs/                one JSONL log per run (one line per question) + quick grades
report/              progress report + naive RAG write-up
figures/             charts for the report
```

Large files are **not** in the repo and are rebuilt by the notebooks: the PDFs and parsed pages (notebook 01), `chunks.jsonl` and `faiss.index` (notebook 02, ~100 MB together), and the LLM cache.

## How to run

1. Copy this repo into Google Drive as `MyDrive/CE893/` (or change `PROJECT_DIR` in `config.py`).
2. Open the notebooks in Colab with **Runtime → Change runtime type → T4 GPU**.
3. Add a free Groq API key in Colab **Secrets** (key icon) named `GROQ_API_KEY`, with notebook access on. Never paste keys into the code.
4. Run notebooks 00 → 03 in order. Each run loop resumes from its log file, so a disconnect costs nothing.

Local run (any machine with a GPU and Ollama):

```bash
pip install -r requirements.txt
ollama pull qwen3.5:9b
```

## Licence

Code: MIT. FinanceBench data belongs to Patronus AI and is downloaded from their repository under its own licence.
