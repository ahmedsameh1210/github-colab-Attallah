# CE893 Project — Progress Report

*When Is Agentic RAG Worth It? A Corrective, Tool-Using Agentic RAG System for Question Answering over Company Financial Reports*

Module: CE893 Generative Artificial Intelligence (University of Essex). Deadline: Fri 4 Dec 2026. Status updated 30 Nov 2026 (all results final).

## 1. Project status

- The proposal was accepted. It names Qwen3.5-9B as the main LLM, which is the current plan.
- **Compute:** Colab free T4 (15 GB VRAM, 12 GB RAM). Drive folders under `/content/drive/MyDrive/CE893/`: data, pdfs, parsed, indexes, runs, cache, figures, report. `config.py` sits directly inside `CE893/`. Kaggle is the fallback for long runs (R2 etc.) when Colab GPU limits are hit.
- New Colab notebooks start on a CPU runtime: always set Runtime → T4 GPU before embedding.
- After any Colab restart or disconnect, re-run setup (mount, config, start Ollama, load data). A dead Ollama server gives "Connection refused" on `localhost:11434`. The first LLM call after idle has a ~20–30 s cold start, so make a warm-up call before timed runs.

### Notebook `00_setup_smoke_test.ipynb` — DONE
- Ollama installed; smoke tests passed with `qwen3.5:9b`: plain answer, JSON output, long RAG-sized prompt (~3.45 s per call). Run-log format fixed. Groq judge test passed (key in Colab Secrets).

### Notebook `01_data_and_pdfs.ipynb` — DONE
- Data loaded: df_q 150×11 (incl. `dataset_subset_label` = OPEN_SOURCE); df_docs 361 catalogue rows. All 10 checks PASS; every evidence item comes from the question's own report.
- **84 unique reports** used (`data/dataset_summary.csv`).
- Fixed split `data/split.csv` (financebench_id, question_type, split): 15 dev (5 per type) and 135 test (45 per type).
- PDFs: 84/84 downloaded (GitHub raw `pdfs/{doc_name}.pdf`, `%PDF` check).
- Parsing with PyMuPDF: `parsed/<doc_name>.jsonl`, one line per page {doc_name, page (0-based), text}. **12,013 pages, 65 empty** (WALMART_2019_10K 29, AMCOR_2020_10K 10; these are image pages).
- Parsing test (lowercase + collapse whitespace; exact match, else fuzzy ≥ 0.8 word share, else page ±1): **189 evidence items: 68 exact, 114 fuzzy, 0 neighbour, 7 missing → 96.3% found on the correct page; no page-offset errors.**
  - The 7 missing items are on non-empty pages, likely tables: 04660 (BLOCK_2016 p67), 07661 (BLOCK_2020 p89), 10130 (CORNING_2020 p69, p71), 02981 (CORNING_2021 p64), 05915 (CVSHEALTH_2018 p301, p303).
  - Not fixed; to be checked in error analysis.
- Limitation: the corpus is only the 84 reports referenced by the open-source questions.

### Notebook `02_chunks_index_recall.ipynb` — DONE
- **Chunking:** LangChain `RecursiveCharacterTextSplitter` (1,500 / 200). Each page is chunked on its own (one page number per chunk); empty pages and pieces under 30 characters are skipped; plain text with no company header (keeps the filter ablation fair).
  - **35,832 chunks (2.98 per page), median length 1,406 (IQR 1,142–1,463).** Saved to `indexes/chunks.jsonl`.
- **Embeddings:** bge-small on T4 → (35832, 384), ~6 min. FAISS `IndexFlatIP` in `indexes/faiss.index` (row i = chunk i). Query prefix: "Represent this sentence for searching relevant passages: ".
- **Example (3M FY2018 capex):** the dense top 5 were all 3M but from the wrong report or year; gold page 59 was missed. This illustrates several reports of the same company plus a synonym problem, and motivates metadata filters, BM25 hybrid and query rewriting.
- **Dense Recall@k** (report + page must match), saved to `data/recall_dense.csv`:
  - Overall: @1 0.14, @3 0.26, **@5 0.32**, @10 0.453.
  - By type: domain-relevant 0.12/0.16/0.18/0.28; metrics-generated 0.20/0.34/0.48/0.66; novel-generated 0.10/0.28/0.30/0.42.
  - Multi-page questions (35), all pages found: @1 0.0, @3 0.029, @5 0.057, @10 0.171.
  - Interpretation: retrieval is the main bottleneck. With TOP_K = 5 the LLM never sees the right page for about 2/3 of questions, which caps what R1 can score.

### Notebook `03_baselines_R0_R1.ipynb` — DONE
- `call_llm` lives in `config.py` (returns text, prompt_tokens, completion_tokens, latency_s). Cache not added yet; planned before the agent notebook.
- **Shared prompt (frozen, tuned on dev only).** `INSTRUCTIONS` is reused word for word by R0, R1 and R1-dense; the RAG runs add only the context block and "use only the context".
  > You are a financial analyst answering questions about a company's financial report. Rules: If a calculation is needed, show it in one line first. Then give the answer on a last line starting with "Final answer:". The final answer must be short: a number with units (e.g. USD 1,577 million or 12.5%), or one or two sentences for non-numeric questions. If you cannot answer, write exactly: Final answer: I cannot answer.
- **R0 (no retrieval) — DONE**, `runs/R0.jsonl`, 150/150, 0 errors. 28 refusals (18.7%); mean latency 6.40 s; mean tokens in/out 161 / 184.
- **R0 quick grade (135 test questions, `runs/R0_grades_quick.csv`):** correct 22 (16.3%), wrong 90 (66.7%), refused 23 (17.0%). By type: domain-relevant 0.24, **metrics-generated 0.04**, novel-generated 0.20.
  - Low memorisation of exact figures. Correct answers are mostly general knowledge.
  - Without documents the model **hallucinates far more than it refuses** (67% wrong vs 17% refused), which motivates RAG.
- **First grader** (refined in notebook 04):
  - Only the text after the last "Final answer:" is graded; "I cannot answer" → refused.
  - Pure-number gold → Python rule: within 1%, allowing ×100 and ×1000.
  - Otherwise → gpt-oss-120b judge (CORRECT / INCORRECT; a contradicting number counts as wrong). Sleeps 2 s per row (Groq 30 RPM).
- **Judge findings:**
  - The strict "contradicting number = wrong" rule is a deliberate choice.
  - The judge is probably too harsh on a few answers (3M dividends, AmEx regions).
  - It is **not deterministic** on borderline answers, even at temperature 0.
- **Naive RAG definition:** Singh et al. define Naive RAG as keyword retrieval (TF-IDF / BM25). So **R1 = BM25 top 5 → one answer** and **R1-dense = FAISS/bge top 5 → one answer**.
- **BM25 index** (`rank_bm25`, same chunks):
  - **Tokeniser:** lowercase `[a-z0-9]+`; for letter-digit mixes only the digit pieces are added (`fy2018` → also `2018`). Adding letter pieces had created a junk rare token "fy" that became a magnet chunk for every FY question.
  - **`BM25Okapi(corpus, epsilon=0)`:** with the default epsilon, common words ("the", "is") got IDF 2.02, more than "cash" (1.43). That pushed number tables to the bottom of the ranking (metrics Recall@10 = 0). With epsilon = 0, common words get IDF 0.
  - **3M example:** BM25's top 5 were all from the correct report, but page 59 was missed (synonym problem). Dense found the right meaning but the wrong years. The two are complementary, which motivates hybrid search + filters + rewriting.
  - **BM25 Recall@k** (`data/recall_bm25.csv`): overall @1 0.060, @3 0.127, **@5 0.133**, @10 0.180. By type: domain 0.06/0.10/0.10/0.12; **metrics 0.02/0.02/0.02/0.06**; novel 0.10/0.26/0.28/0.36. BM25 finds the right report for 34/50 metrics questions (top 10) but rarely the right page.
  - Decision: stop tuning BM25 (tuning on test questions would be unfair).
- **R1 and R1-dense implementation (27 Nov)** — full write-up in [`naive_rag_section.md`](naive_rag_section.md):
  - `dense_search()` returns the same format as `bm25_search()`, so both plug into one loop.
  - `build_prompt_rag()`: shared `INSTRUCTIONS` + "use only the context" + 5 chunks labelled `[Source i: report, page p]` + the question (~2,000 tokens).
  - **`run(run_id, config_name, search)`:** the R0 loop as one reusable function (`search=None` → R0). It logs the 5 retrieved `(report, page)` pairs and resumes after disconnects. It runs `R1` (BM25) and `R1_dense`, about 25 min each.
  - Log check: Recall@5 recomputed from the `retrieved` field must equal 0.133 / 0.32.
  - `quick_grade()` on the 135 test questions → `runs/R1_bm25_grades_quick.csv`, `runs/R1_dense_grades_quick.csv`.
  - Comparison table R0 / R1 / R1-dense plus a bar chart (`figures/baselines_r0_r1.png`).
  - Error split per RAG run: **gold page missed** (→ better search) vs **gold page retrieved but wrong** (→ calculator / grader).
  - Code tested end to end on a 3-report subset with a stand-in LLM; real numbers come from the GPU run.
  - **R1-dense result (135 test):** 25.9% correct (35), 17.8% wrong (24), 56.3% refused (76). By type: domain 0.156, **metrics 0.378**, novel 0.244. Test hit@5 = 33.3%.
    - Gold page retrieved (45): 28 correct / 4 refused / 13 wrong.
    - Gold page missed (90): 7 correct / 72 refused / 11 wrong.
    - Takeaways: documents fix metrics (4% → 38%); hallucinations fall (90 → 24 wrong) as guesses become refusals; domain drops (27% → 16%) because grounding blocks general reasoning; retrieval is the bottleneck (62% correct when the page arrives).
  - **R1 naive (BM25) result (135 test):** 13.3% correct (18), 11.1% wrong (15), 75.6% refused (102). By type: domain 0.111, metrics 0.022, **novel 0.267**. Test hit@5 = 14.1% (19).
    - Gold page retrieved (19): 13 correct / 1 refused / 5 wrong.
    - Gold page missed (116): 5 correct / 101 refused / 10 wrong.
    - Takeaways: naive RAG scores **below R0** (13.3% vs 16.3%) because bad retrieval plus the grounding rule makes the model refuse; when the page is found, both readers are similar (68% BM25, 62% dense), so the R1 / R1-dense gap is retrieval. BM25 is best on wordy novel questions, dense on metrics, which motivates hybrid search.
  - Note: R1-dense was first run under the name `R1` (first notebook version); a corrected copy is `runs/R1_dense.jsonl`. Naive BM25 R1 is logged as `runs/R1_bm25.jsonl`. Stored grades are reused, never re-graded (judge non-determinism).

### Notebook `04_agentic_rag.ipynb` — built, dev-tested, frozen; R2 run done
**Design (final):** a fixed LangGraph graph. Every question: router → company/year filter → corrective retrieval (dense search, grade, rewrite, max 3 rounds) → [complex route only: calculator] → answer with the same frozen prompt as R1. Prompts were tuned on the 15 dev questions only, then frozen.

- **§1 Setup + reuse:** the notebook-03 functions (BM25, dense search, prompt, grader) were copied and verified: Recall@5 reproduced exactly (0.133 / 0.320).
- **§2.1 Company/year extraction (rules, no LLM):**
  - Whole-word match of each corpus company against its name, its report-name prefix, and 4 market nicknames (AMEX, JnJ, JPM, MGM; added after inspecting extraction misses). Years: the latest 4-digit or two-digit fiscal year (FY22 → 2022).
  - **Company found for 147/150 (0 wrong; the other 3 questions name no company). Year found for 141, correct for 137.** The 4 wrong years are forward/backward-looking questions (e.g. "forecasting for FY2023" answered from the FY2022 report).
- **§2.2 Filter with fallbacks:** company + year → company only → no filter. Used company + year for 136 questions, company only for 11, none for 3. **The question's own report stays searchable for 149/150** (lost: the JnJ "expected in FY2023" question).
- **§2.3–2.4 Retriever choice (Recall@5 on all 150, no LLM):**

  | Retriever | Domain | Metrics | Novel | Overall |
  |---|---|---|---|---|
  | BM25 (R1) | 0.10 | 0.02 | 0.28 | 0.133 |
  | Dense (R1-dense) | 0.18 | 0.48 | 0.30 | 0.320 |
  | BM25 + filter | 0.24 | 0.22 | 0.36 | 0.273 |
  | Dense + filter | 0.28 | 0.80 | 0.40 | 0.493 |
  | Hybrid (RRF) | 0.20 | 0.20 | 0.32 | 0.240 |
  | Hybrid + filter | 0.24 | 0.66 | 0.36 | 0.420 |
  | Hybrid + filter + dedupe | 0.30 | 0.68 | 0.40 | 0.460 |
  | **Dense + filter + dedupe** | **0.30** | **0.82** | **0.42** | **0.513** |

  - **The filter is the biggest win** (dense 0.320 → 0.493; metrics 0.48 → 0.80).
  - **Hybrid RRF lowered recall:** weak BM25 pushes good dense results out of the top 5, a negative result. So `USE_HYBRID = False` in R2.
  - **Page de-duplication helps** (5 different pages instead of repeats).
  - **R2 uses dense + filter + dedupe.** Note: chosen on all 150 questions' gold pages (no LLM answers involved), a mild selection on test; the 15-question dev set is too small to separate the options.
- **§3 LLM counter + router:** every call goes through `llm()`, which sums calls, tokens and latency per question. Router (JSON, own examples, default "complex"): dev 7 simple / 8 complex, sensible per type, ~0.6 s per question.
- **§4 Corrective retrieval (one LLM call grades the 5 chunks and proposes a rewritten query in financial-statement wording):**
  - **Worked example:** 3M FY2018 capex. The first search missed the gold page; the grader marked nothing relevant and rewrote the query to "…purchases of property, plant and equipment"; round 2 found **page 59**.
  - Dev (15): Recall@5 **0.33 → 0.47**; rounds 1: 9, 2: 2, 3: 4. Weakness: it sometimes accepts evidence that lacks the gold page.
- **§5 Calculator:** the LLM extracts named values + a formula (JSON); Python computes it safely (names replaced by numbers, then only digits and `+ - * / ( )` allowed before evaluation). Dev metrics: **4/5 correct** (e.g. Activision fixed-asset turnover 24.26 exact). The 1 miss was a **reading** error (wrong operating-income figure), not arithmetic.
- **§6 Graph + design fix:** a first version sent "simple" questions through one search with no grading. The 3M smoke test showed that this skips the most useful step, so the final graph applies corrective retrieval to **all** questions, and the route only decides whether the calculator runs.
- **Dev result (15 questions): R2 46.7% (7 correct / 4 wrong / 4 refused) vs R1-dense 26.7% (4 / 3 / 8).** Cost: **4.2 LLM calls, 17.2 s, ~8,600 tokens per question** (R1-dense: 1 call, ~9 s, ~2,600 tokens).
- **R2 FINAL (135 test): 45.9% correct (62), 33.3% wrong (45), 20.7% refused (28).** By type: domain 0.311, **metrics 0.711**, novel 0.356 (`runs/R2_grades_quick.csv`, `runs/final_comparison.csv`).
  - **McNemar exact test (discordant pairs):** R2 vs R1-dense 32 vs 5; R2 vs R1 BM25 52 vs 8; R2 vs R0 48 vs 8; **all p < 0.0001**.
  - **Trade-off:** refusals fall (R1-dense 56.3% → 20.7%) but wrong answers rise (17.8% → 33.3%): net +27 correct for +21 wrong. Worth a Discussion paragraph (in finance a wrong number can be worse than "I don't know").
  - **RQ3:** ~3.6× input tokens, 4.3× calls and 2.2× latency vs R1-dense for +20 points overall. Gain is largest on metrics (+33 points), then domain (+16), then novel (+11).
- **R2 run** (`runs/R2.jsonl`, 0 errors). Process and cost on the 135 test questions:
  - **Recall@5: first search 0.533 → final 0.615** after grading/rewriting (R1-dense 0.333, R1 BM25 0.141).
  - Routes: 95 complex / 40 simple. Rounds: 1 = 89, 2 = 12, 3 = 34. Calculator produced a result for 58 questions.
  - **Refusals: 28** (R1-dense 76, R1 BM25 102): the agent answers far more often.
  - **Cost per question: 4.30 LLM calls, 8,820 tokens in / 278 out, 21.2 s** (simple route 3.4 calls, 6,154 tokens, 14.2 s; complex route 4.7 calls, 9,942 tokens, 24.1 s). R1-dense: 1 call, 2,432 / 137 tokens, 9.4 s.

## 2. The project

**Main reference:** Singh et al., *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG*, arXiv:2501.09136.
- **Intro:** standard RAG is static and linear (retrieve once, then answer).
- **RAG paradigms:** Naive RAG uses keyword retrieval (TF-IDF, BM25); Advanced RAG uses dense retrieval.
- **§3:** agentic patterns: planning, tool use, reflection, multi-agent collaboration.
- **§5.4 Corrective RAG:** grade the retrieved documents; if they are weak, rewrite the query and retrieve again. No web search here: answers must come from the filing.
- **§5.5 Adaptive RAG:** route each query by complexity (here: two paths, simple and complex).
- **§10.1:** agentic RAG is not always worth its cost (hence the title and RQ3).
- **§10.4:** explicit stopping rules (hence the cap on retries).
- **§10.5 / §12.2:** evaluate the process (tool calls, cost), not only the answers.
- **§10.6:** gains are largest in structured domains such as finance.

**Other references:** Islam et al., *FinanceBench*, arXiv:2311.11944 (2023); Yan et al., *Corrective Retrieval Augmented Generation* (2024).

**Problem:** financial reports are long and full of tables, and answers often need several numbers plus arithmetic. In the FinanceBench paper, GPT-4-Turbo with retrieval answered wrongly or refused on 81% of questions.

**Research questions:**
- **RQ1:** Does agentic RAG beat naive RAG on financial QA?
- **RQ2:** Which components help most? (answered from the retrieval comparison and R2's process logs; full ablation runs were cut for time)
- **RQ3:** For which question types is the extra cost of agentic RAG justified?

## 3. System design

**Baselines:** R1 naive RAG = BM25 top 5 → one LLM answer; R1-dense = bge embeddings (FAISS) top 5 → one LLM answer.

**Agentic RAG with LangGraph (final, fixed graph):**
1. **Router:** simple / complex (one JSON call). Company and year are extracted by rules, not the LLM.
2. **Company/year filter** with fallbacks (company + year → company only → none).
3. **Corrective retrieval** for every question: dense search inside the filtered reports (page de-duplicated) → the grader marks relevant chunks and may rewrite the query → max 3 rounds (stopping rule).
4. **Calculator** (complex route only): LLM → values + formula as JSON; Python computes it safely.
5. **Answer:** the same frozen R1 prompt plus the calculator line.

Dropped from the original plan: BM25 hybrid (lowered recall), the separate reflection grader, and the ablation runs (time).

## 4. Models and compute
- **Main LLM:** Qwen3.5-9B (Apache 2.0, 4-bit via Ollama, `qwen3.5:9b`), THINK = False. Fallback if too slow: Qwen3.5-4B.
- **Judge LLM:** `openai/gpt-oss-120b` on the Groq free tier (30 RPM, 1K requests/day). It is a different, bigger model, so the system doesn't mark its own homework. Numbers are checked by Python rules first.
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384 numbers per chunk).
- **Cost target:** £0 (Colab / Kaggle free GPUs).

## 5. Settings (`config.py`)
- **Paths:** PROJECT_DIR = `/content/drive/MyDrive/CE893`, plus DATA_DIR, PDF_DIR, PARSED_DIR, INDEX_DIR, RUNS_DIR, CACHE_DIR.
- **Split:** SEED = 42; DEV_PER_TYPE = 5 → 15 dev / 135 test, never re-drawn.
- **LLM:** TEMPERATURE 0, NUM_CTX 8192, MAX_NEW_TOKENS 512, THINK False.
- **Retrieval:** CHUNK_SIZE 1500, CHUNK_OVERLAP 200, TOP_K 5. BM25: k1 1.5, b 0.75, epsilon 0.
- **Switches:** USE_ROUTER, USE_HYBRID, USE_FILTERS, USE_REWRITE, USE_CALCULATOR, USE_GRADER; MAX_RETRIES.
- **Run-log fields** (one JSON line per question per run): run_id, config_name, financebench_id, question_type, route, answer, retrieved, retrieval_rounds, tool_calls, prompt_tokens, completion_tokens, latency_s, error.

## 6. Dataset: FinanceBench open-source set
- **Source:** `patronus-ai/financebench` (CC BY-NC 4.0). 150 questions: 50 metrics-generated, 50 domain-relevant, 50 novel-generated.
- **Evidence and reports:** 189 evidence items with 0-based page numbers. 35 questions need more than one page. 84 unique reports.
- **Metrics questions** share a template ("...relying on the details shown in the cash flow statement") and their gold pages are mostly financial-statement tables.

## 7. Evaluation plan
- **Correctness:** Python numeric rules first, then the LLM judge; manual check of ~20 answers for judge agreement.
- **Judge improvements (notebook 04):**
  - Store each verdict once, with a one-line reason, as JSON.
  - Soften the wording rule (extra or missing supporting detail is fine); keep the strict number rule.
  - Optional 3-vote majority for borderline answers.
- **Retrieval:** evidence-page Recall@k (k = 1, 3, 5, 10) and "all pages found". Dense and BM25 are done; hybrid comes with the agent.
- **Process and cost:** retrieval rounds, tool calls, tokens and latency per question.
- **Analysis:** by question type and multi-evidence questions; ablations; McNemar test + bootstrap CIs; accuracy vs number of retries.

## 8. Runs
- **R0** no retrieval (**done**, 16.3%).
- **R1** naive RAG, BM25 (**done**, 13.3%).
- **R1-dense** (**done**, 25.9%).
- **R2** full agentic system (**done, 45.9%** test; dev 46.7%).
- Ablation runs R3–R7: **cut** for time.

Each run covers all 150 questions; results are reported on the 135 test questions.

## 9. Plan to the deadline (Fri 4 Dec 2026)
- Notebooks 00–04 ✅; all runs done and graded ✅ (R0 16.3%, R1 13.3%, R1-dense 25.9%, **R2 45.9%**).
- Remaining (minimal): grade R2 on test → one final table (R0 / R1 / R1-dense / R2: accuracy per type + cost per question), optional McNemar → write the report → submit early (target 1–2 Dec).
- Cut for time: notebook-04 judge improvements, the 20-answer manual judge check, ablation runs, bootstrap CIs.

## 10. Risks
- Weak JSON and arithmetic from a small-ish model.
- **Low retrieval recall** (dense @5 0.32, BM25 @5 0.133; tables are hardest).
- Messy PDF tables (7 evidence passages not matched).
- Judge errors on numbers and judge non-determinism on borderline answers.
- Memorisation (R0 shows it is low: metrics 4%).
- Small test set.
- Colab disconnects and GPU limits.
- Library defaults (the BM25 epsilon bug).
- Time.

The system itself is not novel: the contribution is the **analysis** (cost vs accuracy by question type, ablations).
