# ---------- Paths ----------
# Root folder of the project in Google Drive
PROJECT_DIR = '/content/drive/MyDrive/CE893'
# Folder with the FinanceBench JSONL files
DATA_DIR = PROJECT_DIR + '/data'
# Folder with the downloaded PDFs
PDF_DIR = PROJECT_DIR + '/pdfs'
# Folder with the extracted page text
PARSED_DIR = PROJECT_DIR + '/parsed'
# Folder with the saved search indexes
INDEX_DIR = PROJECT_DIR + '/indexes'
# Folder with the experiment logs
RUNS_DIR = PROJECT_DIR + '/runs'
# Folder with the cached LLM answers
CACHE_DIR = PROJECT_DIR + '/cache'

# ---------- Reproducibility ----------
# Fixed random seed so every run can be repeated exactly
# if the seed not 42 , the data will be random and there will be data leakage , and u will not compare changes , so seed 42 will pick random once
SEED = 42
# Number of dev questions per question type (3 types x 5 = 15 dev questions)
DEV_PER_TYPE = 5 # development questions (5 domain , 5 metric , 5 novel) ,
# others would be for testing , no to not overfit

# ---------- Main LLM (runs locally with Ollama) ----------
# Ollama model tag of Qwen3.5-9B (4-bit, about 6.6 GB)
# the brain , it takes 6.6gb from the vram
LLM_MODEL = 'qwen3.5:9b'
# Address of the local Ollama server
# ollama is considered as the engine
# python sends questions to this local host
OLLAMA_URL = 'http://localhost:11434'
# Temperature 0 = the most deterministic answers
TEMPERATURE = 0 # (may change later)
# Context window in tokens (enough for the question plus 5-8 chunks)
NUM_CTX = 8192
# Maximum tokens the model may write per answer (keeps calls fast)
MAX_NEW_TOKENS = 512
# Thinking mode off: faster and fewer tokens for short graph steps 
THINK = False # (may change later)

# ---------- Judge LLM (free Groq API) ----------
# Bigger model used only to mark answers correct or incorrect
JUDGE_MODEL = 'openai/gpt-oss-120b'
# Groq's OpenAI-compatible chat endpoint
# can run 120 b parameters , 300 tokens per prompt
GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions'

# ---------- Retrieval ----------
# Open-source embedding model 
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
# 1500 Characters per chunk -> roughly 250 words
CHUNK_SIZE = 1500
# Characters shared between neighbouring chunks  , check previous 200 words
CHUNK_OVERLAP = 200
# Number of chunks given to the LLM
TOP_K = 5

# ---------- Agentic switches (used for the Week 3 ablations) ----------
# Send simple questions down the cheap path
USE_ROUTER = True
# Combine BM25 and dense search
USE_HYBRID = True
# Filter chunks by company and year
USE_FILTERS = True
# Rewrite the query when evidence is weak
USE_REWRITE = True
# Let Python do the arithmetic
USE_CALCULATOR = True
# Check the answer against the evidence
USE_GRADER = True
# Maximum number of retrieve-again loops (stopping rule)
MAX_RETRIES = 5
import time
import requests


def call_llm(prompt, json_mode=False):
    body = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": THINK,
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_ctx": NUM_CTX,
            "num_predict": MAX_NEW_TOKENS,
        },
    }
    if json_mode:
        body["format"] = "json"  # Ollama forces valid JSON output

    start = time.time()
    response = requests.post(OLLAMA_URL + "/api/chat", json=body, timeout=600)
    response.raise_for_status()
    data = response.json()
    return {
        "text": data["message"]["content"],
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "completion_tokens": data.get("eval_count", 0),
        "latency_s": round(time.time() - start, 2),
    }