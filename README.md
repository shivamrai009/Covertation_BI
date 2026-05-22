# Conversation BI PoC

Local hybrid RAG for Hinglish / Indian-language customer conversations.

## Design principles

| Layer | What runs | Re-run when keywords change? |
|-------|-----------|------------------------------|
| **Chunk boundaries** | Cached **per-message** multilingual embeddings | No |
| **Chunk vectors (Chroma)** | Mean of message embeddings in chunk | No |
| **Topics / lenders** | `topics.yaml` regex **+** E5 prototype similarity | **Yes — metadata only** (`05_backfill_metadata.py`) |
| **Query planner** | **Gemini** (one small call per query) | N/A |
| **Answer** | **Evidence-only template** (default) | N/A |

## Prerequisites

- Python 3.9+
- `GEMINI_API_KEY` in `.env` (query planning only)
- Multilingual embeddings: `USE_SENTENCE_TRANSFORMERS=1` (default) — downloads `intfloat/multilingual-e5-small` once

```bash
cp .env.example .env
# edit .env with your Gemini key
```

## Setup

```bash
cd conversation-bi-poc
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data: `data/conversations.json` → Raindrop export.

## Build index

```bash
python scripts/build_all.py
```

Steps: ingest → chunk (embeds missing messages into SQLite cache) → index (mean-pool vectors).

## Add / change keywords (no re-embedding)

1. Edit [`config/topics.yaml`](config/topics.yaml)
2. Run:

```bash
python scripts/05_backfill_metadata.py
```

Chunk boundaries and Chroma **vectors stay the same**; only `topics`, `lenders`, `sentiment_proxy` update.
Topics use **keyword regex ∪ multilingual E5 prototypes** (`topic_prototypes` in `config/topics.yaml`).

## Query

```bash
python scripts/04_query.py "Find users discussing settlement offers"
```

## Streamlit

```bash
streamlit run app/streamlit_app.py
```

## Anti-hallucination

- Answers quote **verbatim** lines from retrieved chunks (default).
- Gemini is **not** used for answers unless `USE_LLM_FOR_ANSWER=1`.
- Retrieval uses multilingual embeddings + SQL metadata filters.

## Eval

```bash
python scripts/run_eval.py
```
