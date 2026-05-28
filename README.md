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

Data: `data/conversations.json` → Raindrop export or Oolka chat-history API.

**Oolka API → ingest format**

```bash
# Save curl response to oolka_conv.json, then:
python scripts/ingest_oolka.py -i oolka_conv.json -o data/oolka_import.json
# Or merge into conversations.json (upsert by conversation_id):
python scripts/ingest_oolka.py -i oolka_conv.json --merge
# When you have user_id:
python scripts/ingest_oolka.py -i oolka_conv.json --user-id YOUR_USER_ID --merge
python scripts/01_ingest.py   # or scripts/build_all.py
```

Until `user_id` is known, converted rows use placeholder `PENDING_USER_ID` (replace later via `--user-id` and re-merge).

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

## Web workbench

```bash
./scripts/run_api.sh          # FastAPI :8000
cd web && npm install && npm run dev   # Next.js :3000
```

## Anti-hallucination

- Answers quote **verbatim** lines from retrieved chunks (default).
- Gemini is **not** used for answers unless `USE_LLM_FOR_ANSWER=1`.
- Retrieval uses multilingual embeddings + SQL metadata filters.

## Eval

```bash
python scripts/run_eval.py
```
