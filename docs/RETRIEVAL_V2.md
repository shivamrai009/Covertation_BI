# Hybrid Retrieval V2 (PoC)

Retrieval-only upgrade: user-turn index, BM25 + dense + RRF + mandatory rerank, user-level ranking, non-circular eval hooks.

## Architecture

```mermaid
flowchart TD
  Q[Query] --> P[Planner / QueryPlan]
  P --> M[Metadata narrow on user_turns]
  M --> B[BM25 top 200]
  M --> D[Dense ANN top 200]
  B --> RRF[RRF fusion k=60]
  D --> RRF
  RRF --> RR[Reranker top 50]
  RR --> U[User aggregation + recency + multi-hit]
  U --> E[Evidence: best chunk per user]
  E --> OUT[Top-K RetrievedHit]
```

## Why user-turn retrieval?

| Problem (chunk index) | User-turn fix |
|----------------------|---------------|
| Assistant boilerplate in chunk_text pollutes vectors | Index **user messages only** |
| Mean-pooled vectors blur intent | One embedding per user utterance |
| Chunk spans multiple topics | Turn-level precision; chunks only for **evidence** |

## Scoring

**RRF** (per message_id):

\[
\text{RRF}(d) = \sum_i \frac{w_i}{k + \text{rank}_i(d)}, \quad k=60
\]

**User-level final score:**

\[
S_u = w_r \cdot \max \text{rerank} + w_f \cdot \max \text{RRF} + \beta \cdot (h-1) + w_{rec} \cdot \text{recency}(t)
\]

Defaults: \(w_r=0.45, w_f=0.45, \beta=0.05, w_{rec}=0.08\).

## BM25 (PoC: `rank_bm25`)

- Tokenizer: NFKC lowercase, keep Devanagari/Telugu/Tamil blocks, whitespace split.
- **PoC:** `rank_bm25.BM25Okapi` over `user_turns.text`, cache `.cache/bm25_user_turns.pkl`.
- **Prod:** OpenSearch `standard` + `hi_analyzer` / ICU normalize; or Postgres `pg_bm25` / Vespa lexical.

| Option | Hinglish | Ops | PoC |
|--------|----------|-----|-----|
| rank_bm25 | Good | In-memory rebuild | **Recommended** |
| SQLite FTS5 | OK | Single file | Fallback |
| OpenSearch | Best | Cluster | Production |

## Dense retrieval

| Setting | Default | Production |
|---------|---------|------------|
| Model | `intfloat/multilingual-e5-small` | `BAAI/bge-m3` |
| ANN | Chroma HNSW `cosine` | Same / Qdrant |
| Query prefix | `query: ` / `passage: ` | Model-specific |

Env: `RETRIEVAL_EMBEDDING_MODEL=BAAI/bge-m3` (1024-d; rebuild index after change).

## Reranker

| Model | Multilingual | Latency (50 pairs, CPU) |
|-------|--------------|------------------------|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Moderate | ~1–3s **(PoC default)** |
| `BAAI/bge-reranker-v2-m3` | Strong | ~5–15s |

`USE_RERANKER=0` skips rerank (RRF-only fallback).

## Contamination prevention

- User-only index (no assistant in ANN/BM25).
- `audit_turn`: topic must match **user text**; min dense/RRF/rerank thresholds.
- V2: `ALLOW_FILTER_RELAXATION_V2=0` (default) — no silent filter widening.

## Enable V2

```bash
pip install -r requirements.txt
python scripts/build_all.py          # ingest → chunk → chunk index
python scripts/06_build_user_turns.py
export USE_RETRIEVAL_V2=1
streamlit run app/streamlit_app.py
python scripts/run_eval.py
```

## Rollback

```bash
unset USE_RETRIEVAL_V2   # or USE_RETRIEVAL_V2=0
```

Chunk index (`conversation_chunks`) unchanged; pipeline uses V1 automatically.

## Files

| Create | Purpose |
|--------|---------|
| `src/retrieval_v2/*` | Engine, BM25, dense, RRF, rerank, ranking |
| `src/retrieval_bridge.py` | Feature flag router |
| `scripts/06_build_user_turns.py` | Build user-turn index |
| `eval/qrels/manual_qrels.yaml` | Human labels |
| `docs/RETRIEVAL_V2.md` | This doc |

| Modify | Change |
|--------|--------|
| `src/config.py` | V2 flags |
| `src/db.py` | `user_turns` schema |
| `src/sql_builder.py` | `table=user_turns` |
| `src/pipeline.py` | bridge |
| `src/eval_metrics.py` | NDCG/MRR/Recall@50 |

## Migration order

1. `06_build_user_turns.py` (no flag needed)
2. `USE_RETRIEVAL_V2=1` in `.env`
3. Label `eval/qrels/manual_qrels.yaml`
4. Tune `MIN_DENSE_SCORE`, `RERANK_CANDIDATES` on eval

## Expected improvements

- Higher **precision** (user-only, rerank, strict topic guard)
- Better **lexical** hits (lender names, exact complaint phrases via BM25)
- Lower **contamination** (assistant excluded from index)
- Honest **eval** when human qrels added (NDCG/MRR vs circular P/R)
