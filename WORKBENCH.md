# Workbench (replaces Streamlit)

## Structure

```
api/main.py              FastAPI
api/schemas.py
api/serialize.py
src/retrieval_v2/debug_trace.py   (read-only trace)

web/src/app/query/       Query Workspace
web/src/app/debug/       Retrieval Debugger
web/src/app/label/       Human Labeling
web/src/components/      Table, evidence, ui
```

## APIs

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/query` | Full pipeline |
| POST | `/retrieve/debug` | BM25/dense/RRF/rerank trace |
| GET | `/eval/queries` | Pool IDs |
| GET | `/eval/pool?query_id=&annotator=` | Blind candidates |
| POST | `/eval/submit` | Save labels |
| GET | `/users/{id}` | User drilldown |

## Run

```bash
pip install -r api/requirements.txt
chmod +x scripts/run_api.sh && ./scripts/run_api.sh

cd web && npm install && npm run dev
```

Open http://localhost:3000 — proxy to :8000 via `next.config.js` rewrites.

## Migration from Streamlit

1. Stop `streamlit run app/streamlit_app.py`
2. Start API + `web` dev server
3. Export eval pools once: `python scripts/eval_export_pools.py`

`app/streamlit_app.py` kept but deprecated.
