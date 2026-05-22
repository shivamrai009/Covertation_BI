#!/bin/bash
cd "$(dirname "$0")/.."
exec .venv/bin/uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
