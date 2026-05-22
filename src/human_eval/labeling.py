"""Save/load human judgment sessions."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.human_eval.paths import JUDGMENTS_DIR, POOL_BLIND_DIR
from src.human_eval.qrels import RELEVANCE_GRADES


def load_blind_pool(query_id: str) -> dict:
    path = POOL_BLIND_DIR / f"{query_id}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def list_labelable_queries() -> list[str]:
    return sorted(p.stem for p in POOL_BLIND_DIR.glob("*.yaml"))


def judgment_path(annotator: str, query_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in annotator)
    return JUDGMENTS_DIR / f"{safe}_{query_id}.yaml"


def save_judgment(
    annotator: str,
    query_id: str,
    labels: dict[str, dict],
    *,
    comment: str = "",
) -> Path:
    JUDGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "annotator": annotator,
        "query_id": query_id,
        "labeled_at": datetime.now(timezone.utc).isoformat(),
        "labels": labels,
        "comment": comment,
    }
    path = judgment_path(annotator, query_id)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False)
    return path


def load_judgment(annotator: str, query_id: str) -> dict:
    path = judgment_path(annotator, query_id)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate_grade(grade: int) -> bool:
    return grade in RELEVANCE_GRADES
