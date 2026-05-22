#!/usr/bin/env python3
"""
Blind relevance labeling CLI.

Keyboard: 0-3 grade | n next | p prev | j jump | c comment | s save | q quit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.labeling import (
    list_labelable_queries,
    load_blind_pool,
    load_judgment,
    save_judgment,
    validate_grade,
)
from src.human_eval.paths import POOL_MANIFEST_DIR
import yaml


def _load_manifest_slots(query_id: str) -> dict:
    p = POOL_MANIFEST_DIR / f"{query_id}.yaml"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        m = yaml.safe_load(f) or {}
    return m.get("slots") or {}


def run_session(annotator: str, query_ids: list[str], start: int = 0) -> None:
    idx = start
    while 0 <= idx < len(query_ids):
        qid = query_ids[idx]
        pool = load_blind_pool(qid)
        slots = pool.get("candidates") or []
        manifest = _load_manifest_slots(qid)
        existing = load_judgment(annotator, qid)
        labels = dict(existing.get("labels") or {})
        comment = existing.get("comment") or ""

        print("\n" + "=" * 72)
        print(f"Query [{idx + 1}/{len(query_ids)}]: {qid}")
        print(f"TEXT: {pool.get('query', '')}")
        print(f"Candidates: {len(slots)} | Labeled: {len(labels)}/{len(slots)}")
        print("=" * 72)

        for i, slot in enumerate(slots):
            sid = slot["slot_id"]
            grade = labels.get(sid, {}).get("grade", "?")
            mark = "*" if sid in labels else " "
            print(f"\n{mark}[{i + 1}] slot={sid}  grade={grade}")
            print("-" * 40)
            print(slot.get("evidence", "")[:1200])

        print("\nCommands: <1-9> select slot | 0-3 set grade | n next query | p prev | s save | c comment | q quit")
        cmd = input("> ").strip().lower()
        if cmd in ("q", "quit"):
            break
        if cmd in ("n", "next"):
            idx += 1
            continue
        if cmd in ("p", "prev"):
            idx = max(0, idx - 1)
            continue
        if cmd == "s":
            save_judgment(annotator, qid, labels, comment=comment)
            print(f"Saved → eval/judgments/{annotator}_{qid}.yaml")
            continue
        if cmd == "c":
            comment = input("Comment: ")
            continue
        if cmd.isdigit() and len(cmd) == 1 and int(cmd) in range(4):
            sel = input("Slot number to grade: ").strip()
            if sel.isdigit():
                si = int(sel) - 1
                if 0 <= si < len(slots):
                    sid = slots[si]["slot_id"]
                    grade = int(cmd)
                    uid = (manifest.get(sid) or {}).get("user_id", "")
                    labels[sid] = {"grade": grade, "user_id": uid}
                    print(f"Set {sid} → grade {grade}")
            continue
        if cmd.isdigit():
            si = int(cmd) - 1
            if 0 <= si < len(slots):
                sid = slots[si]["slot_id"]
                print(f"Selected slot {sid}. Enter grade 0-3:")
                g = input("grade> ").strip()
                if g.isdigit() and validate_grade(int(g)):
                    uid = (manifest.get(sid) or {}).get("user_id", "")
                    labels[sid] = {"grade": int(g), "user_id": uid}
            continue

        save_judgment(annotator, qid, labels, comment=comment)
        idx += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind labeling CLI")
    parser.add_argument("--annotator", "-a", required=True)
    parser.add_argument("--query", type=str)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    queries = list_labelable_queries()
    if not queries:
        print("No pools found. Run: python scripts/eval_export_pools.py")
        sys.exit(1)
    if args.query:
        queries = [args.query]
    elif not args.all:
        print(f"Available ({len(queries)}): {', '.join(queries[:10])}...")
        q = input("Query id (or 'all'): ").strip()
        queries = queries if q == "all" else [q]

    run_session(args.annotator, queries)


if __name__ == "__main__":
    main()
