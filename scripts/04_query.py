#!/usr/bin/env python3
"""CLI query interface."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_query


def main():
    parser = argparse.ArgumentParser(description="Query conversation BI PoC")
    parser.add_argument("query", nargs="?", default="Users discussing settlement offers")
    parser.add_argument("--no-planner", action="store_true", help="Skip Gemini query planner")
    parser.add_argument("--no-answer-llm", action="store_true", help="Evidence-only output (default)")
    parser.add_argument("--model", default=None, help="Unused (Gemini planner)")
    parser.add_argument("--json", action="store_true", help="Output chunks as JSON")
    args = parser.parse_args()

    result = run_query(
        args.query,
        use_planner=not args.no_planner,
        ollama_model=args.model,
        skip_answer_llm=args.no_answer_llm,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "query": result.query,
                    "plan": {
                        "semantic_query": result.plan.semantic_query,
                        "filters": result.plan.filters,
                        "intent": result.plan.intent,
                    },
                    "chunks": [
                        {
                            "user_id": c.user_id,
                            "conversation_id": c.conversation_id,
                            "score": c.score,
                            "topics": c.topics,
                            "lenders": c.lenders,
                        }
                        for c in result.chunks
                    ],
                    "answer": result.answer,
                },
                indent=2,
            )
        )
    else:
        print("=== Query Plan ===")
        print(f"planner: {result.plan.planner_backend}")
        print(f"semantic_query: {result.plan.semantic_query}")
        print(f"filters: {result.plan.filters}")
        print(f"intent: {result.plan.intent}")
        if getattr(result.plan, "sql_preview", ""):
            print(f"sql: {result.plan.sql_preview}")
        print(f"\n=== Retrieved {len(result.chunks)} users ===")
        for c in result.chunks[:10]:
            print(f"  {c.user_id[:8]}... score={c.score:.3f} topics={c.topics}")
        comp = (result.report or {}).get("comparative_table") or []
        if comp:
            print("\n=== By lender ===")
            for i, row in enumerate(comp[:12], 1):
                print(
                    f"  {i}. {row.get('group_label', '?')}: "
                    f"{row.get('user_count', 0)} users"
                )
        print(f"\n=== Answer ===\n{result.answer}")


if __name__ == "__main__":
    main()
