#!/usr/bin/env python3
"""Convert Oolka chat-history JSON to conversations.json format for scripts/01_ingest.py."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONVERSATIONS_JSON, DATA_DIR
from src.oolka_adapter import PENDING_USER_ID, load_oolka_json, oolka_payload_to_conversations


def _load_existing(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def _merge_conversations(existing: list[dict], new_items: list[dict]) -> list[dict]:
    by_id = {c["conversation_id"]: c for c in existing if c.get("conversation_id")}
    for conv in new_items:
        cid = conv.get("conversation_id")
        if cid:
            by_id[cid] = conv
    return list(by_id.values())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Oolka chat-history API JSON to conversations.json shape.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to Oolka API response JSON (single conv or array).",
    )
    parser.add_argument(
        "--user-id",
        "-u",
        default=None,
        help=f"Oolka user id (default: {PENDING_USER_ID} until you have it).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write converted JSON here (default: stdout unless --merge).",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help=f"Upsert into {CONVERSATIONS_JSON.name} by conversation_id.",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    raw = load_oolka_json(str(in_path))

    converted = oolka_payload_to_conversations(raw, user_id=args.user_id)

    if args.merge:
        out_path = CONVERSATIONS_JSON
        merged = _merge_conversations(_load_existing(out_path), converted)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        print(
            f"Merged {len(converted)} conversation(s) into {out_path} "
            f"(total {len(merged)})."
        )
        for conv in converted:
            print(
                f"  {conv['conversation_id']}: {len(conv['messages'])} messages, "
                f"user_id={conv['user_id']}"
            )
        return

    out_text = json.dumps(converted, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text + "\n", encoding="utf-8")
        print(f"Wrote {len(converted)} conversation(s) to {out_path}")
        for conv in converted:
            print(
                f"  {conv['conversation_id']}: {len(conv['messages'])} messages, "
                f"user_id={conv['user_id']}"
            )
    else:
        print(out_text)


if __name__ == "__main__":
    main()
