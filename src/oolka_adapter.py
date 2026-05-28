"""Convert Oolka chat-history API JSON to conversations.json ingest shape."""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

# Used until a real user_id is wired from another Oolka endpoint.
PENDING_USER_ID = "PENDING_USER_ID"

_ISO_TS = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})[T ](?P<time>\d{2}:\d{2}:\d{2})"
    r"(?:\.\d+)?(?:Z|(?P<tz>[+-]\d{2}:?\d{2}))?$"
)


def normalize_timestamp(created_at: str) -> str:
    """Map Oolka ISO timestamps to ingest format: YYYY-MM-DD HH:MM:SS."""
    s = (created_at or "").strip()
    if not s:
        return ""
    m = _ISO_TS.match(s)
    if m:
        return f"{m.group('date')} {m.group('time')}"
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return s


def extract_message_text(raw: str | None) -> str:
    """Plain text or assistant JSON payload {\"text\": \"...\", \"email_keys\": [...]}."""
    text = (raw or "").strip()
    if not text:
        return ""
    if text.startswith("{") and '"text"' in text:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return text
        if isinstance(obj, dict):
            inner = obj.get("text")
            if isinstance(inner, str):
                return inner.strip()
    return text


def _media_placeholder(documents: list[dict] | None) -> str:
    if not documents:
        return ""
    types = {str(d.get("type") or "file").lower() for d in documents}
    if types == {"file"}:
        return "[media attachment]"
    return f"[media attachment: {', '.join(sorted(types))}]"


def _unwrap_data(payload: dict[str, Any]) -> dict[str, Any]:
    data = payload.get("data")
    if isinstance(data, dict) and ("chat_history" in data or "conversation_id" in data):
        return data
    return payload


def oolka_conversation_to_ingest(
    payload: dict[str, Any],
    *,
    user_id: str | None = None,
) -> dict[str, Any]:
    """
    One Oolka chat-history response → one conversations.json object.

    Accepts full API body ({success, data: {...}}) or bare data object.
    """
    data = _unwrap_data(payload)
    conversation_id = str(data.get("conversation_id") or "").strip()
    if not conversation_id:
        raise ValueError("Oolka payload missing conversation_id")

    uid = (user_id or data.get("user_id") or PENDING_USER_ID).strip()
    messages_out: list[dict[str, str]] = []

    for msg in data.get("chat_history") or []:
        if not isinstance(msg, dict):
            continue
        text = extract_message_text(msg.get("message"))
        if not text:
            text = _media_placeholder(msg.get("documents"))
        if not text:
            continue

        role = str(msg.get("role") or "unknown").lower()
        sender = "assistant" if role == "assistant" else "user" if role == "user" else role

        messages_out.append(
            {
                "timestamp": normalize_timestamp(str(msg.get("createdAt") or "")),
                "sender": sender,
                "text": text,
            }
        )

    return {
        "user_id": uid,
        "conversation_id": conversation_id,
        "messages": messages_out,
    }


def oolka_payload_to_conversations(
    payload: Any,
    *,
    user_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    API file may be one conversation, a list of API responses, or {conversations: [...]}.
    """
    if isinstance(payload, list):
        return [
            oolka_conversation_to_ingest(item, user_id=user_id)
            for item in payload
            if isinstance(item, dict)
        ]

    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object or array")

    if "conversations" in payload and isinstance(payload["conversations"], list):
        return [
            oolka_conversation_to_ingest(item, user_id=user_id)
            for item in payload["conversations"]
            if isinstance(item, dict)
        ]

    return [oolka_conversation_to_ingest(payload, user_id=user_id)]


def _sanitize_json_text(text: str) -> str:
    """Strip blank lines and terminal noise after a curl dump."""
    text = text.strip()
    if not text:
        return text
    # zsh may append "%" when output has no trailing newline
    if text.endswith("%"):
        text = text[:-1].rstrip()
    # Keep only the outermost JSON object/array (drop shell prompt on same line)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start < 0:
            continue
        end = text.rfind(closer)
        if end > start:
            return text[start : end + 1]
    return text


def load_oolka_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    return json.loads(_sanitize_json_text(raw))
