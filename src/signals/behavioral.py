"""Extract behavioral events from user messages."""
from __future__ import annotations

import json
import re

from src.signals.base import ExtractedFact

_REOPEN = re.compile(r"reopen|ticket.*again|same issue|still not resolved", re.I)
_ESCALATION = re.compile(r"legal|court|rbi|ombudsman|lawyer|consumer forum", re.I)
_EMI_FAIL = re.compile(r"emi.*(fail|bounce|double)|payment failed|auto.?debit fail", re.I)
_SETTLEMENT = re.compile(r"settlement|समझौता|one.?time settlement", re.I)


def extract_behavioral(message_id: str, user_id: str, conv_id: str, ts: str, text: str) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    for event_type, pat in (
        ("reopen", _REOPEN),
        ("escalation", _ESCALATION),
        ("emi_failure", _EMI_FAIL),
        ("settlement_mention", _SETTLEMENT),
    ):
        if pat.search(text):
            facts.append(
                ExtractedFact(
                    table="behavioral_events",
                    user_id=user_id,
                    conversation_id=conv_id,
                    message_id=message_id,
                    ts=ts,
                    fields={"event_type": event_type, "metadata_json": json.dumps({"snippet": text[:300]})},
                )
            )
    return facts
