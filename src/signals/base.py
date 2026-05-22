"""Reusable signal extraction framework."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class ExtractedFact:
    table: str
    user_id: str
    conversation_id: str
    message_id: str
    ts: str
    fields: dict


ExtractorFn = Callable[[str, str, str, str, str], list[ExtractedFact]]


@dataclass
class SignalExtractor:
    name: str
    table: str
    extract: ExtractorFn
