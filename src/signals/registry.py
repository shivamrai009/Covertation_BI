"""Register and run all signal extractors."""
from __future__ import annotations

from src.signals.base import ExtractedFact, SignalExtractor
from src.signals.behavioral import extract_behavioral
from src.signals.credit_score import extract_credit_scores
from src.signals.resolution import build_fact_resolution


def _credit_facts(mid, uid, cid, ts, text) -> list[ExtractedFact]:
    from src.signals.base import ExtractedFact

    out = []
    for m in extract_credit_scores(text):
        out.append(
            ExtractedFact(
                table="fact_credit_scores",
                user_id=uid,
                conversation_id=cid,
                message_id=mid,
                ts=ts,
                fields={
                    "score": m.score,
                    "old_score": m.old_score,
                    "confidence": m.confidence,
                    "snippet": text[:500],
                },
            )
        )
    return out


REGISTRY: list[SignalExtractor] = [
    SignalExtractor("credit_score", "fact_credit_scores", _credit_facts),
    SignalExtractor("behavioral", "behavioral_events", extract_behavioral),
]

CHUNK_SIGNALS = {
    "resolution": build_fact_resolution,
}
