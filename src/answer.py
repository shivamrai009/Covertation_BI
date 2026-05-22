"""Evidence-only answers (default) — no generative LLM to avoid hallucination."""
from __future__ import annotations

from src.config import USE_LLM_FOR_ANSWER
from src.query_planner import QueryPlan
from src.retrieval import RetrievedChunk


def _extract_user_quote(chunk_text: str, max_len: int = 160) -> str:
    for line in chunk_text.split("\n"):
        if line.startswith("[user]"):
            text = line.split(")", 1)[-1].strip()
            if text:
                return text[:max_len]
    for line in chunk_text.split("\n"):
        if line.strip():
            return line[:max_len]
    return chunk_text[:max_len]


def generate_answer(
    query: str,
    plan: QueryPlan,
    chunks: list[RetrievedChunk],
    model: str | None = None,
) -> str:
    """Default: template from retrieved evidence only."""
    if USE_LLM_FOR_ANSWER:
        return _llm_answer(query, plan, chunks, model)
    return _evidence_answer(query, plan, chunks)


def _evidence_answer(
    query: str,
    plan: QueryPlan,
    chunks: list[RetrievedChunk],
    total_user_count: int | None = None,
) -> str:
    if not chunks:
        return (
            "## Summary\nNo matching users found in indexed conversations. "
            "Try broadening the query or check filters.\n\n"
            "## Users Found\n(none)\n\n"
            "## SQL filter\n"
            f"{getattr(plan, 'sql_preview', '')}\n\n"
            "## Citations\n(none)"
        )

    if plan.intent == "count":
        total = total_user_count if total_user_count is not None else len({c.user_id for c in chunks})
        sample_note = ""
        if total_user_count is not None and chunks:
            sample_note = (
                f"\n\n*(Showing {len(chunks)} sample users below; "
                f"full count **{total}** comes from SQL `COUNT(DISTINCT user_id)`.)*"
            )
        elif not chunks:
            return (
                f"## Summary\n**{total}** distinct users match your filters.\n\n"
                f"## Users Found\n(none in sample retrieval)\n\n"
                f"## SQL filter\n{getattr(plan, 'sql_preview', '')}\n"
            )
        lines = [
            f"## Summary\n**{total}** distinct users match your filters.{sample_note}",
            f"\n## SQL filter\n```\n{getattr(plan, 'sql_preview', '')}\n```",
        ]
        if chunks:
            lines.append("\n## Sample users (not the full list)")
            for c in chunks[:5]:
                quote = _extract_user_quote(c.chunk_text)
                lines.append(f"- `{c.user_id}` — \"{quote[:100]}\"")
        return "\n".join(lines)

    lines = [
        f"## Summary\nRetrieved **{len(chunks)}** users for: *{query}*\n",
        f"*(Planner: {getattr(plan, 'planner_backend', 'unknown')}; "
        "answers are evidence-only — no generated facts.)*\n",
        "## Users Found",
    ]
    for ch in chunks:
        quote = _extract_user_quote(ch.chunk_text)
        lines.append(
            f"- **user_id**: `{ch.user_id}`\n"
            f"  - **topics**: {ch.topics or '—'}\n"
            f"  - **lenders**: {ch.lenders or '—'}\n"
            f"  - **sentiment**: {ch.sentiment_proxy}\n"
            f"  - **evidence**: \"{quote}\"\n"
            f"  - **conversation_id**: `{ch.conversation_id}` | **time**: {ch.start_ts}"
        )
    lines.append(f"\n## SQL filter\n```\n{getattr(plan, 'sql_preview', '')}\n```")
    lines.append("\n## Citations\nQuotes above are verbatim from stored chunks.")
    return "\n".join(lines)


def _llm_answer(
    query: str,
    plan: QueryPlan,
    chunks: list[RetrievedChunk],
    model: str | None,
) -> str:
    """Optional LLM path — off by default."""
    try:
        import google.generativeai as genai
        from src.config import GEMINI_API_KEY, GEMINI_PLANNER_MODEL

        if not GEMINI_API_KEY:
            return _evidence_answer(query, plan, chunks)

        parts = []
        for ch in chunks[:15]:
            parts.append(f"user={ch.user_id}\n{ch.chunk_text[:600]}\n")

        genai.configure(api_key=GEMINI_API_KEY)
        gmodel = genai.GenerativeModel(GEMINI_PLANNER_MODEL)
        prompt = (
            "Answer ONLY from evidence. If not in evidence, say unknown.\n"
            f"Question: {query}\n\nEvidence:\n" + "\n---\n".join(parts)
        )
        resp = gmodel.generate_content(prompt)
        return (resp.text or "") + "\n\n---\n*Evidence-only mode recommended*"
    except Exception:
        return _evidence_answer(query, plan, chunks)


def _fallback_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    return _evidence_answer(query, QueryPlan.fallback(query), chunks)
