"""Prompt decomposition — LLM-only (Gemini decides split vs single-step)."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from src.config import GEMINI_PLANNER_MODEL, gemini_api_key
from src.plan_types import QueryPlan

logger = logging.getLogger(__name__)

_SKIP_ENGINES = frozenset({
    "analytics",
    "aggregation",
    "behavioral",
    "comparison",
    "count",
    "satisfaction",
    "funnel",
})

DECOMPOSE_PROMPT = """You decompose business questions about customer chat conversations into retrieval subtasks.

Output ONLY valid JSON:
{{
  "decomposed": true,
  "reason": "one sentence why split was needed or why single-step is enough",
  "combine_mode": "union",
  "subtasks": [
    {{
      "id": 1,
      "label": "short task name",
      "semantic_query": "English + Hindi keywords for vector search on this sub-goal only",
      "task_type": "retrieval"
    }}
  ]
}}

Rules:
- YOU decide whether decomposition is needed — do not rely on surface patterns like "and" alone.
- Set decomposed=false and exactly ONE subtask when the query has a single retrieval goal.
- Set decomposed=true when the user asks for multiple independent retrieval goals in one message.
- Each subtask semantic_query must be self-contained for semantic search (include synonyms, Hinglish).
- task_type is always "retrieval".
- combine_mode: default "union" — soft weighted fusion across paraphrase subtasks (home loan / mortgage / housing).
- Use "intersection" ONLY for sequential funnels ("asked about X and then Y") where BOTH steps must appear.
- Max 4 subtasks.
- Do NOT decompose pure credit-score / count / analytics questions.

User query: {query}
Planner semantic_query (context from prior step): {semantic_query}
Planner filters (context): {planner_filters}
"""


@dataclass
class PromptDecomposition:
    decomposed: bool = False
    reason: str = ""
    combine_mode: str = "union"
    subtasks: list[dict] = field(default_factory=list)
    decomposer: str = "none"
    llm_raw: str = ""

    def to_dict(self) -> dict:
        return {
            "decomposed": self.decomposed,
            "reason": self.reason,
            "combine_mode": self.combine_mode,
            "subtasks": self.subtasks,
            "decomposer": self.decomposer,
            "llm_raw": self.llm_raw,
            "subtask_stats": getattr(self, "subtask_stats", None) or [],
        }


def _extract_json(text: str) -> dict | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None
    return None


def _single_step(query: str, plan: QueryPlan, *, reason: str, decomposer: str = "none") -> PromptDecomposition:
    sq = plan.semantic_query or query
    return PromptDecomposition(
        decomposed=False,
        reason=reason,
        combine_mode="union",
        decomposer=decomposer,
        subtasks=[
            {"id": 1, "label": "Main query", "semantic_query": sq, "task_type": "retrieval"},
        ],
    )


def _llm_decompose(query: str, plan: QueryPlan) -> PromptDecomposition | None:
    api_key = gemini_api_key()
    if not api_key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        prompt = DECOMPOSE_PROMPT.format(
            query=query,
            semantic_query=plan.semantic_query or query,
            planner_filters=json.dumps(plan.filters or {}, ensure_ascii=False),
        )
        model = genai.GenerativeModel(GEMINI_PLANNER_MODEL)
        response = model.generate_content(prompt, generation_config={"temperature": 0})
        raw = response.text or ""
        data = _extract_json(raw)
        if not data or not data.get("subtasks"):
            return None

        subtasks = []
        for i, st in enumerate(data.get("subtasks") or [], start=1):
            subtasks.append(
                {
                    "id": int(st.get("id", i)),
                    "label": str(st.get("label") or f"Subtask {i}")[:120],
                    "semantic_query": str(st.get("semantic_query") or query).strip(),
                    "task_type": str(st.get("task_type") or "retrieval"),
                }
            )
        if not subtasks:
            return None

        decomposed = bool(data.get("decomposed")) and len(subtasks) > 1
        return PromptDecomposition(
            decomposed=decomposed,
            reason=str(data.get("reason") or ""),
            combine_mode=str(data.get("combine_mode") or "union"),
            subtasks=subtasks,
            decomposer="gemini",
            llm_raw=raw.strip(),
        )
    except Exception as exc:
        logger.warning("LLM prompt decomposition failed: %s", exc)
        return None


def decompose_prompt(query: str, plan: QueryPlan, *, engine: str) -> PromptDecomposition:
    """
    Always ask Gemini when the engine is retrieval-oriented.
    No keyword/heuristic pre-gate or fallback — LLM output is the source of truth.
    """
    if engine in _SKIP_ENGINES:
        return _single_step(
            query,
            plan,
            reason=f"Engine '{engine}' uses structured execution — decomposition skipped",
        )

    llm = _llm_decompose(query, plan)
    if llm:
        return llm

    if not gemini_api_key():
        return _single_step(
            query,
            plan,
            reason="GEMINI_API_KEY not set — decomposition requires LLM",
        )

    return _single_step(
        query,
        plan,
        reason="LLM decomposition unavailable — using single semantic query",
        decomposer="gemini",
    )
