"""Gemini API — business NL → structured plan + SQL filters only (low cost)."""
from __future__ import annotations

import json
import os
import re

from src.config import gemini_api_key, GEMINI_PLANNER_MODEL
from src.metadata import load_taxonomy
from src.plan_utils import get_data_date_bounds, normalize_plan
from src.plan_types import QueryPlan
from src.sql_builder import explain_plan_sql

PLANNER_PROMPT = """You convert business questions about customer chat conversations into a search plan.

Allowed topic IDs (use exact strings): {topic_ids}
Allowed lender IDs (examples): {lender_ids}

Dataset date range (ONLY use dates within this window): {data_min} to {data_max}
Today for relative phrases: {data_max}

Output ONLY valid JSON:
{{
  "semantic_query": "English + Hindi keywords for vector search; include synonyms for Hinglish phrasing",
  "filters": {{
    "topics": [],
    "lenders": [],
    "sentiment_proxy": null
  }},
  "time_range": {{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}},
  "top_k": 20,
  "intent": "list_users"
}}

Rules:
- sentiment_proxy: "negative", "neutral", or null
- intent: "list_users" or "count" (use "count" for how many / number of / total users; not for listing names)
- Empty [] if filter not mentioned
- semantic_query must work for multilingual (Hindi, Telugu, Hinglish, English) retrieval
- Do NOT invent topics/lenders outside the allowed lists
- Use topics[] only when the query names a clear business topic; for vague/paraphrase
  queries leave topics[] empty and put all meaning in semantic_query (multilingual)
- time_range MUST stay inside {data_min} .. {data_max}
- "last week" / "yesterday" → compute from {data_max}, not from calendar year 2024

Business query: {query}
"""


def _extract_json(text: str) -> dict | None:
    text = text.strip()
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


def plan_query_gemini(query: str) -> QueryPlan:
    api_key = gemini_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set")

    import google.generativeai as genai

    genai.configure(api_key=api_key)
    tax = load_taxonomy()
    topic_ids = list((tax.get("topics") or {}).keys())
    lender_ids = list((tax.get("lenders") or {}).keys())
    data_min, data_max = get_data_date_bounds()

    prompt = PLANNER_PROMPT.format(
        topic_ids=", ".join(topic_ids),
        lender_ids=", ".join(lender_ids),
        data_min=data_min,
        data_max=data_max,
        query=query,
    )

    model = genai.GenerativeModel(GEMINI_PLANNER_MODEL)
    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0},
    )
    raw = response.text or ""
    data = _extract_json(raw)
    if not data:
        return QueryPlan.fallback(query)

    plan = QueryPlan(
        semantic_query=data.get("semantic_query", query),
        filters=data.get("filters") or {},
        time_range=data.get("time_range") or {},
        top_k=int(data.get("top_k", 20)),
        intent=data.get("intent", "list_users"),
    )
    plan = normalize_plan(plan)
    plan.sql_preview = explain_plan_sql(plan)
    return plan
