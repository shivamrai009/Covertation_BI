"""Gemini API — business NL → structured plan + SQL filters only (low cost)."""
from __future__ import annotations

import json
import os
import re

from src.config import gemini_api_key, GEMINI_PLANNER_MODEL
from src.metadata import load_taxonomy
from src.plan_utils import get_data_date_bounds, normalize_plan, apply_skip_rerank, apply_explicit_query_years
from src.plan_types import QueryPlan
from src.sql_builder import explain_plan_sql

PLANNER_PROMPT = """You convert business questions about customer chat conversations into a search plan.

Allowed topic IDs (use exact strings): {topic_ids}
Allowed lender IDs (examples): {lender_ids}

Dataset date range (data actually indexed): {data_min} to {data_max}
Today for relative phrases: {data_max}

Output ONLY valid JSON:
{{
  "semantic_query": "English + Hindi keywords for vector search; include synonyms for Hinglish phrasing",
  "filters": {{
    "topics": [],
    "lenders": [],
    "sentiment_proxy": null
  }},
  "qualifiers": [],
  "must_cooccur": false,
  "user_intent_type": "general_information",
  "exclude_topics": [],
  "exclude_lenders": [],
  "time_range": {{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}},
  "top_k": 20,
  "intent": "list_users"
}}

Rules:
- sentiment_proxy: "negative", "positive", "neutral", or null
- CRITICAL RULE — sentiment + product co-extraction:
  When the query mentions BOTH a sentiment/emotion AND a financial product or lender,
  you MUST populate BOTH fields. Never leave topics[] empty when a product is named.
  Examples:
    'happy with home loan'          → topics=['home_loan'], sentiment_proxy='positive'
    'unhappy with HDFC credit card' → lenders=['hdfc'], topics=['credit_card_billing'], sentiment_proxy='negative'
    'khush hain apne loan se'       → topics=['loan_enquiry_new'], sentiment_proxy='positive'
    'satisfied with EMI process'    → topics=['emi_payment'], sentiment_proxy='positive'
  If sentiment word present but no product mentioned → topics=[], sentiment_proxy=<value>
  If product present but no sentiment → topics=[<product>], sentiment_proxy=null
- intent: "list_users" or "count" (use "count" for how many / number of / total users; not for listing names)
- Empty [] if filter not mentioned
- semantic_query must preserve ALL intent words from the user query (including qualifiers like "new", "existing")
- Do NOT drop qualifiers from semantic_query — include them verbatim
- qualifiers: intent modifiers from the query, e.g. ["new"], ["existing"], ["balance_transfer"], ["top_up"], ["fresh"]
  Example: "new home loan" → qualifiers=["new"], topics=["home_loan"]
  Example: "existing home loan" → qualifiers=["existing"], topics=["home_loan"]
- must_cooccur: true when lender AND topic must appear together in the same customer message
  Example: "HDFC home loan" → lenders=["HDFC"], topics=["home_loan"], must_cooccur=true
- user_intent_type: one of enquiry_new_product | account_status_check | complaint_dispute | escalation_complaint | payment_billing | general_information
  Example: "loan lena chahta hoon" → user_intent_type="enquiry_new_product", topics=["loan_enquiry_new"]
  Example: "NOC ka status kya hai" → user_intent_type="account_status_check", topics=["account_closure_noc"]
  Example: "wrong entry dispute" → user_intent_type="complaint_dispute"
- exclude_topics: topic IDs to exclude from results ("not home loan", "except emi", "excluding settlement")
  Example: "loan issues except home loan" → exclude_topics=["home_loan"]
- exclude_lenders: lender IDs to exclude ("not HDFC", "other than SBI", "complaints not related to HDFC")
  Example: "complaints not related to HDFC" → exclude_lenders=["HDFC"]
- semantic_query must work for multilingual (Hindi, Telugu, Hinglish, English) retrieval
- Do NOT invent topics/lenders outside the allowed lists
- Use topics[] only when the query names a clear business topic; for vague/paraphrase
  queries leave topics[] empty and put all meaning in semantic_query (multilingual)
- If the user names explicit calendar dates or years (e.g. "in 2024"), set time_range to those
  dates even when outside the indexed window; do NOT substitute dataset bounds.
- Relative phrases ("last week", "yesterday", "today") → compute from {data_max}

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
        qualifiers=list(data.get("qualifiers") or []),
        must_cooccur=bool(data.get("must_cooccur", False)),
        user_intent_type=data.get("user_intent_type") or "general_information",
        exclude_topics=list(data.get("exclude_topics") or []),
        exclude_lenders=list(data.get("exclude_lenders") or []),
    )
    plan = apply_explicit_query_years(plan, query)
    plan = normalize_plan(plan)
    plan = apply_skip_rerank(plan, query)
    plan.sql_preview = explain_plan_sql(plan)
    return plan
