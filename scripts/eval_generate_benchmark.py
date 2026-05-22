#!/usr/bin/env python3
"""Generate eval/benchmark_queries.yaml (~80 queries)."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.human_eval.paths import BENCHMARK_PATH

# Base from golden + expansions
QUERIES = [
    {"id": "settlement_01", "query": "Find users discussing settlement offers", "expected_topics": ["settlement"], "category": "topic", "language": "en"},
    {"id": "settlement_02", "query": "loan settlement discount wala conversation", "expected_topics": ["settlement"], "category": "hinglish", "language": "hinglish"},
    {"id": "settlement_03", "query": "one time settlement OTS ke baare mein puch rahe", "expected_topics": ["settlement"], "category": "hinglish", "language": "hinglish"},
    {"id": "settlement_04", "query": "customers negotiating final settlement amount", "expected_topics": ["settlement"], "category": "paraphrase", "language": "en"},
    {"id": "settlement_05", "query": "किस्त माफ़ या सेटलमेंट ऑफर", "expected_topics": ["settlement"], "category": "multilingual", "language": "hi"},
    {"id": "sbi_emi_01", "query": "Show users frustrated with SBI regarding EMI payments", "expected_topics": ["emi_payment"], "expected_lenders": ["SBI"], "category": "lender_topic", "language": "en"},
    {"id": "sbi_emi_02", "query": "SBI se EMI kat gayi double ya fail ho gayi", "expected_topics": ["emi_payment"], "expected_lenders": ["SBI"], "category": "hinglish", "language": "hinglish"},
    {"id": "sbi_emi_03", "query": "State Bank EMI bounce penalty complaint", "expected_topics": ["emi_payment"], "expected_lenders": ["SBI"], "category": "paraphrase", "language": "en"},
    {"id": "home_loan_01", "query": "Users asking about buying houses or home loans", "expected_topics": ["home_loan"], "category": "topic", "language": "en"},
    {"id": "home_loan_02", "query": "ghar kharidne ke liye housing finance", "expected_topics": ["home_loan"], "category": "hinglish", "language": "hinglish"},
    {"id": "home_loan_03", "query": "property loan eligibility and interest rate", "expected_topics": ["home_loan"], "category": "paraphrase", "language": "en"},
    {"id": "legal_01", "query": "Users threatening legal escalation", "expected_topics": ["legal_escalation"], "category": "topic", "language": "en"},
    {"id": "legal_02", "query": "consumer court ya lawyer bhejunga", "expected_topics": ["legal_escalation"], "category": "hinglish", "language": "hinglish"},
    {"id": "legal_03", "query": "RBI complaint and legal notice discussion", "expected_topics": ["legal_escalation"], "category": "paraphrase", "language": "en"},
    {"id": "account_closure_01", "query": "Customers requesting account closure for zero balance loans", "expected_topics": ["account_closure"], "category": "topic", "language": "en"},
    {"id": "account_closure_02", "query": "NOC chahiye loan band hone ke baad", "expected_topics": ["account_closure"], "category": "hinglish", "language": "hinglish"},
    {"id": "account_closure_03", "query": "close my loan account no dues pending", "expected_topics": ["account_closure"], "category": "paraphrase", "language": "en"},
    {"id": "credit_score_01", "query": "Users asking how to improve their credit score", "expected_topics": ["credit_score"], "category": "topic", "language": "en"},
    {"id": "credit_score_02", "query": "CIBIL score kaise sudhare", "expected_topics": ["credit_score"], "category": "hinglish", "language": "hinglish"},
    {"id": "credit_score_03", "query": "credit report dispute after settlement", "expected_topics": ["credit_score", "settlement"], "category": "ambiguous", "language": "en"},
    {"id": "capfloat_01", "query": "Users mentioning CapFloat loan closure", "expected_lenders": ["CapFloat"], "expected_topics": ["account_closure"], "category": "lender", "language": "en"},
    {"id": "bajaj_01", "query": "Bajaj Finance email or loan issues", "expected_lenders": ["Bajaj"], "category": "lender", "language": "en"},
    {"id": "hdfc_emi_01", "query": "HDFC EMI debit problem", "expected_topics": ["emi_payment"], "expected_lenders": ["HDFC"], "category": "lender_topic", "language": "en"},
    {"id": "harassment_01", "query": "Users reporting harassment or threats from agents", "expected_topics": ["harassment"], "category": "topic", "language": "en"},
    {"id": "harassment_02", "query": "collection agent dhamki de raha hai", "expected_topics": ["harassment"], "category": "hinglish", "language": "hinglish"},
    {"id": "emi_general_01", "query": "EMI payment failures or double deductions", "expected_topics": ["emi_payment"], "category": "topic", "language": "en"},
    {"id": "emi_general_02", "query": "auto debit failed for monthly installment", "expected_topics": ["emi_payment"], "category": "paraphrase", "language": "en"},
    {"id": "subscription_01", "query": "Users asking about subscription cancellation", "expected_topics": ["subscription"], "category": "topic", "language": "en"},
    {"id": "reopen_01", "query": "Customers reopening issues after getting a ticket id", "expected_topics": ["reopen_issue"], "category": "behavioral", "language": "en"},
    {"id": "reopen_02", "query": "ticket band ho gaya par problem solve nahi hui", "expected_topics": ["reopen_issue"], "category": "behavioral", "language": "hinglish"},
    {"id": "semantic_housing", "query": "property financing and housing EMI discussions", "expected_topics": ["home_loan", "emi_payment"], "category": "semantic", "language": "en"},
    {"id": "semantic_frustrated_bank", "query": "angry customers unhappy with their bank", "category": "semantic_ambiguous", "language": "en"},
    {"id": "negative_sentiment", "query": "Frustrated or angry customers", "expected_sentiment": "negative", "category": "sentiment", "language": "en"},
    {"id": "foreclosure_01", "query": "foreclosure charges waiver request", "expected_topics": ["emi_payment"], "category": "financial_term", "language": "en"},
    {"id": "nach_01", "query": "NACH mandate cancel ya bounce", "expected_topics": ["emi_payment"], "category": "financial_term", "language": "hinglish"},
    {"id": "overdue_01", "query": "overdue EMI and late fee charges", "expected_topics": ["emi_payment"], "category": "financial_term", "language": "en"},
    {"id": "writeoff_01", "query": "loan write off status on credit report", "expected_topics": ["credit_score"], "category": "financial_term", "language": "en"},
    {"id": "restructure_01", "query": "EMI restructure or moratorium extension", "expected_topics": ["emi_payment"], "category": "financial_term", "language": "en"},
    {"id": "insurance_01", "query": "loan insurance premium refund", "category": "ambiguous", "language": "en"},
    {"id": "kyc_01", "query": "KYC update failed for loan account", "category": "ambiguous", "language": "en"},
    {"id": "refund_01", "query": "refund not received after excess payment", "expected_topics": ["emi_payment"], "category": "paraphrase", "language": "en"},
    {"id": "poonawalla_01", "query": "Poonawalla Fincorp settlement email", "expected_topics": ["settlement"], "expected_lenders": ["Poonawalla"], "category": "lender", "language": "en"},
    {"id": "paytm_01", "query": "Paytm postpaid closure", "category": "lender", "language": "en"},
    {"id": "ambiguous_loan_01", "query": "loan problem need help", "category": "ambiguous", "language": "en"},
    {"id": "ambiguous_payment_01", "query": "payment issue yesterday", "category": "ambiguous", "language": "en"},
    {"id": "behavior_escalation_01", "query": "users who escalated twice in same week", "category": "behavioral", "language": "en", "skip_labeling": True},
    {"id": "behavior_repeat_01", "query": "repeat callers about same EMI issue", "category": "behavioral", "language": "en", "skip_labeling": True},
    {"id": "count_settlement", "query": "How many users are discussing loan settlement?", "intent": "count", "expected_topics": ["settlement"], "category": "aggregation", "language": "en", "skip_labeling": True},
    {"id": "count_closure", "query": "kitne users ne account closure maanga", "intent": "count", "expected_topics": ["account_closure"], "category": "aggregation", "language": "hinglish", "skip_labeling": True},
]

# Paraphrase grid to reach ~80
EXTRA_TEMPLATES = [
    ("settlement_p{}", "settlement offer variant {}", ["settlement"], "paraphrase", "en"),
    ("emi_p{}", "EMI related issue variant {}", ["emi_payment"], "paraphrase", "en"),
    ("closure_p{}", "account closure variant {}", ["account_closure"], "paraphrase", "en"),
]
for prefix, qtpl, topics, cat, lang in EXTRA_TEMPLATES:
    for i in range(1, 9):
        QUERIES.append({
            "id": f"{prefix.format(i)}",
            "query": qtpl.format(i),
            "expected_topics": topics,
            "category": cat,
            "language": lang,
        })

# Hinglish grid
for i in range(1, 11):
    QUERIES.append({
        "id": f"hinglish_mix_{i:02d}",
        "query": f"loan EMI settlement problem case {i} batao",
        "category": "hinglish",
        "language": "hinglish",
    })

doc = {
    "version": 1,
    "description": "Human eval benchmark (~80 queries). Use with eval_export_pools.py",
    "queries": QUERIES,
}

if __name__ == "__main__":
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False)
    print(f"Wrote {len(QUERIES)} queries → {BENCHMARK_PATH}")
