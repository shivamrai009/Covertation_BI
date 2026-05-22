# Annotation guidelines — retrieval relevance (Conversation BI)

## Goal

Judge whether a **customer evidence snippet** helps answer a **business query**. You are not judging the chatbot, SQL, or internal tags.

## Relevance grades (required)

| Grade | Label | Definition |
|-------|--------|------------|
| **0** | Irrelevant | Evidence does not address the query intent. Wrong topic, wrong lender, or generic chit-chat. |
| **1** | Weakly relevant | Tangentially related (e.g. mentions "loan" but not settlement when query is about settlement). |
| **2** | Relevant | Clear user intent matching the query; would include this user in a business report. |
| **3** | Highly relevant | Strong, specific match (exact complaint, named product, clear frustration/action requested). |

## What you see (blind protocol)

- Query text (English, Hinglish, or Hindi)
- User evidence only (no assistant text, no scores, no system name, no rank)

You must **not** infer which retrieval system produced the result.

## Multilingual guidance

- **Hinglish / Hindi / Telugu / English** — judge intent, not grammar.
- Code-mixed text ("EMI kat gayi", "settlement chahiye") is valid evidence.
- If you cannot read the language, mark **skip** in CLI comment and notify the lead; do not guess grade 0.

## Topic vs paraphrase queries

- **Topic queries** ("settlement offers"): grade 2–3 only if the user clearly discusses settlement/OTS/discount closure.
- **Semantic paraphrases** ("property financing"): accept synonyms (housing, home loan, mortgage) if intent matches.
- **Ambiguous queries** ("loan problem"): use grade 1–2 generously only when loan distress is clear; otherwise 0.

## Assistant contamination

If evidence contains only bot templates with no user problem, grade **0**. (Blind export should strip assistant lines; report leftovers in comments.)

## Disagreement handling

- Two annotators per query when possible.
- Merge policy: **majority grade** per `user_id`; ties → take higher grade for recall-oriented metrics, log disagreement.
- Conflicts on grade ≥2 vs 0: mandatory third reviewer.

## Productive comments

Use comments for:

- "Borderline — mentions EMI not SBI"
- "Hinglish — settlement implied not stated"
- "Possible assistant pollution"

## What not to do

- Do not use topic YAML or SQL filters as gold.
- Do not label based on lender metadata tags alone — read the user text.
- Do not compare candidates to each other; judge each against the **query only**.

## Time budget

- ~30–60 seconds per candidate
- ~15–25 candidates per query (union of two systems)
- Target: 20 queries × 2 annotators for a solid PoC sign test; full benchmark ~75 list queries
