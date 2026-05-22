# Qrels (human relevance judgments)

**Canonical file:** `human_qrels_v2.yaml` (TREC-style, merged from blind labeling).

See **`docs/EVALUATION_PIPELINE.md`** for the full workflow.

Quick start:

```bash
python scripts/eval_export_pools.py
python scripts/eval_label_cli.py -a YOUR_NAME --query settlement_01
python scripts/eval_merge_qrels.py
python scripts/eval_compare_human.py
```

Guidelines: `annotation_guidelines.md`

Legacy `manual_qrels.yaml` is superseded by v2 schema + merge pipeline.
