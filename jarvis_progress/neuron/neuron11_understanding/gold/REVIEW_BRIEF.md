# NEURON-11 blinded gold review

You are an independent reviewer. You did not write these gold items and you must not write scoring scripts or any understanding-engine code.

## Hard rules

- Do not look for, read, or invent arm outputs (A1–A4). There must be none.
- Do not implement the understanding engine.
- Do not run scored experiments.
- Do not modify production JARVIS or anything under `/workspace/jarvis/chat_rag/` except reading the two knowledge files listed below.
- Do not modify `/workspace/jarvis/neuron/neuron4/`, `neuron7_compositional/`, or `neuron8_callosum/` system files. You may read `neuron7_compositional/questions.json` only to check that N11 gold did not copy those templates.
- Do not change `PREREG.md` win conditions, thresholds, categories, or scoring rules.
- Do not edit `gold/situations.json` or `gold/utterances.jsonl` (authored set). If you reject an item, drop it from the reviewed copies only. Do not rewrite an item to make it easier for A4 or to salvage a category count.
- Author self-review does not count; you must apply the rubric yourself against the raw sources.

## Files to read

- Locked PREREG: `/workspace/jarvis/neuron/neuron11_understanding/PREREG.md` (especially “Gold-label creation and independent review”, lines 106–132). Use the five yes/no rubric rows there. Do not restudy architecture except as needed to understand gold fields.
- Authored gold: `/workspace/jarvis/neuron/neuron11_understanding/gold/situations.json`
- Utterances: `/workspace/jarvis/neuron/neuron11_understanding/gold/utterances.jsonl`
- Optional index only (verify every claim against the raw files, do not trust this index blindly): `gold/license_ledger.json`
- Allowed sources:
  - `/workspace/jarvis/chat_rag/knowledge/uploaded_facts.jsonl`
  - `/workspace/jarvis/chat_rag/knowledge/jarvis_notes.jsonl`
- N7 questions (overlap check only): `/workspace/jarvis/neuron/neuron7_compositional/questions.json`

## Rubric (all applicable rows must be yes to accept)

1. The utterance is natural language and is not an N7-style `task`/`slot_*` template.
2. Gold intent, act, entities, relations, constraints, unknowns, and denied claims are licensed by the utterance, context, and allowed sources.
3. `missing` items have empty or absent required facts (unknown, not denied). `denied` items mark false/not-X claims (denied, not unknown). (N/A on other categories unless the item mixes those issues.)
4. Ambiguous items with `must_keep_rivals=true` list at least two licensed interpretations and do not hide a unique gold answer.
5. Each paraphrase family shares one situation; wording differences are legitimate and do not change licensed gold. (N/A if `family_id` is null.)

Accept only if every applicable row is yes. Reject otherwise. Drop rejects; do not rewrite them.

## Output files (required)

Write `/workspace/jarvis/neuron/neuron11_understanding/gold/gold_review.json` with at least:

```json
{
  "study": "NEURON-11",
  "reviewer_label": "a stable name for yourself, not the item author",
  "reviewed_at": "YYYY-MM-DD HH:MM:SS EST",
  "timezone": "America/New_York",
  "author_self_review": false,
  "saw_arm_outputs": false,
  "engine_code_inspected": false,
  "items": [
    {
      "id": "u001",
      "decision": "accept",
      "checklist": {
        "1_natural_language_not_n7_template": true,
        "2_gold_licensed": true,
        "3_missing_vs_denied": null,
        "4_ambiguity_rivals": null,
        "5_paraphrase_family": true
      },
      "notes": "short justification"
    }
  ],
  "accepted_ids": [],
  "rejected_ids": [],
  "rejected_reasons": {},
  "category_counts_authored": {},
  "category_counts_after_drop": {},
  "locked_category_counts": {
    "unambiguous_fact": 5, "definition": 3, "compose": 7, "multihop": 4,
    "ambiguity": 6, "context_dependent": 4, "missing": 4, "denied": 3,
    "constraint_temporal": 2, "distractor": 2
  },
  "category_count_broken": false,
  "paraphrase_families_intact": [],
  "paraphrase_families_broken": [],
  "n7_wording_overlap": [],
  "blockers": []
}
```

Use America/New_York local time from the box clock (`TZ=America/New_York date`).

Also write:

- `gold/reviewed_situations.json` — accepted situations only, unchanged from authored JSON (dropped, not edited).
- `gold/reviewed_utterances.jsonl` — utterances whose `situation_id` was accepted.
- `gold/reviewed_meta.json` — counts after drop, rejected ids, and whether locked category totals or paraphrase-family assignments are broken.

If any drop breaks a locked category count or a locked family (F01–F12), set `category_count_broken` or list the family under `paraphrase_families_broken`, and add a blocker: replacements need a new review and an amendment file; do not invent replacements.

Return a short report: accept/reject counts, rejected ids and reasons, whether category/family locks still hold, and blockers. No engine, no scores, no JARVIS edits.
