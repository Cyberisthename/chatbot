# NEURON-11 blinded review — amendment replacements u041 and u042

You are an independent reviewer. You did not write these replacement items. You must not write scoring scripts or any understanding-engine code.

## Hard rules

- Review only the two new items in `gold/replacements_u041_u042.json` (u041, u042).
- Do not look for, read, or invent arm outputs (A1–A4).
- Do not implement the engine or run scored experiments.
- Do not modify production JARVIS or N4/N7/N8 system files.
- Do not edit `PREREG.md`, `gold/situations.json`, `gold/utterances.jsonl`, `gold/gold_review.json`, `gold/reviewed_situations.json`, `gold/reviewed_utterances.jsonl`, or `gold/reviewed_meta.json`. Those originals stay as-is.
- Do not rewrite a rejected replacement to help A4. Drop it instead.
- u011 and u015 are permanently excluded. Do not revive or reword them. These replacements must be genuinely new situations.
- Do not reuse NEURON-7 templates or reasoning patterns (`same_author_both`, `other_work`, `difference`, `compare_higher`, `compare_lower`, `yes_no_greater`, `count_above`, `direct` slot reads, `distractor_join`, `conflict_probe`, `uncertain_probe`). Check `/workspace/jarvis/neuron/neuron7_compositional/questions.json` query texts and `task` fields.
- Verify licensing against `/workspace/jarvis/chat_rag/knowledge/uploaded_facts.jsonl` and `jarvis_notes.jsonl` (raw files, not hearsay).

## Rubric (all applicable rows must be yes)

Same five rows as locked PREREG:

1. Natural language, not an N7-style `task`/`slot_*` template, and not a verbatim or template reuse of an N7 question (including `same_author_both` “who wrote both X and Y”).
2. Gold intent, act, entities, relations, constraints, unknowns, and denied claims are licensed by the utterance, context, and allowed sources. Both source cards should be needed for a true compose item (the full answer should not be a single stored span).
3. `missing` vs `denied` if applicable (likely N/A here).
4. Ambiguity/`must_keep_rivals` if applicable (likely N/A here).
5. Paraphrase family if applicable (these items have `family_id` null and one canonical wording; N/A).

Also record an extra check (does not replace the rubric): `not_n7_reasoning_pattern` yes/no.

## Output

Write `/workspace/jarvis/neuron/neuron11_understanding/gold/gold_review_amendment01.json` with reviewer_label, `reviewed_at` in America/New_York (`TZ=America/New_York date`), `author_self_review=false`, `saw_arm_outputs=false`, `engine_code_inspected=false`, per-item decisions and checklist, accepted_ids, rejected_ids, rejected_reasons, n7_wording_overlap, and blockers.

If both are accepted, also write:

- `gold/reviewed_situations_amended.json`: the 38 accepted items from `gold/reviewed_situations.json` plus u041 and u042 unchanged from the replacements file, still excluding u011 and u015.
- `gold/reviewed_utterances_amended.jsonl`: utterances for that amended set (62 prior + 2 new = 64).
- `gold/reviewed_meta_amended.json`: counts after adding accepted replacements; compose should be 7 if both accepted; list permanently excluded ids; note that frozen_manifest is not written and no scored run was performed.

If either is rejected, do not invent a substitute, do not write an amendment-ready complete set as if the count were restored, and report the leftover compose shortfall as a blocker.

Return accept/reject, reasons, post-drop/add category counts vs locked counts, and blockers. No engine, no scores, no JARVIS edits, no PREREG.md edits.
