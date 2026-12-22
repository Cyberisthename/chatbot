# NEURON-11 blinded review — amendment replacement u043

You are an independent reviewer. You did not write this replacement item. You must not write scoring scripts or any understanding-engine code.

## Hard rules

- Review only `gold/replacement_u043.json` (item u043).
- Do not look for, read, or invent arm outputs (A1–A4).
- Do not implement the engine or run scored experiments.
- Do not modify production JARVIS or N4/N7/N8 system files.
- Do not edit `PREREG.md`, `AMENDMENT-01.md`, `gold/situations.json`, `gold/utterances.jsonl`, `gold/gold_review.json`, `gold/gold_review_amendment01.json`, `gold/reviewed_situations.json`, `gold/reviewed_utterances.jsonl`, `gold/reviewed_meta.json`, `gold/replacements_u041_u042.json`, or `gold/replacement_u043.json`.
- If you reject u043, drop it. Do not rewrite it to help A4 or to restore a category count. Do not weaken the rubric to force acceptance.
- u011, u015, and u042 stay excluded or rejected. Do not revive them.
- Do not reuse or excuse NEURON-7 templates or reasoning patterns (`same_author_both`, `other_work`, `difference`, `compare_higher`, `compare_lower`, `yes_no_greater`, `count_above`, `direct` slot reads, `distractor_join`, `conflict_probe`, `uncertain_probe`). Check `/workspace/jarvis/neuron/neuron7_compositional/questions.json`.
- Verify licensing against `/workspace/jarvis/chat_rag/knowledge/uploaded_facts.jsonl` and `jarvis_notes.jsonl`.
- A true compose item must combine *related* information: there should be a licensed bridge between the cards, both cards should be needed, and the full answer should not be a single stored span. Do not accept an unrelated conjunction of two lookups (the reason u042 was rejected).

## Rubric (all applicable rows must be yes)

1. Natural language, not an N7-style `task`/`slot_*` template, and not a verbatim or template reuse of an N7 question.
2. Gold intent, act, entities, relations, constraints, unknowns, and denied claims are licensed by the utterance, context, and allowed sources. For compose: both source cards are needed and they are related.
3. missing vs denied if applicable (likely N/A).
4. Ambiguity/`must_keep_rivals` if applicable (likely N/A).
5. Paraphrase family if applicable (`family_id` is null; N/A).

Also record `not_n7_reasoning_pattern` and `related_multi_card_compose` as yes/no.

## Output

Always write `/workspace/jarvis/neuron/neuron11_understanding/gold/gold_review_amendment02.json` with reviewer_label, `reviewed_at` in America/New_York (`TZ=America/New_York date`), `author_self_review=false`, `saw_arm_outputs=false`, `engine_code_inspected=false`, the u043 decision and checklist, n7_wording_overlap, and blockers.

If u043 is accepted, also write:

- `gold/reviewed_situations_amended.json`: the 38 items from `gold/reviewed_situations.json`, plus accepted `u041` from `gold/replacements_u041_u042.json`, plus `u043`, still excluding u011, u015, and u042.
- `gold/reviewed_utterances_amended.jsonl`: utterances for that set (38 canonical from the first-round accepted items that are not paraphrase-only extras, plus their existing extra paraphrases, plus u041_p1 and u043_p1). Practical method: start from `gold/reviewed_utterances.jsonl` (62 lines), append u041_p1 and u043_p1. Expected total 64.
- `gold/reviewed_meta_amended.json`: counts; compose should be 7; permanently excluded ids; note that frozen_manifest is not written and no scored run was performed.

If u043 is rejected, do not invent a substitute and do not write the amended set files as if the count were restored. Report the leftover compose shortfall as a blocker.

Return accept/reject, reasons, category counts vs locked compose=7, and blockers. No engine, no scores, no JARVIS or PREREG.md edits.
