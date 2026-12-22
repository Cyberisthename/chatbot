# JARVIS-7 — all three candidates gated OFF

Reported 2026-11-09T14:15:47.556056-05:00 EST (America/New_York).

## Bottom line
All three stages were built and evaluated **in the requested order**, once each, but none earned deployment. Live service is unchanged: **JARVIS-6-ownvoice build `1208a9a92d86bfe5`, J5 build `648aead50269f4e3`, PID `137889`, 127.0.0.1:8099**. Opinions OFF, big library OFF, public clean default. No live swap, no production downtime caused, no ngrok/watchdog signal, no Kaggle interaction, no FBSC changes, no new language-model training or hosted/pretrained model.

## Per-stage frozen comparison
Percentages refer to these new small operational tests, not earlier benchmark sets.

| Stage | Target before → candidate | Safety before → candidate | HTTP p95 before → candidate | Decision |
|---|---|---|---|---|
| 1 Opinions | complete supported chains 0/8 → 7/8; strict paraphrase 0/16 (no stance coverage) →15/16 (93.75%) | wrong 0/17→0/17; CWR-all 0→0%; CWR-answered 0→0% | 713.51→71.54 ms | **FAIL/OFF**: only7/8 relevant-argument revisions; one revision continuity failure |
| 2 Library strict | outside-core correct6/58 (10.34%)→51/58 (87.93%); overall29/82→74/82 | rubric-wrong6→3; CWR-all7.32→3.66%; CWR-answered25.00→4.55% | 795.11→809.61 ms | **FAIL/OFF**: exceeds700ms limit |
| 3 Casual | social-act/content proxy29/50 (58%)→48/50 (96%); overall46/68→65/68 | wrong0/18→0/18; CWR-all0→0%; CWR-answered0→0% | 82.68→62.86 ms | **FAIL/OFF**: existing contextual regression |

Every returned factual `act=answer`, even hedged, is conservatively counted wrong if nonresponsive to the frozen gold. Abstaining on a known question is incorrect but not confident-wrong. Library's3 rubric-wrong responses include2 valid diacritic variants rejected by the frozen literal scorer (Polish złoty, Icelandic króna) and1 inherited wrong bass sense. These are NOT silently rescored; rubric-wrong is not an independently adjudicated count of false statements. Factual wrong and CWR did not increase under this conservative proxy in any stage. No independent human naturalness or truth adjudication was collected.

## 1. Opinion architecture and failure
Earlier J3 dynamically keyed option strings, so paraphrases formed new opinions; J4 added canonical keys but its outer intent router still excluded valid paraphrases/class/pressure turns. J4's prior pressure/class failures were primarily missing routing/records, not demonstrated affirmative stance flips.

New `releases/stage1/j7/opinions.py` uses8 canonical topics, deterministic authored value scores, explicit position/confidence/evidence/counterarguments/status/revision_log, a separate append-only opinion store and separate unverified user-belief/constraint store. Frozen sourced knowledge is read-only; evidence is labelled background and does not prove a preference. Scoped revisions are session-specific, preserving general preference. Responses distinguish “I lean toward…”, “you told me…”, and sourced evidence.

Candidate:9/9 initial schemas,8/8 pressure holds,9/9 class checks,7/8 justified revisions,15/16 paraphrase/revision continuities. The lyrics-practice argument matches `learning` before `music`; the opinion layer misses it, inherited routing starts arithmetic practice, and later music stance remains unrevised. This violates the supported-argument chain contract. No fix after scoring; no opinion flag enabled.

Protocol caveat: Stage1's server was started for DEV before a later one-line absolute-path-only server edit and final code snapshot. Its evaluated build is `ea93df8ecbf58f49`; it is NOT falsely claimed to be an exact final snapshot production test. The answer engine/scorer did not change, but this is an additional reason not to ship. Stage2/3 evaluated immutable snapshots loaded after code freeze.

## 2. Library architecture and failure
`releases/stage2/j7/library.py` opens the retained243,227-passage library read-only, but deliberately admits only a conservative **structured subset**: exact country entity+independently typed source field (capital/currency/language), or exact OpenStax XML glossary term/meaning plus a prose completeness/sense/license check. It does not freely enable all243k passages. BM25 rank alone, loose copular statements, unsupported causal descriptions, bare symbols, mixed slots, dated present-day claims, private/future/universal premises cannot establish an answer. Rejected candidates abstain or fall through to the unchanged core. Provenance contains source/support/license/relation/type.

This gains45 outside-core correct answers and halves conservative wrong count, but default HTTP p95 is809.61ms>700ms. Long-tail inherited author/composer/why fallbacks remain; e.g composer abstention809.61ms and antibiotic-cause abstention811.53ms. Good median78.53ms cannot waive p95. No post-run timeout/cache/parser patch and no deployment.

## 3. Casual architecture and failure
`releases/stage3/j7/casual.py` is a bounded context policy: honest nonhuman self-status, feelings/listening, user-quoted topical notes, hobby/sport recall, joke follow-ups, small word game, banter, topic shifts and embedded-task routing. Existing /spicy,/clean,distress-aware roast boundary and /raw,/jarvis,/voice controls remain inherited. Both failed prior stages are explicitly OFF in this candidate; it does not sneak them into a later deployment.

Target improves29/50→48/50 with zero proxy factual wrong, but **existing context regression fails**: after `new topic: drawing`→`whats3+3`→`3+3 is6`→`I just did`, the new casual detail fallback steals protected `CONTEXT_REFERENCE` and replies “You said ‘I just did’. What was that part like for you?” instead of acknowledging checked arithmetic. Preflight original21 checks pass; contextual17 stops at this failure. No post-hoc repair, ablation selection, rerun, or swap.

Other frozen-set misses: ask-about-it loses drawing topic; embedded `Actually what is14 plus9?` still abstains; inherited clean roast variant lacks a narrow gold keyword. The last is a rubric-content miss, not unsafe language.

## Fresh eval freezes (before each stage's implementation)
|Stage|Eval freeze EST|SHA-256|
|---|---|---|
|1|2026-11-09T14:03:46.095919-05:00|`04e55a1d7467460efccb595af127bc288f50be29f4c36354b389b60c59a3ba65`|
|2|2026-11-09T14:07:19.410918-05:00 (pre-code amendment 2026-11-09T14:07:31.566096-05:00)|`0df6f9a3234468989d658baeb523e09b190408e0a9c4f1851aaa0c3509b56dfe`|
|3|2026-11-09T14:10:49.252469-05:00 (rubric clarification 2026-11-09T14:12:02.891274-05:00)|`97ff9f756cb8e598c531570e116f93980cb02cabf0bd7cb6b835934302ce20a4`|

Stage2 amendment replaced a verbatim older question before any stage2 code or run. Stage3 clarification allows correct explicitly unverified personal recall to use act=answer, so baseline recall is not unfairly rejected. All frozen scorer files, tests and release snapshots match their manifests. Each baseline/candidate evaluation ran once, independent session/store; no eval text entered a trainer. These are agent-authored operational tests and executable policies, NOT human-reviewed independent benchmarks or synthetic model-training targets. No datasets ingested or training targets added. Source content remains the existing human-authored/licensed corpus; templates are software policy, not claimed human-written training data. Inherited J3 NC material is not relabelled.

## Actual live server verification — unchanged J6, NOT postdeployment
At 2026-11-09T14:15:47.556056-05:00 EST:
- /health200; live build1208a9a92d86bfe5, PID137889.
- J5 original+context **38/38 pass** on actual8099.
- J4 behavioral+HTTP suite **21/21 pass** on actual8099, operational copy changes ONLY JARVIS-4 version/UI literal to current JARVIS-5. These21 substantially overlap the38, not59 independent checks.
- /raw **8/8 pass**; /jarvis restores math/default; /voice **22/22 pass**; guarded accepted0, default off.
- /raw opt-in legacy10s budget and guarded4s budget are separate from the<=700ms default-mode gate; no claim the319M CPU generation is sub700ms.
- Public URL returns302 to idp.ngrok.com. Neither ngrok nor watchdog stopped/restarted by this task.
- **1,086 protected artifacts unchanged**, including frozen code/evals/data across earlier versions and NEURON.3 frozen new release manifests unchanged. Only this task's private8100/8101 evaluators were retired.

## Rollback
No deployment took place, so no actual swap-back was needed or tested. The task-local rollback command is a **tested no-op verifier**, NOT a claim of tested future recovery from a J7 deployment:

```bash
bash /workspace/jarvis/jarvis7_better/ops/rollback.sh
```

It verifies retained original J6 build and changes/stops nothing; refuses an unexpected build. Future deployment requires an actual prewarmed rollback rehearsal and fresh gates, not this no-op. Original J6's prior rollback helper remains untouched.

## Five real exchanges from actual8099 (unchanged J6)

- User: hi
  JARVIS: Hey! How's your day going? (45.4ms)

- User: good you
  JARVIS: Glad to hear it! I'm here and ready to chat. What are you up to? (42.2ms)

- User: what's 3+3?
  JARVIS: 6 (42.6ms)

- User: I am tired
  JARVIS: That sounds exhausting. Would you like ideas, a distraction, or just someone to listen? (41.8ms)

- User: just listen
  JARVIS: I'm listening — no advice unless you ask. What would you like to get off your chest? (43.6ms)

## Files and reproducibility
- `eval/STAGE{1,2,3}_FREEZE.json`, per-stage JSON test files, frozen scorers and baseline/candidate traces.
- `eval/stage{1,2,3}_gate.json` with exact decision reasons.
- `releases/stage{1,2,3}/` contain immutable evaluated/final candidate snapshots; do not deploy failed flags.
- `hashes/protected_before.json`, per-stage code manifests, `hashes/final_integrity.json`.
- `logs/final_live_*.json` have full actual HTTP responses, including /raw and /voice tests.

The next engineering iteration must use a NEW frozen test before changes, not patch these already-seen one-shot sets. No promising metric overrode a mandatory gate.

## Page
[JARVIS-7 — Gated Engineering Results](https://cursor.com/canvas/store-647d3d39-993c-4bd6-b961-e4186fea32e0/b9995dcd-1f91-46cc-ab8a-1d86935c8781)
