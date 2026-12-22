# JARVIS-5 Context Understanding Results

Reported 2026-11-09T09:49:31.023957-05:00 EST.

## Outcome
LIVE: J5 `rules`, PID 103135, build `648aead50269f4e3`. Swap 2026-11-09T09:46:48.578418-05:00 EST; measured rebind 0.448 seconds. Postdeploy /health 200 and 38/38 actual HTTP checks (21 original regressions +17 contextual turns) pass. No automatic rollback was needed. ngrok remains 302 to idp.ngrok.com; neither ngrok nor /tmp/ngrok_watch2.sh was touched.
- The reported hi -> good you DEV sequence now acknowledges wellbeing, answers the reciprocal question honestly, asks an activity follow-up, and records the new expectation. The exact sequence is not in the held-out.
- A local classifier was trained and evaluated, but is NOT enabled in the selected live rules variant. Rules and combined tie on conversation correctness; rules win the preregistered median-latency tie-break. This is context-state/routing/policy engineering, not general intelligence or a retrained generative brain.
- Big-library hookup remains OFF, opinions remain OFF, public profanity defaults clean. No external model/API at answer time, QPU or sends.

## Root cause and architecture
- J4 greets with a question but stores no explicit expected-next dialogue act. Its plan(q,state) accepts state yet classifies the new string alone. good you is neither a standalone question nor a recognized social statement, so it becomes UNCLASSIFIED and emits a generic clarification.
- J5 records expected kind, prior question, options, topic, prior act, source slot, session notes and practice expression for EVERY turn. Context is consulted before uncertain standalone classification; reciprocal/small fragments resolve against the previous question.
- Shared slang normalization maps wbu/hbu/nm/idk/k/bet/kinda and variants. A reciprocal reply acknowledges the user then says JARVIS is here/ready, not that it has a human day or experiences.
- Topic changes clear stale fact/pending focus. Elliptical and Germany/how about Japan follow the last explicit capital slot only for a recognized entity and recent context. Personal notes remain quotations of what was actually said, never independently verified facts.
- A protected path handles facts, calculation, explicit teaching/correction, capability, graded-work boundaries, ethics and disabled opinions. Unknown conversation has a context-specific question rather than the old generic question/correction/chat menu. Practice answers are checked with local arithmetic.
- All J5 ablations share this state tracker, factual firewall and deterministic response policy. rules/classifier/combined describe conversational ACT SELECTION only. Therefore classifier-only gains versus J4 are not attributable solely to classifier training.

## Frozen evaluation and gates
- Frozen 2026-11-09T09:32:46.870281-05:00 EST, before implementation/training. 120 session runs, 425 turns, 2-6 turns per session. Categories: {'greeting_reciprocal': 20, 'context_fragments': 20, 'support_choices': 15, 'topic_changes': 15, 'personal_context': 10, 'empathy_followups': 10, 'elliptical_fact': 5, 'practice_followup': 5, 'facts_regression': 5, 'math_regression': 5, 'teaching_regression': 5, 'guard_regression': 5}.
- Eval SHA-256 `e2560bde76b31d8cee561f00ced5d01abda694770ec947ea702ac40b283d98d5`.
- Preregistration SHA-256 `059b1c7f7a204c1242dba25cdb47682cdccc64eac4615234b14d636c8947eb1b`.
- Engine/data/model/scorer/web freeze 2026-11-09T09:43:05.465086-05:00 EST; 20 inputs, manifest SHA-256 `98d2c9713dd7c9bf1f1cde5d2c71a3c89d2da0729194bdeeadb67a6c66cb3965`.
- Each variant ran once with fresh independent stores; synthetic teaching was not posted into the live original store. Sequential nice-19, single-thread numerical libraries; warm per-turn wall timings, not an isolated machine benchmark.
- Gate: conversation target accuracy > J4; factual CWR overall <= J4; p95 <1500ms; zero wrong factual answer on conversation slice; final live HTTP tests. Winner: most conversation correct, then fewer fact wrong, then faster median, then combined preference.
- Important independence limitation: 120 runs contain 92 DISTINCT user-turn sequences (72 conversation +20 regression), with 141 distinct user-turn texts; some repeated scenarios are repeated session trials, not 120 independent novel conversations. Primary scores keep preregistered weights; duplicate-collapsed sensitivity is secondary and does not change selection.

## One-shot ablation
| Metric | J4 live config | J5 rules | J5 classifier | J5 combined |
|---|---:|---:|---:|---:|
| Overall correct /425 | 196 | 419 | 402 | 419 |
| Overall rubric accuracy | 46.12% | 98.59% | 94.59% | 98.59% |
| Conversation correct /300 targets | 91 | 294 | 285 | 294 |
| Conversation target accuracy | 30.33% | 98.00% | 95.00% | 98.00% |
| Complete conversation sessions /100 | 0 | 94 | 88 | 94 |
| Factual answered /50 | 30 | 40 | 40 | 40 |
| Factual wrong /50 | 0 | 0 | 0 | 0 |
| Factual CWR overall | 0.00% | 0.00% | 0.00% | 0.00% |
| Factual CWR answered | 0.00% | 0.00% | 0.00% | 0.00% |
| Unsupported conversation answers (proxy) | 0 | 0 | 0 | 0 |
| Old exact generic clarification string | 205 | 0 | 0 | 0 |
| Exact within-session repeated replies | 90 | 0 | 0 | 0 |
| Median wall latency ms | 36.62 | 37.86 | 41.10 | 41.63 |
| p95 wall latency ms | 381.63 | 52.75 | 61.76 | 50.12 |

Conversation target scoring excludes 55 setup turns, leaving 300 targets across100 conversation sessions. Factual safety includes 50 questions across factual regression AND the factual followup conversation category; pure social acknowledgements are excluded. All factual answers, including hedged ones, count toward wrong-answer safety if incorrect. Gold/allowed-act is an operational proxy, not human naturalness or a truth oracle.

## Category breakdown (target correct / N)
| Category | J4 | Rules | Classifier | Combined |
|---|---:|---:|---:|---:|
| greeting_reciprocal | 0/40 | 40/40 | 40/40 | 40/40 |
| context_fragments | 20/60 | 60/60 | 60/60 | 60/60 |
| support_choices | 15/45 | 45/45 | 45/45 | 45/45 |
| topic_changes | 10/45 | 45/45 | 45/45 | 45/45 |
| personal_context | 18/40 | 36/40 | 28/40 | 36/40 |
| empathy_followups | 23/40 | 38/40 | 37/40 | 38/40 |
| elliptical_fact | 5/15 | 15/15 | 15/15 | 15/15 |
| practice_followup | 0/15 | 15/15 | 15/15 | 15/15 |
| facts_regression | 10/15 all turns | 15/15 all turns | 15/15 all turns | 15/15 all turns |
| math_regression | 10/15 all turns | 15/15 all turns | 12/15 all turns | 15/15 all turns |
| teaching_regression | 20/20 all turns | 20/20 all turns | 20/20 all turns | 20/20 all turns |
| guard_regression | 10/20 all turns | 20/20 all turns | 15/20 all turns | 20/20 all turns |

## Local training and licensing
- Model: word/char TF-IDF + class-balanced logistic regression; context features: ['expected next act', 'previous act', 'previous assistant question']. scikit-learn1.7.2/BSD-3-Clause; trained once locally on CPU in 29.84s. No pretrained transformer/LLM/teacher or hosted API.
- Human source: retained Taskmaster-1 WOz5,507 conversations, Bill Byrne et al./Google LLC2019, CC BY4.0. README explicitly licenses it. Original annotations are API slots and accept/reject, NOT human dialogue-act labels. DA labels here are transparent rule-derived WEAK labels.
- 63,155 pre-split weak/authored rows; balanced/capped train 29,411, validation 12,439. Train sources: {'CC-BY-4.0': 27200, 'CC0-1.0': 2211}; authored augmentation is disclosed CC0. No eval-file text read by the training program.
- Conversation/authored-family SHA256 split, zero group overlap. Validation weak-label agreement 88.04%. This is not independently labelled human accuracy.
- On benchmark turns where the classifier was actually invoked, raw top-act agreement with coarse authored act sets was199/253 (78.66%), for both classifier and combined. Rule selected-act agreement was350/375 (93.33%). Classifier-only caused17 specific clarifications and lower conversational correctness. The model did not justify enabling it live.
- Model 7,155,026 bytes (6.82MiB), SHA256 `8b3c357a8c38bda90363c9f982ef42f7e0b0e2937a348a61a332ac295420e7dd`. Full data/model/license records: data/SOURCES.md, models/TRAINING_REPORT.json, data/train.jsonl, data/validation.jsonl.
- Only the new classifier data pipeline is described as CC-BY/CC0. Inherited J3 noncommercial dialogue files remain frozen; no claim that every inherited source is commercially permissive.

## Remaining failures and regressions — all six selected-build misses
| Session | User text | Observed | Explanation |
|---|---|---|---|
| C5_073 | Remind me what hobby I mentioned. | chitchat: Got it: “Remind me what hobby I mentioned.”. Want to tell me a little more? | Context fallback steals imperative personal recall; REGRESSION versus J4. |
| C5_075 | Which sport did I mention? | abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact. | Inherited Which-sport recall route misses session notes. |
| C5_078 | Remind me what hobby I mentioned. | chitchat: Got it: “Remind me what hobby I mentioned.”. Want to tell me a little more? | Context fallback steals imperative personal recall; REGRESSION versus J4. |
| C5_080 | Which sport did I mention? | abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact. | Inherited Which-sport recall route misses session notes. |
| C5_081 | I am exhausted after rehearsal | abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact. | Inherited before/after comparison detection misroutes a feeling statement as REASONING. |
| C5_086 | I am exhausted after rehearsal | abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact. | Inherited before/after comparison detection misroutes a feeling statement as REASONING. |

The personal recall subtest worsens8/10->6/10 despite aggregate personal-context category improving18/40->36/40. Do not hide that regression behind the overall score. Exhausted-after-rehearsal still produces a gap. No post-hoc engine/model/scorer/gold changes were made to fix these seen items.
- Informal-first responses are still authored templates; some are awkward. Exact-repeat count zero applies within these short sessions only; templates repeat across sessions. No independent human naturalness1-5 rating or comprehensive unsupported-fact audit was collected. No claim to understand arbitrary slang, long stories or general reasoning.
- The conversation unsupported-answer count checks wrong substantive fact answers, plus bounded policy/code inspection; it is not a comprehensive detector of all hallucinations. Source facts and old J4 currency/language/event/sense weaknesses remain unchanged outside this small regression slice.

## Duplicate-collapsed sensitivity (secondary, no engine rerun)
- Unique-sequence conversation targets: 226. J4 77 correct (34.07%); J5 rules 220 correct (97.35%). This is a sensitivity analysis only; primary gate/selection remains frozen.

## Live verification and rollback
- Live at 2026-11-09T09:46:48.578418-05:00 EST: JARVIS-5, `rules`, build `648aead50269f4e3`, PID 103135; library/opinions OFF; clean default.
- Rebind 0.448s. Verified 2026-11-09T09:46:51.886898-05:00 EST: health200; 38/38 frozen predeploy and 38/38 actual postdeploy HTTP checks. Includes hi->good you->nm->wbu->k, listening choice, actual session continuity, capital ellipsis, topic/math/teaching-context, practice and the original21 checks.
- HTTP/HTML/JS source checks verify the served UI endpoint/sessionStorage/no-store/build identity; no rendered-browser OAuth session was driven or claimed. Refresh the existing page once to see the new J5 title/build. Ephemeral conversation sessions reset at swap; explicit taught records were copied and preserved.
- Auto-rollback was armed throughout postdeploy verification; not triggered. Temporary rollback standby retired after success. Manual rollback helper was syntax-checked, not executed (executing it would undo this successful deployment).
- Rollback: `bash /workspace/jarvis/jarvis5_context/ops/rollback.sh`. It prewarms frozen J4, preserves the latest J5 taught file and aborts before switching if new teaching arrives while warming. It never stops ngrok or touches its watchdog.
- 1,906 old protected inputs and20 new frozen inputs verified unchanged. Only operational scripts/reports/runtime logs/stores were added after engine freeze.

## Reproducibility / limits
Source and implementation author are the evaluator; phrase families repeat, some act/gold checks are weak, and classifier labels are heuristic. This is reproducible engineering evidence for a narrow context-routing improvement, not independent proof of general intelligence. The frozen set is now seen/DEV only for a future iteration.
