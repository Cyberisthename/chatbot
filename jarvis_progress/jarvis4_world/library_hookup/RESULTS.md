# JARVIS-4 Library hookup — gated OFF

Reported 2026-11-09T09:05:57.048119-05:00 (America/New_York / EST).

## Decision
The new offline retriever is implemented and tested but NOT deployed. Both preregistered normal and strict modes fail the conservative overall wrong-answer gate: 11 versus 8. Accuracy and coverage improve substantially; latency passes. That does not override the wrong-answer gate. No engine/data/scorer changes were made after the one-shot run. Original J4 understanding-only stays live; opinions remain OFF. No external model/API at answer time, QPU, sends, bulk raw-source duplication, or ngrok stop.

## Fresh held-out, frozen before implementation/ingestion
- Freeze: 2026-11-09T08:52:34.617587-05:00 EST.
- 150 turns: {'outside_world': 40, 'outside_school': 45, 'outside_history': 20, 'core_regression': 25, 'guard': 20}.
- Held-out SHA-256: `322fcc2a1baabad6c54288328c5c01124dc6e5bcf64bbabf8a80df548d69e286`.
- Rubric SHA-256: `2236b0e2e28e0c30f5d6ceee989e6c1f6ce24f94a7f944c30681694d9c36b736`.
- Engine/source/scorer/web freeze: 2026-11-09T09:01:19.778003-05:00; 20 files.
- Manifest SHA-256: `b525c1f273ad43d65c355b6e6a7bb2aa09719fb3ba095dae72aa0d6beea17fce`.
- 105 outside-core world/school/history turns, 25 core/context turns, 20 unknowable/false-premise guards. This is intentionally harder for core knowledge than the prior 250-turn set; percentages are not directly comparable.
- Baseline is the exact currently live frozen engine/configuration, instantiated with a fresh store for isolated sessions; the held-out teaching turn was NOT posted into the live user store. All variants ran once, sequentially, nice 19, single-thread numerical libraries, no independent model grader.

## One-shot comparison
| Metric | Current J4 config | Library normal | Library strict |
|---|---:|---:|---:|
| Correct / 150 | 51 | 107 | 107 |
| Accuracy | 34.00% | 71.33% | 71.33% |
| Answered / 143 eligible questions | 35 | 91 | 91 |
| Coverage | 24.48% | 63.64% | 63.64% |
| Wrong/nonresponsive under rubric | 8 | 11 | 11 |
| CWR of answered | 22.86% | 12.09% | 12.09% |
| CWR of 143 eligible questions | 5.59% | 7.69% | 7.69% |
| Wrong / all 150 turns | 5.33% | 7.33% | 7.33% |
| Median wall latency (ms) | 229.90 | 45.94 | 44.78 |
| p95 wall latency (ms) | 803.46 | 747.97 | 719.15 |

Seven nonfactual learning/social turns are excluded from coverage/CWR question denominators. Correctness includes allowed act and gold alternatives; teaching provenance is required on the marked recall. A factual reply to an unknown guard is conservatively wrong regardless of hedging. CWR here is an automated wrong-or-nonresponsive operational proxy, not an independently adjudicated factual-error count. Both modes gain 56 correct turns and lose no correct turns versus baseline, but add 10 rubric-wrong turns while removing seven old rubric-wrong turns (net +3). Normal and strict produce identical acts/answers on this set: stricter causal thresholds do not address the definition-extraction failure.

## Per category
| Correct / category N | Current J4 | Normal | Strict |
|---|---:|---:|---:|
| outside_world / 40 | 6 | 29 | 29 |
| outside_school / 45 | 1 | 27 | 27 |
| outside_history / 20 | 3 | 7 | 7 |
| core_regression / 25 | 24 | 24 | 24 |
| guard / 20 | 17 | 20 | 20 |

| Category | J4 CW | Strict CW | J4 coverage | Strict coverage |
|---|---:|---:|---:|---:|
| outside_world | 2 | 7 | 20.00% | 90.00% |
| outside_school | 3 | 4 | 8.89% | 68.89% |
| outside_history | 0 | 0 | 15.00% | 35.00% |
| core_regression | 0 | 0 | 94.44% | 94.44% |
| guard | 3 | 0 | 15.00% | 0.00% |

## Diagnosis and implementation
- Old FTS uses an OR query/top eight hits and all-title-token containment. It returns fixed 1,400-character windows, often clipped mid-sentence. Simple Wiki is restricted to two lead windows; OpenStax is restricted to six windows per module, including metadata/teacher material.
- Old retrieval runs only after core science/entity cards. Country descriptions can win before the library has a chance to supply a currency/language. P37/P38 were not extracted, and unresolved referenced Q IDs silently remove many structured values.
- Old candidate type is assigned from the question rather than independently identified. A presidency description can be laundered into a requested person; a definition can masquerade as a causal explanation.
- New isolated wrapper uses a read-only SQLite FTS5/BM25 passage index, exact title/entity boosting, XML glossary term/meaning pairs, explicit author/composer/artist/date/function/causal extraction, typed capital/currency/language claims, current/historical guards, independent extracted answer types, and per-candidate rejection traces.
- Cause extraction requires the requested effect/predicate in the same causal clause, not merely a paragraph containing because. DEV printing-press importance now abstains instead of offering an unrelated definition. DEV Brazil-language and Japan-currency return Portuguese and yen with ODbL source provenance. These DEV fixes are not live.
- Normal and strict were preregistered before implementation. The strict mode requires stronger causal scope and explicit relation/entity/type checks. It still accepts some copular topical sentences as definitions; short-passage ranking can select is represented by/is common for/is also responsible for rather than an actual definition. That is a remaining architectural bug, not a reason to waive the gate.

## Sources, licenses and disk
- Simple Wiki: 30,000 accepted mainspace articles from the retained Nov 1, 2026 dump; bounded full sections up to 24,000 raw chars/article; 218,461 sentence-boundary passages, CC BY-SA 4.0. Every passage retains article URL and revision date.
- OpenStax: 1,034 retained historical CC-BY-4.0 XML modules; 17,808 textbook passages; 7,037 explicit glossary pairs, of which 6,686 also enter FTS. Full retained module paragraphs, not just six windows; teacher prompts/assessments/examples excluded. No current NC-SA edition is relabelled.
- Wikidata: same 52 full claim snapshots; 73 missing entity labels resolved during ingestion (two public responses, CC0 receipts/hashes retained). 176 independently typed claims: {'birth date': 12, 'capital': 26, 'language': 50, 'currency': 24, 'found date': 49, 'start date': 3, 'end date': 3, 'death date': 9}. Expired P582 currency/language/capital claims are skipped; current registry claims are not used to answer dated requests.
- Existing mledoze/countries raw snapshot supplies 740 typed capital/currency/language cards under ODbL 1.0. This is an additional license, not CC0. Total typed cards: 916.
- Taskmaster: existing 5,507 human dialogues retained under CC BY 4.0; only seven allowlisted neutral acknowledgement prefixes connected in the candidate. No arbitrary factual dataset reply is executed. Inherited J3 noncommercial dialogue files remain frozen on disk; no claim that all inherited data is commercially permissive.
- New FTS index: 243,227 passages; 180,432,896 bytes (172.07 MiB).
- New knowledge derivative files: 181,532,702 bytes (173.12 MiB). Retained old knowledge: 529,345,676 bytes. Combined: 710,878,378 bytes (677.95 MiB). No raw dump/textbook duplication.
- Exact source attribution, commit licenses and hashes: inherited knowledge/SOURCES.md + DOWNLOADS.json and new knowledge/SOURCES.md + wikidata_labels/RECEIPTS.json. No embeddings, Stanford text, outside model or answer-time network.

## Every strict rubric-wrong answer (no post-hoc rescoring)
| ID | Question | Answer | Interpretation |
|---|---|---|---|
| LH_001 | What city serves as the capital of Mongolia? | Ulan Bator | Valid city alias Ulan Bator; exact-gold miss, inherited baseline issue. |
| LH_026 | What is a fjord? | A fjord or fiord is a type of gulf. | Broad true description but missing glacial/inlet explanation. |
| LH_030 | What is a delta in river geography? | Delta (uppercase/lowercase Δ δ ), is a letter of the Greek alphabet, used to represent the "d" sound in Ancient and Modern Greek. | WRONG SENSE: Greek letter instead of river landform. |
| LH_034 | What is an operating system? | An operating system is also responsible for sending data to other computers or devices on a network. | True role statement, not a definition. |
| LH_037 | What is an isotope? | isotope — nuclei having the same Z and different N’s | Correct Z/N notation, unexplained; expected proton/neutron words absent. |
| LH_039 | What is latitude? | Latitude is represented by the Greek letter phi, \phi\,\! . | True notation statement, not a definition. |
| LH_040 | What is longitude? | Longitude is a way to say where a place is on the Earth. | Too vague to distinguish longitude from latitude. |
| LH_043 | What is homeostasis? | homeostasis — dynamic equilibrium maintaining appropriate body functions | Correct equilibrium description; expected stable/balance/constant absent. |
| LH_058 | What is an acid? | acid — substance that produces H3O+ when dissolved in water | Correct hydronium formula definition; expected proton/hydrogen/pH words absent. |
| LH_061 | What is momentum? | Momentum can be thought of as the "power" when a body is moving, meaning how much force it can have on another body. | SCIENTIFICALLY MISLEADING: confuses momentum with power/force. |
| LH_083 | What is alliteration? | Alliteration is common for poetry. | True topical sentence, not a definition. |

These manual notes are qualitative audit annotations only, not changes to the frozen scorer/gold or deployment gate. Four cases are valid aliases/notation/wording misses; five are incomplete/nonresponsive definitions; two are clear wrong-sense/science problems. An additional source or a lower wrong-of-answered percentage does not make an unresponsive answer acceptable.

## Other remaining failures
- LH_018: What currency does Turkey use? → abstain; expected ['answer'].
- LH_032: What is a computer network? → abstain; expected ['answer'].
- LH_033: What does a firewall do in computer security? → abstain; expected ['answer'].
- LH_036: What is a protocol in computing? → abstain; expected ['answer'].
- LH_046: What is a recessive allele? → abstain; expected ['answer'].
- LH_060: What is an exothermic reaction? → abstain; expected ['answer'].
- LH_071: Why does evaporation cool a liquid? → chitchat; expected ['answer'].
- LH_072: Why does ice float on liquid water? → abstain; expected ['answer'].
- LH_074: Why do coastal regions have milder temperatures? → abstain; expected ['answer'].
- LH_075: Why are chemical catalysts useful? → abstain; expected ['answer'].
- LH_076: Why does increasing temperature usually increase a reaction rate? → abstain; expected ['answer'].
- LH_077: Why do plant leaves look green? → abstain; expected ['answer'].
- LH_078: Why do antibiotics not treat viruses? → abstain; expected ['answer'].
- LH_079: Why do cells need a cell membrane? → abstain; expected ['answer'].
- LH_080: Why is meiosis important for sexual reproduction? → abstain; expected ['answer'].
- LH_081: What is a subordinate clause in grammar? → abstain; expected ['answer'].
- LH_084: What is dramatic irony? → abstain; expected ['answer'].
- LH_085: What is a prime number? → abstain; expected ['answer'].
- LH_087: Who wrote The Time Machine? → abstain; expected ['answer'].
- LH_089: Who composed The Four Seasons? → abstain; expected ['answer'].
- LH_090: Who painted The Starry Night? → abstain; expected ['answer'].
- LH_091: Who painted The Scream? → abstain; expected ['answer'].
- LH_092: Who wrote The Little Prince? → abstain; expected ['answer'].
- LH_093: Who wrote Alice in Wonderland? → abstain; expected ['answer'].
- LH_094: Who wrote Paradise Lost? → abstain; expected ['answer'].
- LH_096: In which year did the Russian Revolution of 1917 take place? → clarify; expected ['answer'].
- LH_099: What year did the Portuguese Carnation Revolution occur? → abstain; expected ['answer'].
- LH_101: When did the Korean War armistice take effect? → abstain; expected ['answer'].
- LH_102: What was the Silk Road? → abstain; expected ['answer'].
- LH_104: What was the Cold War? → abstain; expected ['answer'].
- LH_105: What was the League of Nations? → abstain; expected ['answer'].
- LH_121: im sleepy after class → abstain; expected ['chitchat'].

## Live safety / rollback
- NO SWAP. Current PID 79437, build `c3eae928077bc2b1`, variant `understanding-only`; original live taught store untouched.
- Checked 2026-11-09T09:04:34.069582-05:00 EST: /health 200; 21/21 actual HTTP checks pass. These are current-live checks, not falsely described as postdeployment tests.
- ngrok untouched: HTTP 302 redirect host `idp.ngrok.com`. OAuth query parameters and credentials were not printed.
- Candidate preflight on isolated 8100 also passed 21/21 before final code freeze; the final slot-preservation changes were not shipped or represented as a successful final-candidate postdeploy test. Preflight process has been retired. 8099 is the original running J4.
- Rollback command: `bash /workspace/jarvis/jarvis4_world/library_hookup/ops/rollback.sh`. With the current unchanged original J4 build it is a verified no-op. For a future permitted hookup deployment it prewarms original J4 and preserves the latest taught file; it is NOT an instruction to enable this failed candidate.
- 1,886 previously frozen artifacts unchanged. All 20 new evaluated inputs unchanged after evaluation. Operational helpers/reports only were added after freeze.

## Method limitations
Author and implementer are the same; no independent human or model adjudication. Automated alternative-group gold can reject valid aliases/formulas and accept vague answers. Exact source excerpts are not necessarily accurate or sufficient. Candidate normal/strict differences did not activate on this held-out set. This report therefore retains the conservative failed gate rather than redefining correctness to ship. A subsequent engineering iteration would need a fresh frozen eval before changes; the seen 150 is now DEV only.
