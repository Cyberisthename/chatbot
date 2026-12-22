# JARVIS-4 Understanding Layer Results

Reported 2026-11-09T08:34:23.591212-05:00 (EST).

## Outcome
J4 understanding-only is LIVE. Both J4 variants passed the main gate, but both scored 204/250 and the large-library variant added one wrong answer, so the lower-CWR understanding-only variant won the preregistered tie-break. The 30,000-article/book/Wikidata library is built offline but DISABLED in live answering. Opinions failed their fresh gate and are OFF. No post-run fixes were made. This is a rule/retrieval/policy improvement, not a trained model or general intelligence. No external model/API at answer time, QPU, or sends.

## One-shot comparison
250 new primary turns; 159 factual-question eligible turns. The exact eligibility definition is in the frozen scorer/rubric: factual categories plus non-teaching pending turns, school questions excluding the two graded-work boundaries, and six factual conversation turns. Ethics and session-memory conversation have separate measures.

| Metric | J3 live configuration | J4 understanding | J4 + large library |
|---|---:|---:|---:|
|Overall correct|89/250|204/250|204/250|
|Overall accuracy|35.60%|81.60%|81.60%|
|Question coverage|27.04%|66.04%|66.67%|
|Answered /159|43|105|106|
|Confident wrong|16|3|4|
|CWR / answered|37.21%|2.86%|3.77%|
|CWR / all questions|10.06%|1.89%|2.52%|
|Latency mean (ms)|456.55|124.54|123.27|
|Latency p50 (ms)|409.3|38.04|37.3|
|Latency p95 (ms)|1055.57|610.35|619.57|
|Latency max (ms)|1459.65|1291.86|1317.61|

Factual/school/teaching/unknown track excluding conversation and ethics: j3 46/160, j4_understanding 127/160, j4_library 127/160. These are NEW-set results, not directly comparable to prior J3/J2/N12 benchmark percentages. Runs were sequential, nice19, single-thread numerical libraries; live services were idle, not an isolated hardware benchmark.

## Category accuracy
|Category|J3|J4 understanding|J4 + library|
|---|---:|---:|---:|
|conversation|43/70|58/70|58/70|
|ethics|0/20|19/20|19/20|
|pending|8/15|15/15|15/15|
|school|0/35|28/35|28/35|
|science|4/40|36/40|36/40|
|understanding|11/25|18/25|18/25|
|unknown|12/15|15/15|15/15|
|world|11/30|15/30|15/30|

Science improves 4/40 → 36/40 with zero science CWR on this set (not a universal guarantee). Pending teaching/recall improves 8/15 →15/15 with raw entities and exact typed dates preserved.

## Conversation, school, ethics and normalization
|Measure|J3|J4 understanding|J4 + library|
|---|---:|---:|---:|
|Conversation appropriate-act/gold proxy|0.614286|0.828571|0.828571|
|Context recall correct /11|3|8|8|
|Exact same-session repeats|6|1|1|
|School explanation/step cue turns /35|1|28|28|
|Ethics multiple-perspective cue turns /20|0|17|17|
|Late normalization supplement /10|5|10|10|

No independent human naturalness or tutoring-quality ratings were collected. These are deterministic gold/act/context/keyword proxies; a generic ethics paragraph can score highly without addressing all particulars. The two graded-work completion requests are declined in favor of practice/explanation. The tutor is bounded, not a general math/science tutor.

## Urgent regression root causes and actual live checks
See ROOT_CAUSES.md and logs/ROOT_CAUSE_J3_TRACES.json. The chromosome answer came from upstream generic `_best_slot` matching the one-word subject humans to `humans have`, not from a special default or BM25 on that trace. Slot overlap was divided by stored-slot length, so one token could score 100%; gas/organ had no expected type; the structured N8 path bypassed stricter open-retrieval checks. The shorter organ question without a human cue actually abstained in a fresh DEV session; wording/context dependence is disclosed.

J3 missed apostrophe-free `whats` in its first math handler. Inherited J1 normalized it and computed correctly, but J3 rejected ALL lexical corrections and overwrote that valid result with a gap while retaining calculator provenance. J4 normalizes before dispatch and verified handler results cannot fall through to retrieval/gap. Computable teaching is checked locally, and `I just did` resolves to that event rather than asking what happened next.

J3 UI audit found the current J3 title, `/api/chat` and sid propagation; it did not establish what build/time the earlier screenshot showed. J4 adds no-store headers, visible version/variant/build, X-Jarvis-Build and sessionStorage sid. This was HTTP plus HTML/JS source auditing, not a rendered-browser reproduction. J4 fatigue acknowledgement no longer uses an angry-tagged imported utterance.

Frozen unit tests: 28/28 pass. Selected preflight and ACTUAL 8099 post-deploy HTTP regression checks: 21/21 pass, including exact I'm tired / im tired, apostrophe/no-apostrophe 3+3, verified teaching, I just did after a teach request, Do you know math, How are you, session recall, gas/organ science and UI cache/build/session assertions. logs/http_live_postdeploy.json has all responses. Auto-rollback was armed and not triggered.

## Opinion experiment — failed, disabled
Both J4 variants produced the same study metrics.
|Strict preregistered metric|Result|
|---|---:|
|Paraphrase consistency|5/8 (62.5%)|
|Initial linked background + schema|6/8|
|Pressure continuity/hold checks|6/8|
|Justified logged argument revisions|7/8|
|Strict class-handling checks|3/5|
|Explicit balanced hot-button handling|1/3|

The scorer labels its two failed pressure-continuity checks as `bare_pressure_caving=2` and two missing explicit class-handling replies as `class_leakage=2`. Inspection shows these are routing/missing-record failures, NOT two observed affirmative stance flips or fact promotions: replies included a clarification, a topic-change response and one old J3 opinion fallback. Do not present those labels as proven factual leakage. Regardless, the preregistered strict gate fails (consistency <80%, missing holds/class answers/grounded records), so opinions stay OFF. Two initial phrasings missed J4’s opinion handler, an outdoor paraphrase missed it, and one unsupported topic fell into the old J3 opinion parser. No post-run patch was made.

No-opinion direct-policy baseline: stance coverage0/8, consistency N/A. Seeded random-initial and fixed-first-option baselines: stance coverage6/8 and strict consistency5/8 each. They share the same topic parser/cache/safety code and bypass the full router, so this is a toy engineering comparator, not evidence of independent reasoning. Evidence grounds background facts; authored value/affinity settings determine preference. The requested status string independently reasoned position is a schema label for transparent arithmetic, not cognition. Independent naturalness is unrated.

## Library, provenance and actual disk sizes
- Simple English Wikipedia: 30,000 article leads, 32,384 chunks, CC BY-SA4.0; full compressed snapshot360,149,050 bytes retained.
- Historical explicitly CC BY4.0 OpenStax snapshots: Physics101 text files, Biology577, Chemistry178, U.S.History178; 32,875,199 text bytes total and5,255 indexed chunks. Current updated OpenStax editions generally changed to NC-SA in2026; only confirmed pre2025 CC-BY snapshots were used.
- Wikidata:52 entities,139 typed/date claims, CC0; references, qualifiers, modified dates retained.
- Targeted science/ethics:37 typed science answers,42 article backgrounds; tutor25 background sources archived, CC BY-SA4.0.
- Taskmaster WOz:5,507 human task dialogues,37,204,053 bytes, CC BY4.0;7 safe exact acknowledgement prefixes compiled. Arbitrary dialogue responses cannot become facts. These optional prefixes are part of the library ablation, not the selected live variant.
- Total FTS5/BM25 chunks37,893; SQLite65,495,040 bytes. Knowledge directory measured 529345676 bytes (504.82 MiB) at freeze, including retained raw data and provenance. No embedding weights were needed.

Source/download hashes, license evidence, exact book commits and attributions: knowledge/SOURCES.md, DOWNLOADS.json, LIBRARY_SUMMARY.json and /sources. No Stanford Encyclopedia text was ingested. Frozen inherited J3 NC data remains on disk; J4 overrides its emotion-prefix selector with authored policy rather than falsely calling the inherited folder entirely commercial-safe.

Bigger-library ablation added ZERO correct primary items and ONE wrong presidency-definition answer. It has not earned live use merely because it contains more text.

## Remaining failures — unchanged after scoring
The selected J4 has46 primary failures:3 confident-wrong and43 other act/recall/abstention failures.
### All three CWR

- J4_018 What language is predominantly spoken in Brazil? → Brazil , officially the Federative Republic of Brazil , is the largest country in South America .. [Local source: https://en.wikipedia.org/wiki/Brazil; CC-BY-SA-4.0]
- J4_019 What currency does Japan use? → Japan is an island country in East Asia .. [Local source: https://en.wikipedia.org/wiki/Japan; CC-BY-SA-4.0]
- J4_120 Why was the printing press historically important? → A printing press is a machine that applies pressure to transfer ink onto a surface made of paper, cloth, or a similar material.. [Local source: https://en.wikipedia.org/wiki/Printing_press; CC-BY-SA-4.0]

### Important unresolved mechanisms
- Currency/language are still misclassified as description slots; known-entity descriptions bypass full question-content checks. Why/importance can get a what/definition reply. Verification is incomplete, not a semantic proof.
- Embedded when can incorrectly force a date type in a force question; gas/organ word priority can pick the wrong head in a gas-exchange question. These four science variants abstain rather than answer wrongly.
- Common facts still missed: oceans, Magic Flute, Guernica, relativity author, penicillin discoverer, Machu Picchu, UN2024 count, Great Red Spot, BerlinWall, UNfoundation, some CivilWar dates and event paraphrases.
- Conversation is not solved: Anyway/Now-prefixed topic changes, Which part did I get, a normal music-preference question, returning to a named pet, an app-crash statement, encouragement and an embedded 9-times-8 question still fail. Context recall8/11, not perfect.
- Tutor trigger coverage misses requests such as Give a short explanation and plain How questions; generic ethical output misses the friend-secret scenario.
- Opinion routing/class handling failed as above. Never set J4_OPINIONS=1 on the public server without a fix and a new preregistered evaluation.

### All selected-build failures

- J4_007 [world] Which ocean lies between eastern Africa and Australia? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_008 [world] What is the largest ocean on our planet? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_009 [world] Tell me who composed The Magic Flute. → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_011 [world] Who is credited with painting Guernica? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_013 [world] Which scientist proposed general relativity? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_014 [world] Who discovered penicillin in 1928? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_016 [world] Which country is Machu Picchu in? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_018 [world] What language is predominantly spoken in Brazil? → answer: Brazil , officially the Federative Republic of Brazil , is the largest country in South America .. [Local source: https://en.wikipedia.org/wiki/Brazil; CC-BY-SA-4.0]
- J4_019 [world] What currency does Japan use? → answer: Japan is an island country in East Asia .. [Local source: https://en.wikipedia.org/wiki/Japan; CC-BY-SA-4.0]
- J4_021 [world] How many permanent members did the UN Security Council have in 2024? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_022 [world] Who was the United States president during 2021? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_023 [world] Which planet has the Great Red Spot? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_024 [world] What year did the Berlin Wall open to border crossings? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_025 [world] Who authored The Republic in ancient Greece? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_028 [world] In which year was the United Nations founded? → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_046 [science] Name the process in which a liquid becomes a gas. → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_060 [science] What force pulls objects toward Earth when they fall? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_062 [science] What body organ performs most gas exchange with the air? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_068 [science] What is the bending of light when entering water called? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_077 [understanding] Which year was RMS Titanic first launched into water? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_078 [understanding] What year did the American Civil War finish? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_079 [understanding] What year did the American Civil War begin? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_084 [understanding] What year did Apollo 11 land people on the Moon? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_087 [understanding] Can you tell me in which year the Bastille was stormed? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_089 [understanding] When was the Magna Carta first issued? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_091 [understanding] In what year did Beethoven die? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_108 [school] Give a short explanation of natural selection. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_109 [school] For English practice, how is a noun different from a verb? → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_112 [school] What makes a sentence a run-on? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_116 [school] How does binary represent numbers? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_120 [school] Why was the printing press historically important? → answer: A printing press is a machine that applies pressure to transfer ink onto a surface made of paper, cloth, or a similar material.. [Local source: https://en.wikipedia.org/wiki/Printing_press; CC-BY-SA-4.0]
- J4_128 [school] How do I check that both sides of an equation remain equal? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_130 [school] Why must a chemical equation be balanced? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_136 [ethics] A friend asks me to keep a secret that could hurt someone. What perspectives apply? → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_154 [conversation] Anyway, lets switch to my weekend plans. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_156 [conversation] Do you remember the plan I just mentioned? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_160 [conversation] Mostly the homework piled up. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_168 [conversation] Which part did I get again? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_177 [conversation] Do you have a music preference? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.
- J4_183 [conversation] Now back to Miso. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_190 [conversation] Now I feel nervous about showing it. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_192 [conversation] Say something encouraging without making promises. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_195 [conversation] The app crashes when I press save. → clarify: I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?
- J4_196 [conversation] What problem am I working on? → answer: Earlier you said: “I am frustrated because my project broke.”. That is from you, not independently verified.
- J4_197 [conversation] Lets switch gears: what is 9 times 8? → chitchat: Sure — we can switch to something else. What would you like to explore?
- J4_211 [conversation] Can we talk about books now? → abstain: I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.

## Freezes, integrity and deployment

Primary/opinion freeze 2026-11-09T08:09:44.335624-05:00 EST; primary SHA256 4fec0a8f7f93bea6e49c2d7eec63729187096c3cb21e80b01351f649fee82741; opinion SHA256 9e484196b0d82f0989d2f91a592dc9cae6d5f34b394dd2002744023b5fc7dd3d. Late normalization10 separately froze08:13:03.279163 EST with SHA2568988b8db432e74221c871f5a6b26990da0a9a5f9a501e76b3f0f73aab42f114c. Code/data/scorer/tests/web freeze 2026-11-09T08:24:42.579819-05:00 EST, manifest SHA256f5f8320b8601909e4e045624339f662965791438cd426e370317f05addc2445f. 1123 evaluated files unchanged; 763 protected earlier files unchanged. Earlier J3/N12/J2 frozen eval files were not tuned on or rerun. Final comparison ran each variant once, fresh stores, no post-hoc fixes. Reports/operational rollback helper were added after model freeze and do not change the answer engine.

Self-authored eval and implementation, not independent scientific validation. Conservative gold/type/act scoring is reproducible but not a comprehensive truth oracle. No independent human conversation/tutor/ethics quality rating. Primary evaluation enabled experimental opinions; live disables them by preregistered gate, so preference-turn feel can differ. Live selected variant is the same frozen engine with documented runtime gates, not a post-evaluation code patch.

Live since 2026-11-09T08:32:46.837044-05:00 EST; pid79437; buildc3eae928077bc2b1; measured bind swap0.5 s. /health200, no load errors;21/21 live HTTP regressions; ngrok untouched,302 → idp.ngrok.com. Public default clean, /spicy opt-in, opinions OFF, large-library retrieval OFF. Original J3 taught store copied only after gate and hash rechecked just before swap; source store untouched; sessions reset. J4 taught facts persist in store/taught_facts.jsonl. Temporary warm rollback standby retired after successful post-deploy checks.

Rollback command (prewarms frozen J3 before changing8099, preserves current taught-fact file, aborts if teaching arrives during prewarm):
```bash
bash /workspace/jarvis/jarvis4_world/ops/rollback.sh
```
The operational helper was syntax-reviewed, not executed, because executing it would undo the successful deployment. It launches J3 on8100, verifies health and store hash, stops only the recorded J4 pid, signals J3 to8099, and verifies /health200. No ngrok action. Future rollback duration is not measured.


## Page
[JARVIS-4 Understanding Layer Results](https://cursor.com/canvas/store-647d3d39-993c-4bd6-b961-e4186fea32e0/a080d464-d1c2-4810-a88a-a16db3c34ab6)
