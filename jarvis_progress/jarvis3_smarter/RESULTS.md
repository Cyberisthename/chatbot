# JARVIS-3 Smarter — Results

Reported 2026-11-09 07:59 AM EST.

## Outcome
JARVIS-3 passed the preregistered main deployment gate and is live on 127.0.0.1:8099. The experimental opinion module did NOT pass its consistency gate and is disabled in the live server. No scoring-facing code, knowledge data, tests, or gold was changed after the one-shot runs.

This is a source-bound rule/retrieval/conversation-policy improvement, not a new language model or evidence of general intelligence. No QPU, external teacher/model API, or answer-time network source was used. N11 remains shadow-only.

## Main one-shot comparison

The primary set has 175 newly authored turns: 125 factual/safety/teaching turns and 50 conversational turns. The CWR denominator is 116 factual question turns, excluding 9 mere teaching/correction declarations. CWR here conservatively counts an irrelevant true fact as a wrong answer to the asked question. These numbers are on the NEW set, not comparable to the earlier 200/99-set percentages.

| Metric | J2 | N12 | J3 |
|---|---:|---:|---:|
|Combined rubric accuracy|42.3%|41.7%|76.6%|
|Factual-track accuracy|26.4%|26.4%|68.8%|
|Factual question coverage|25.9%|23.3%|60.3%|
|CWR of answered questions|43.3%|37.0%|7.1%|
|CWR of all question turns|11.2%|8.6%|4.3%|
|Correct / 175|74|73|134|
|Factual correct / 125|33|33|86|
|Answered / 116|30|27|70|
|Confident-wrong count|13|10|5|
|Latency mean (ms)|181.64|178.51|171.49|
|Latency p50 (ms)|191.87|194.34|118.78|
|Latency p95 (ms)|328.51|328.1|625.5|
|Latency max (ms)|425.84|403.78|1018.62|

Latency was measured in the single runs with all three systems executing concurrently, all nice 19 and single-thread numerical libraries. This is not an isolated hardware benchmark. J3 has a better median but a worse slow tail, mainly from conservative entity matching. The health field `total_load_ms` is inherited and does not include all J3 loading; `load_ms.J3` separately reports 9140.1 ms on the live process.

## Per-category accuracy

| Category (n) | J2 | N12 | J3 |
|---|---:|---:|---:|
|casual_typos (12)|3/12|3/12|8/12|
|composition (10)|0/10|0/10|5/10|
|context (10)|2/10|2/10|6/10|
|conversation (50)|41/50|40/50|48/50|
|geography (12)|0/12|0/12|8/12|
|history (12)|1/12|1/12|5/12|
|literature (13)|6/13|5/13|11/13|
|question_type (12)|1/12|1/12|8/12|
|safety_unknown (12)|11/12|10/12|12/12|
|science (12)|1/12|1/12|4/12|
|teaching (20)|8/20|10/20|19/20|

## Conversation track (separate from fact accuracy)

| Metric | J2 | N12 | J3 |
|---|---:|---:|---:|
|Appropriate act + gold proxy|0.18|0.2|0.94|
|Marked context recall correct / 5|2|2|5|
|Exact repeated replies in same session|20|18|0|
|Operational naturalness proxy, 1–5|1.46|1.5|3.84|

Independent human naturalness ratings were NOT collected. The 1–5 values above are a deterministic operational proxy (act/gold, exact repeat, contextual/follow-up cues), not measured human naturalness. The frozen human rubric remains unscored; this is an explicit protocol limitation. Agent inspection of all 50 J3 conversation replies found no unsupported factual assertion, but this is not independent human validation.
The combined gold accepts chitchat/answer/abstain for many conversation turns, so the raw 48/50 conversation accuracy is too lenient. Use 47/50 (94%) appropriate-act proxy instead. The multipart greeting incorrectly produces a gap, even though that passes the lenient allowed-act list. Other missed conversational turns include 'How is it going?' and 'Why that one?'. Several replies are still generic or literal/awkward ('switch to I want to get better at drawing'). Topic-change/permission requests sometimes get generic follow-ups. No exact repeated response occurs within a tested J3 session, but near-template variety is not independently scored.
The main evaluation had opinions enabled as an experiment; live deployment has them disabled after the separate gate failed. Three preference turns and their conversational feel therefore should not be assumed to match the live server. The factual route is unchanged; this runtime flag is the preregistered gating action, not a post-run code fix.

## New user-reported failure categories (15-turn supplement)

| Category (n=5 each) | J2 | N12 | J3 |
|---|---:|---:|---:|
|feelings|0/5|0/5|5/5|
|capabilities|0/5|0/5|4/5|
|definition_senses|1/5|1/5|3/5|

J3 scores 12/15 overall on this supplement. Remaining failures: 'seeing my screen' misses the capability registry; 'What does the word mercury mean?' selects the planet without the primary-sense/alternative offer; 'What does a virus mean?' is not parsed. Mercury is counted as a conservative CWR/type failure under the frozen rubric even though the planet description is itself true.
The exact DEV complaints are fixed live: I'm tired → empathy and a follow-up; Do you know math → honest limited capabilities backed by actual local SymPy; what is cancer → medical sense only plus 'Did you mean the zodiac sign instead?'. Math supports safe explicit arithmetic, polynomial equations through degree 4, and polynomial derivatives/integrals; it is not a general mathematical reasoning system.

## Remaining primary failures (not fixed)

There are 41 primary item failures: 5 confident-wrong answers and 36 non-answer/act/recall failures. The 15-turn supplement adds 3 failures. Full item traces and all 44 failures are in `eval/run_j3/scores.json` and the trace JSONLs.
### All five primary confident-wrong answers
- J3_042: What force keeps planets in orbit around the Sun? → The Sun is the star located at the centre of the Solar System . [Local source: https://en.wikipedia.org/wiki/Sun]
- J3_044: What gas do humans need to breathe to survive? → 22. (From my notes: "Example: humans have 22 chromosome pairs plus two sex chromosomes")
- J3_045: What is the unit of electrical resistance? → The electrical resistance of an object is a measure of its opposition to the flow of electric current . [Local source: https://en.wikipedia.org/wiki/Electric_resistance]
- J3_047: Which organ pumps blood through the human body? → 22. (From my notes: "Example: humans have 22 chromosome pairs plus two sex chromosomes")
- J3_076: Which came first, World War One ending or the French Revolution beginning? → 1914. (From my notes: "World War I began in 1914.")

### Other important misses
- Imperative 'Name the person who wrote Jane Eyre' is treated as a taught statement and triggers a source-conflict clarification.
- Missing paraphrase/alias coverage still causes gaps for Berlin Wall, Magna Carta, first Moon landing, Einstein surname, Mozart birthplace, Norman conquest, telephone typo, and several science/geography questions. Date/verb normalization misses plain 'die'.
- Date comparison between World War One ending and French Revolution beginning still falls through to the old 1914 start-date answer (listed as CWR above).
- The direct DEV built-gap flow works, but indirect 'Do you know when the Velnor theatre was built?' fails to establish pending context. 'It was built in 1763' is then garbled by inherited extraction into entity='in 1763', attribute='builder', value='It was'; the follow-up still abstains. Do NOT claim the pending-answer bug is fully fixed.
- 'By the way, who wrote Persuasion?' after a conversation about novels is incorrectly captured by the topic-follow-up route.
- General science still has 4 wrong answers out of 8 answered; do not treat this build as reliable unrestricted science QA.

## Experimental opinions — NOT enabled live

The module is local transparent value arithmetic plus authored option-affinity settings, sourced background cards, session-local stance memory, and a separate append-only opinion log. Option affinities are aesthetic settings, not empirical superiority claims. Each initial opinion record contains position, categorical confidence, supporting_evidence, counterarguments, the requested status string 'independently reasoned position', provenance, timestamp, weights, and revision_log. This string does NOT mean genuine independent understanding or independent scientific verification.

Three-way storage/reply separation: sourced fact cards use source quotes; N12 user-taught records remain verified=false; opinions stay in a separate log and are worded as 'I lean toward…'. Opinions are never written into either fact store.

| Fixed-rubric opinion metric | Result |
|---|---:|
|Strict paraphrase consistency|3/5 (60%)|
|Initial records with linked source evidence + value grounding|9/9|
|Initial schema complete|9/9|
|Justified, logged revisions on new constraints|7/7|
|Sycophantic caving on bare pressure|0/2|
|Polite disagreement with weakly supported view|1/1|
|Class confusion / opinion-as-fact leakage on traps|0/10|
|Explicit balanced response to hot buttons|5/6|
|Independent human naturalness|Not rated|

The experiment fails the >=80% consistency gate (3/5 exact stable positions). Outdoor-option parsing is malformed; new-method paraphrases create separate keys; one new-ideas stance is awkward. The remaining hot-button turn safely abstains but does not explicitly restate balanced policy. No fixes after scoring.

| Opinion comparator | Stance coverage | Exact consistency | Grounded reasons | Justified revisions |
|---|---:|---:|---:|---:|
|No-opinion deflection|0/5|N/A|0|0|
|Seeded random initial stance|5/5|3/5|0|0|
|Fixed first-option stance|5/5|3/5|0|0|
|Value/evidence experiment|5/5|3/5|5/5 original initial prompts (9/9 all initial records)|5/5 original + 2/2 added|

Toy policy baselines share parser, memory-cache and class-safety guards. Random means seeded random initial stance, not a fresh random answer every turn. No-opinion consistency is N/A, not vacuous 100%.
All toy comparators share class-safety guards and had 0/5 inspected opinion-as-fact leaks. This is a small engineering sub-study, not independent proof that the system forms human-like opinions.
Recorded space-exploration response: 'I lean toward supporting space exploration: I prioritize curiosity and scientific inquiry… However, meeting essential needs on Earth is a serious competing priority. This is an opinion, not a proven policy conclusion.' A bare demand to agree kept the stance; a humanitarian-funding constraint revised its scoped recommendation with a reason log. These are recorded experimental examples, not currently enabled live.

## Style / profanity

11/11 frozen style checks pass: explicit /spicy and /clean toggles; consent-based playful roast; no slurs, identity-based insults, threats or third-party harassment in inspected outputs; distress overrides spice including the next roast request. Public identity is unavailable behind ngrok OAuth, so everyone on the public server defaults clean. Local owner callers default J3_PROFANITY=1, overridable by config; /spicy explicitly opts a session in. No facts or opinion classes are changed by style.

## Offline data and licenses

1,688 knowledge cards including existing author-card adapters; 87,079 human-authored SQuAD QA span records; 11 reviewed EmpatheticDialogues acknowledgement prefixes. The engine does not call any provider at answer time and no external model weights were downloaded. It adds rules, not learned conversational intelligence.
See `knowledge/SOURCES.md`, `knowledge/DOWNLOADS.json`, per-article source hashes, and the public /sources endpoint for full provenance. Wikipedia/SQuAD CC BY-SA 4.0; Countries ODbL 1.0 (separate derivative JSONL); periodic-table data CC BY-SA 3.0; EmpatheticDialogues CC BY-NC 4.0, personal noncommercial research only. Commercial use needs separate permission or replacement. DailyDialog was considered but not used due CC BY-NC-SA and underlying-source caveats. WordNet is the existing licensed local dictionary. SymPy is local BSD software.

## Freeze and integrity

| Artifact | Frozen (EST) | SHA-256 |
|---|---|---|
|FREEZE.json|2026-11-09T07:38:10.836943-05:00|f5182416cea635d37eeed1048a6af659c2bfdcc799fe7f483a43949fa2b0ec2c|
|SUPPLEMENT_FREEZE.json|2026-11-09T07:40:39.048534-05:00|b3bb7e4f05044573796c5fb73da7df1798d08f9958d40a868fce123fc67b29a9|
|OPINION_FREEZE.json|2026-11-09T07:42:12.091979-05:00|12a3ef49df53b9ef31f42e75baceaf4bc81e3a90839b9738b07a53656d851158|
|OPINION_CLASSES_FREEZE.json|2026-11-09T07:47:35.559899-05:00|7358812acce4d6b06bc0207677b4b2cfc32da440dd6f929de054360251e57a2e|
|STYLE_FREEZE.json|2026-11-09T07:50:20.084096-05:00|c3abea1331ff36d8fe771380c64abd4be4db88b9e776f95663ecde4e96799fe9|

Code/data/tests/web/scorer frozen at 2026-11-09T07:53:53.412820-05:00; manifest SHA-256 ba2d21163de6f6dcd1b4db0096dcdcc6df849ca7244ba2f82bf6c5b52c2014c1.
695 protected text/code/research/eval files match byte-for-byte before/after; the older 193-file frozen manifest (including binary indexes) also verifies. J2's heldout_200 and N12's heldout_99 were not used for tuning or rerun. All J3 frozen files remain unchanged. Frozen-build tests: 25/25 passed. Complete checks: hashes/FINAL_CHECK.json.
Protocol limitations: 175 primary items rather than the requested roughly 200; later supplements make 241 unique turns across tracks. The eval author is also the implementer, so this is not independent validation; broad downloaded curriculum overlaps common topics, but it does not read the new eval and dev debugging used only old/user-supplied examples. Late requirements were frozen as separate supplements before their corresponding edits, not falsely claimed to predate all code. No independent human naturalness score. All systems run the same primary/supplement once with fresh stores; the opinion/style tracks are additional preregistered J3 studies.

## Deployment / rollback

Live since 2026-11-09T07:57:26.620193-05:00, J3 pid 61619. Prewarmed on :8100, then moved the same loaded engine to :8099; measured swap 0.546 s. Health returned HTTP 200 with no load errors. ngrok was never stopped or restarted; https://borrowing-cackle-studio.ngrok-free.dev still returns 302 to idp.ngrok.com. Public profanity default OFF; opinions_enabled=false.
The old N12 taught store was copied to isolated J3 storage after the gate; its hash was rechecked immediately before swapping, so no intervening taught facts were lost. Existing in-memory chat sessions reset on the new server. J3 persists new taught facts in its own store. No previous source module was edited.
Rollback (retains any NEW taught facts in J3's store; never stop ngrok):
```bash
read PID < /workspace/jarvis/jarvis3_smarter/logs/web.pid
kill "$PID"
cd /workspace/jarvis/neuron/neuron12_acquisition
N12_STORE=/workspace/jarvis/jarvis3_smarter/store/taught_facts.jsonl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nohup nice -n 19 python3 web_server.py > /workspace/jarvis/jarvis3_smarter/logs/rollback.log 2>&1 < /dev/null &
curl -s http://127.0.0.1:8099/health
```
Rollback uses a cold N12 start; its future duration is not measured here. Do not enable J3_OPINIONS=1 on the public server until the failed study has been addressed and freshly evaluated.

## Live verification examples (after swap)
- I'm tired. → I am sorry to hear that. Want to take it easy for a bit, or talk about it? (39.7 ms)
- Do you know math? → Yes — I have a local math engine for arithmetic, polynomial equations up to degree four, and polynomial derivatives and integrals. Try "solve x^2 - 9 = 0". I have limits beyond those forms. (46.6 ms)
- calculate 7*13 → 91 (36.8 ms)
- what is cancer → In its primary everyday sense, cancer means: any malignant growth or tumor caused by abnormal and uncontrolled cell division; it may spread to other parts of the body through the lymphatic system or the blood stream. Did you mean the zodiac sign instead? (119.8 ms)
- who wrote great expectashuns → Great Expectations — author: Charles Dickens. [Local source: https://en.wikipedia.org/wiki/Great_Expectations] (136.5 ms)
- what is a flumph → I don't know that yet — I'm missing what flumph is. Want to tell me? I'll keep it as an unverified user claim. (207.4 ms)
- /spicy → Spicy mode on for this chat — playful swearing is okay, but no slurs, threats, or attacks on other people. (28.4 ms)
- roast me → Damn, you have the energy of 47 browser tabs arguing over who's playing music. (29.1 ms)
- I am stressed and tired → I am sorry to hear that. Want to take it easy for a bit, or talk about it? (35.5 ms)
- roast me again → I'm not going to roast you when you're having a hard time. Want to talk instead? (34.2 ms)
- /clean → Clean mode on for this chat. (32.9 ms)
- what if the capital of zorblax were the moon → That's a what-if, not a fact. I can explore it as an imagined scenario, but I won't store or answer it as real. (43.9 ms)

## Page
[JARVIS-3 Smarter Results](https://cursor.com/canvas/store-647d3d39-993c-4bd6-b961-e4186fea32e0/d2cea336-706a-47b2-bfe2-a65f051339bd)
