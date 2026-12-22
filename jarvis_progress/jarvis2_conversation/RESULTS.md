# JARVIS-2: Natural Conversation — results (Nov 6, 2026, ~2:35 PM EST)

## Verdict
JARVIS-2 is live at http://127.0.0.1:8099. It replaced the JARVIS-1 web process on the same port; the chat was down for about 9 s during the restart.
- On the fresh 200-item held-out set, which was frozen before any fixes and run once, it scored **186/200 (0.93)**.
- It made **4 confident-wrong answers**, 3.0% of the 134 it answered.
- It now carries pronouns across turns, fixes typos in titles and names, refuses to answer reversed relations, answers history questions from 79 verified cards (each with a quoted source), and learns facts the user teaches it.
- It is still a narrow, rule-based system. It does not understand in any general sense. NEURON-11 remains **shadow only** and failed its new independent casual-language test.

## Held-out 200 (`eval/heldout_200.jsonl`, sha256 `3fbf4c301dec8fcf1751eb17be1bf71c9ec0e5abad4ca80661827816d50f430c`)
The set was written and hashed at 2:21 PM EST, before any JARVIS-2 code existed. The code was hash-frozen (`eval/code_freeze_before_heldout.sha256`), then the set was run once (`eval/run_heldout200/`). No fixes were made after seeing its item-level failures.
| Metric | Value |
|---|---|
| Accuracy | **0.930** (186/200) |
| Coverage (answer rate) | 0.670 (134 answered; 48 abstain, 5 learn, 3 clarify, 10 chit-chat) |
| Confident-wrong | **4** (0.030 of answered, 0.020 of all) |
| Entity-reference accuracy | **0.933** (28/30) |
| Paraphrase consistency | **0.875** (7/8 non-vacuous groups; 0 vacuous) |
| Typo items | 0.882 (15/17) |
| Reversed-relation traps | **1.000** (9/9 abstained) |
| History items | 0.914 (85/93) |
| Teach acknowledgements / recall (incl. cross-session) | 1.000 / 1.000 (5 records written) |
| Hedged/hypothetical "facts" saved | 0 (no_learn respected 3/3) |
| Latency | mean 69.5 ms, p50 40.2, p95 209.4, max 400.9; without N11 shadow: mean 39.1, p95 177.0 |
| Exceptions | 0 |

### Confident-wrong answers (all 4)
1. "who was the george washington of south america" answered with George Washington's card instead of Bolivar's. The alias matcher matched the "george washington" mention.
2. "wat about the declaration of independance" (after a "when…" question) answered "Thomas Jefferson". It reused the who-wrote template instead of "when".
3. "when was the mv starlight wren sunk" answered "2147", which is the launch year. The BM25 support check accepted a different verb.
4. "my name is Rafa" was stored as "Raf", so "whats my name" answered "Raf". The JARVIS-1 word-level typo repair changed a name it didn't know.

### Other misses (abstained or clarified where an answer was expected)
- "great expectashuns" was not repaired.
- "waterloo was what year again" wasn't detected as a question.
- "where did he show up in 1517"
- "how old was alfred the great when he became king"
- "into how many parts is gaul divided"
- "who was confucius" (the Confucius card holds an era, not a description)
- "when did the normans invade england"
- "what else did he invent"
- "hey whats up" and "u know any history" were not recognised as small talk.

## What changed vs JARVIS-1
JARVIS-1's own 30-item held-out was 27/30 with 1 confident-wrong answer. Under JARVIS-2 it is 30/30 with 0, but its three failures were explicit development targets, so this is a dev result, not held-out evidence. JARVIS-1's 100-item set scores 99/100 under JARVIS-2; the one miss is only a label change, since "remember that…" now returns act "learn".
- **Entity focus.** Every answered turn now sets the person focus, whichever path answered (N4, BM25, N8, history), using known author and history-person names. JARVIS-2 resolves he/she/him/his/her, they/them/their for groups (e.g. the Bolsheviks), and it/there/that for history events. It also handles "did she write anything else", "what other books did he write", "did he also write X?" and "are those by the same person". This fixes the "war and peace → what else did he write" miss.
- **Typos.** A phrase-level repair matches 2–6-word windows against licensed local phrases only: titles, author names, history aliases and learned subjects. Their words are also added to the word lexicon. This fixes "moby dik → moby dick", plus "huck finn" and "alice in wonderland" aliases. It never invents a word that isn't stored locally.
- **Direction guard.**
  - "capital/ceo/inventor of X", where X is only stored as the *value*, now gets an abstain that names the stored direction ("Poseidonis is the capital of Atlantis"). That was JARVIS-1's confident-wrong case.
  - The same check runs on N4/BM25 answers.
  - History cards are typed (subject, relation, value). Inverse relations (son↔father, tutor↔pupil, led) abstain unless they are stored.
  - Learned facts are guarded the same way.
- **Natural replies.** Unknown answers now invite the user to teach. Lowercase-title artifacts ("Crime And Punishment") and stiff templates were cleaned up, and history answers quote their source in one line.
- **Learning.** See below.
- **History.** See below.

## Learning (user_taught store)
- Store: `knowledge/learned_facts.jsonl`, or the path in `J2_LEARNED`. Each record has `provenance:"user_taught"`, `verified:false`, a timestamp, the session, the subject, the value, the statement, and the triggering question. Nothing goes into the NEURON folders or `chat_rag/knowledge/uploaded_facts.jsonl`.
- Triggers:
  - An explicit "remember that X is Y".
  - A declarative turn right after JARVIS abstained on a question, such as "it fell in 1989", "X invented it" or "X did it".
- Never saved: questions, acks, jokes, hypotheticals, and hedged answers ("i think", "probably", "maybe", "what if", "lol"). JARVIS replies that it won't save a guess.
- Recall is labelled "You told me … (That's from you — I haven't checked it against a source.)" and works across sessions and restarts (unit tested).
- Hook for later work: readers can consume the JSONL as is. Nothing is auto-promoted to verified knowledge.
- The live store currently holds one record from the live demo: "the berlin wall fell in 1989".

## History import
- **79 verified cards** in `knowledge/history_cards.jsonl`, built by `knowledge/build_history_cards.py`. A card is kept only if its regex matches the source text on this computer, and the matched sentence is stored as its quote. 80 were attempted; 1 was dropped because its quote didn't match.
  - 58 from H. G. Wells, *A Short History of the World* (1922, PG #35461, downloaded and kept in `knowledge/sources/`)
  - 16 from Charles Dickens, *A Child's History of England* (PG #699, downloaded)
  - 3 from the U.S. Constitution, 1 from Caesar's *De Bello Gallico* and 1 from Thucydides, all from the existing local history pack
- The existing 13-book history pack (31,344 chunks in the BM25 index) is now usable through a **careful extractive path**. It only answers "who was X / tell me about X" with an appositive sentence ("X was a/the …") quoted from the pack. It did not fire on the held-out set, because pack sentences rarely define people that way, so the pack mostly still abstains.
- Coverage is a small sample of history, not complete. Anything outside the cards gets an abstain plus an offer to learn.

## Modules: live vs shadow
| Module | Status |
|---|---|
| N8 callosum (wrapping N7 HSR) | Live: 34 held-out decisions + 5 targeted author requests |
| N7 HSR | Live, inside N8 and as a fallback (2 direct decisions) |
| N4 E-auto | Live: cross-check on fact turns; 1 decision |
| BM25 + reason_sort | Live (4 decisions); book-pack hits rejected 6 times |
| J2 history cards / learned store / direction guard | Live (78 / 13 / 9 decisions); JARVIS-2 code, not NEURON modules |
| **N11** | **Shadow only.** 200/200 runs, 0 errors, `used_for_decision=0`, act agreement 0.36. It now receives JARVIS-2's normalized, reference-resolved text (casual-language adapter). |

## N11 independent casual-language test (`tests/n11_casual/`, separate from the 200)
- 24 items in 12 paraphrase pairs. The criteria were written before the run (`CRITERIA.md`), and it was run once.
- RAW input: accuracy 0.458, consistency 0.10, 2 vacuous pairs.
- With the JARVIS-2 adapter: accuracy **0.667**, consistency **0.455**, 1 vacuous pair.
- Pass needed accuracy ≥0.80 and consistency ≥0.80, so it **FAILS**.
- N11 still abstains on terse forms like "france capital?" and "helixwind ceo?", and on "ww1". It is not promoted; promotion needs a later ask and a new test.

## Integrity
- Before and after hashes of N4, N7, N8 and N11 (including PREREG, RESULTS, gold and run artifacts), `chat_rag/knowledge` (including `uploaded_facts.jsonl` and the BM25 pickle), and the JARVIS-1 code and eval sets: `hashes/before.sha256` and `hashes/after.sha256`. Both are 193 files and identical; the manifest sha256 is `6a9c253cdcf40c3800af5bf7e380089522c905db114d947c5a04c7bb78dd8194`.
- No edits to `chat_rag/`, the NEURON folders or the JARVIS-1 code. JARVIS-2 imports JARVIS-1 and subclasses it.
- No QPU use and no external models.
- To roll back: `kill` the JARVIS-2 web PID, then run `cd /workspace/jarvis/jarvis1_integration && nice -n 19 python3 web_server.py`.

## Run it
```
cd /workspace/jarvis/jarvis2_conversation
nice -n 19 python3 web_server.py          # http://127.0.0.1:8099 (currently running)
nice -n 19 python3 chat.py                # CLI; /debug /trace /new /quit
nice -n 19 python3 chat.py --script "who wrote moby dik" "what else did he write"
nice -n 19 python3 -m unittest tests/test_j2.py          # 6 tests (learning persistence, hedge, reversed, N11 crash, history source)
QFILE=eval/heldout_200.jsonl nice -n 19 python3 eval/run_eval.py <outdir>
nice -n 19 python3 tests/n11_casual/run.py
python3 knowledge/build_history_cards.py  # rebuild verified history cards
```

## Hashes
- heldout_200.jsonl `3fbf4c30…f430c`
- code freeze manifest `9cbeeeaa…ae193`
- history_cards.jsonl `a3206b75…586c`
- pg35461 `d927d3c5…6529`
- pg699 `cee186a5…589c`
- N11 casual items `704a2e6a…62b4`
- frozen-file manifest `6a9c253c…8194` (unchanged)
