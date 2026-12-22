# JARVIS-1: Conversational Integration — results (Nov 6, 2026, ~2:00 PM EST)

## Verdict
**You can now chat with JARVIS-1 in a CLI or a separate local web page.** In live turns, NEURON-8 passes messages between NEURON-7's reasoner (its byte-identical HSR copy, plus a direct N7 fallback) and the memory store. NEURON-4 cross-checks facts and answers some open questions on its own. NEURON-11 runs in shadow on every turn but never makes the decision.
**First milestone: met within the limits of local knowledge.** In the traced session below, JARVIS-1 fixes typos, answers a casual question, uses context for "he", "what about X" and "both of those", and runs the N7 composition through N8 to answer correctly that the two books have different authors. It also says "I don't know" instead of making things up.
**It is not a general assistant.** Real answers are limited to the stored cards (~70 invented and book facts, 16 project notes, ~400 dictionary cards), WordNet and arithmetic. General science questions like "why is the sky blue" get an honest "I don't know." Most of the conversational behavior comes from JARVIS-1's own rule-based layer (typo repair, references, small talk, the NL→slot matcher), not from a NEURON module.

## Run it
```
cd /workspace/jarvis/jarvis1_integration
nice -n 19 python3 chat.py                 # interactive; /debug shows module diagnostics, /trace the last full trace, /new, /quit
nice -n 19 python3 chat.py --debug --script "who rote dracula lol" "what about frankenstien" "did the same person write both of those?"
nice -n 19 python3 web_server.py           # separate web launcher at http://127.0.0.1:8099 (chat_rag/web untouched)
nice -n 19 python3 -m unittest tests/test_integration.py      # 7 integration + fault-injection tests
QFILE=questions.jsonl nice -n 19 python3 eval/run_eval.py run_final   # 100-item eval
QFILE=heldout.jsonl  nice -n 19 python3 eval/run_eval.py run_heldout  # 30-item held-out set
nice -n 19 python3 eval/module_checks.py   # independent N4/N7/N8 checks against their frozen results
```
Startup takes about 4 s. Session logs (one JSON line per turn with every module call) go to `logs/sessions/<session>.jsonl`. Production `chat_rag/chat.py` and its CAD default were not changed.

## What is genuinely connected (evidence from traces)
| Module | Live? | Evidence |
|---|---|---|
| N8 callosum | **Yes, makes the decision** | Called on 36/100 eval turns via `neuron8_callosum/system.py:answer('callosum',q,A,B)`. On 8 turns it sent targeted evidence packets from behind the bus, and on 3 more it handled `Bus.control+fetch({author})` requests. It moved 826 bytes per call on average; dumping the hidden store would take ~271 KB. Example: for S05_t8, HSR proposed `needs:{author:"Charles Dickens", exclude_slot:"author of great expectations"}`, the boundary forwarded it, retrieval sent 1 packet (`author of a tale of two cities`), and HSR then answered via the author bridge. |
| N7 HSR | **Yes** | Runs inside every N8 call (`n7_hsr_frozen.py` == `neuron7_compositional/system.py`, sha256 d0e48b03…). It was also called directly as a fallback 6 times (e.g. the "different authors" decision). Its reasoning covers task types including difference, compare, same-author, other-work and direct. |
| N4 memory (E-auto) | **Yes, as a cross-check and secondary answerer** | Called on 62/100 turns via `shadow_eauto.ShadowEAuto.answer` → `run_neuron4` Graph E. It made the decision on 7 turns (e.g. "how did the tutor pilot go" → NOT SUPPORTED) and recorded agree/disagree on N8 answers. Its loose answers are filtered by entity/attribute/answer-type guards. |
| BM25 + reason_sort (production retrieval) | Yes | 32 turns; decided 7. Hits from the book packs are never presented as answers. |
| WordNet | Yes | 12 turns (definitions, including a second sense when one exists). |
| N11 understanding | **Shadow only** | Ran on 100/100 turns with 0 errors, and `used_for_decision=0`. It agreed with the live act on only 31/82 knowledge turns, and its answer contained the gold on only 7/55 answered gold items, because it mostly abstains on casual phrasing. The NEURON-11 INCONCLUSIVE verdict holds; do not promote it. |
| Mocked | **Nothing is mocked.** Small talk and jokes are a fixed local list, arithmetic is a local `ast` evaluator, and both are labeled as such in the traces. |

Fault injection (`tests/test_integration.py`, all 7 pass):
- If N8 raises, N7 answers.
- If both N8 and N7 raise, memory/BM25 answer.
- If N11 crashes, the chat still answers.
- unknown, conflict and uncertain stay distinct.

## Live multi-turn trace (eval session S01, real output)
```
YOU: yo jarvis who rote dracula lol
JARVIS: Dracula was written by Bram Stoker.        [N8.callosum(N7.hsr); N4 agrees; 46 ms]
YOU: wait what else did he write                    [he -> Bram Stoker]
JARVIS: Dracula is the only Bram Stoker work in my notes — I don't have anything else by them.
        [N8 Bus.control HSR->retrieval {author:"Bram Stoker"}; fetch returned 0 facts]
YOU: ok what about frankenstien                     [typo fix; reuse template "who wrote {X}?"]
JARVIS: Frankenstein was written by Mary Shelley.
YOU: did the same person write both of those?       ["both of those" -> Dracula, Frankenstein]
JARVIS: No — different authors. Dracula is by Bram Stoker, while Frankenstein is by Mary Shelley.
        [N8 sent 2 evidence packets: author of dracula, author of frankenstein; HSR: "different authors" (status=false, not unknown)]
YOU: why?
JARVIS: For "did the same person write both of those?" I used N7.hsr(compose:different authors). Evidence: 'author of dracula' = Bram Stoker from uploaded_facts.jsonl:25 | 'author of frankenstein' = Mary Shelley from uploaded_facts.jsonl:26
```
Other traces from `eval/run_final/traces.jsonl`:
- "whats the difference between the hybrid and generation accuracy in chat_rag" → "The difference is 0.6 (0.900 vs 0.300)." The reasoner's view held hybrid, and N8 fetched the missing `generation accuracy` slot (1 packet).
- "who wrote hamlet" → "what else did he write" → "Besides that, William Shakespeare wrote The Complete Works…" Asked in between, "when was he born" → "I don't know that one…": BM25 proposed "Hamlet", and the answer-type check rejected it.
- "what was the shadow probe kappa" → "My sources disagree on that, so I won't pick one." (0.42 vs 0.91; status conflict). In shadow, N11 instead asked which probe was meant.

## 100-question eval (`eval/questions.jsonl`, sha256 14ace776…)
14 sessions mixing silly questions, jokes, science/definitions, misspellings, follow-ups, ambiguity, missing info, multi-hop and nonsense. Gold answers come from the local cards or WordNet; chit-chat items only specify which acts are acceptable.

| Run | Accuracy | Answered | Confident-wrong | Notes |
|---|---:|---:|---:|---|
| dev run 1 (first build) | 83/100 | 53 | **3** (5.7% of answered) | before fixing bugs it exposed |
| **final (`run_final`)** | **100/100** | 60 | **0** | **after 3 rounds of fixes driven by this same set, so the score is optimistic** |
| **held-out (`run_heldout`, 30 items, written and hashed before the fixes, code frozen before running)** | **27/30 = 0.90** | 19 | **1** (5.3% of answered) | the more honest generalization number |

Final run details:
- Acts: answer 60, abstain 21, chitchat 13, clarify 6.
- Exceptions: 0. Crashes: 0.
- Latency: mean 68 ms, p50 41 ms, p95 183 ms, max 272 ms. Without the N11 shadow: mean 38 ms, p95 150 ms.
- Typo repair on 25 turns; reference resolution on 11 turns.

Held-out failures (left unfixed so the score stays honest):
1. **Confident-wrong:** "what's the capital of poseidonis" → "Atlantis". BM25 matched the reversed relation.
2. "what else did he write" after "whos the guy that wrote war and peace": asked who "he" was. "the guy that wrote" was not picked up as a referent, because that answer went through a path that doesn't set the person focus.
3. "who wrote moby dik": answered "I don't know". The typo was not repaired.

## Known limitations
- Knowledge is narrow: local cards, the book packs and WordNet only. No external models and no web access.
- The NL→structured-query step is JARVIS-1's own rule-based slot matcher. N7 and N8 can only reason over what that matcher produces, so unusual phrasings fall back to N4/BM25 or "I don't know".
- The 100% figure is after tuning on that set. Expect roughly 90% and a few percent confident-wrong on new phrasings (held-out: 0.90, 1 confident-wrong in 19 answers).
- N4 E-auto maps questions loosely. Without JARVIS-1's guards it would give wrong answers (e.g. "ceo of zorblax" → Quendara in a dev run).
- In the N8 working view (top-2 cards) the needed slot is often already present, so the bus usually moves only control packets. Targeted evidence packets appeared on 8/100 turns, plus 3 author requests.
- N11 in shadow mostly abstains on casual language (7/55 gold answers) and sometimes carries stale context from earlier turns. It is not ready for production decisions.
- Jokes and small talk come from a fixed list. Responses are templated and sometimes awkward, e.g. a lowercase "a tale of two cities".

## Integrity
- No changes to N4/N7/N8/N11, neuron/reason or chat_rag: all 266 hashed files are identical (`hashes/before.sha256` == `hashes/after.sha256`, sha256 of the list f85b0b09…). This includes PREREG/RESULTS/frozen manifests: N11 PREREG bf214707…, N7 system.py d0e48b03…, N8 system.py 5bcdef0b…, N4 run_neuron4.py 9994ec57…, chat_rag/chat.py 131b88a8….
- Code hashes before the held-out run are in `eval/code_freeze_before_heldout.sha256`.
- No QPU or IBM jobs, no paid LLM or teacher model, no training.

## Files
- `INTEGRATION_MAP.md`
- `jarvis1/` (state, modules, frontend, orchestrator)
- `chat.py`, `web_server.py`, `tests/test_integration.py`
- `eval/questions.jsonl`, `eval/heldout.jsonl`, `eval/run_eval.py`, `eval/module_checks.py`
- `eval/run_final/{scores.json,traces.jsonl}`, `eval/run_heldout/…`, `eval/run_dev1/…` (pre-fix), `eval/module_checks.json`
- `logs/sessions/`
