# JARVIS-1 integration map (from the real code, audited 2026-11-06)

All NEURON code is imported read-only. 266 files under neuron4, neuron7_compositional, neuron8_callosum, neuron11_understanding, neuron/reason and chat_rag were hashed before and after the work: `hashes/before.sha256` == `hashes/after.sha256`.

## Real entry points

| Module | File:function (actual) | Input | Output | Status |
|---|---|---|---|---|
| Production chat (unchanged) | `chat_rag/chat.py:main`, `answer_modes.py:answer_one_mode(model,tok,retriever,question,mode=…)` | NL string + loaded medium_v3 LM | dict `display/extractive/generation` | Untouched. Still the production default (pack-routed BM25 + CAD hybrid). |
| Retrieval | `chat_rag/pack_router.py:RoutedRetriever.search(query,k)` → `PackMemory` BM25 over `knowledge/bm25_packs_plus_uploads.pkl` | NL query | list of hits `{id,source,text,score,routed_pack}` | Callable. Used live. |
| Evidence audit | `chat_rag/reason_sort.py:reason_answer(question,hits)` | question + hits | `{answer,decision∈answer/dictionary/weak/uncertain/conflict,support,trace}` | Callable. Used live. |
| Dictionary | `chat_rag/dictionary_lookup.py:lookup(word,max_senses)` | lemma | WordNet sense dicts | Callable. Used live. |
| **NEURON-4** memory | `neuron4/run_neuron4.py:Graph('E',…).answer(q_view)` reached through the existing adapter `chat_rag/shadow_eauto.py:ShadowEAuto.from_knowledge().answer(question)` | NL question (mapped to entity/attr by token overlap) | `{answer|None, confidence, reason, mapped{entity,attr,map_score}}` | Callable. Frozen. Only E-auto mode; facts come from uploaded_facts + jarvis_notes rendered as tables. |
| **NEURON-7** HSR | `neuron7_compositional/system.py:HSRArm.answer(q)`; corpus via `extract(cards)` + `Corpus(cards,facts)` | **structured** dict `{text, task∈direct/compare_higher/compare_lower/difference/yes_no_greater/same_author_both/other_work/count_above/…, slot | slot_a,slot_b,label_a,label_b | work | work_a,work_b}` | `{answer|None, confidence, decision, deps[fact ids], counterfactuals, n_hypotheses}` | Callable. Frozen. Does **not** parse NL: without `task/slot` it mostly returns "no viable hypothesis". JARVIS-1 builds the corpus through the existing read-only wrapper `neuron11_understanding/adapters/n7_hsr.py:N7HSRAdapter` (885 facts = N7 `extract()` + N11 premise enrichment). |
| **NEURON-8** callosum | `neuron8_callosum/system.py:answer(arm,q,A,B)` with `arm='callosum'`; helpers `fetch(B,request)`, `Bus.control/send` | structured N7-style query + fact partitions A (visible to reasoner) and B (behind the bus) | `(result, messages[control/evidence], n_evidence, n_control)`; ≤4 evidence packets, ≤6 control packets | Callable. Frozen. Its reasoner is `n7_hsr_frozen.py`, which is **byte-identical** to N7 `system.py` (sha256 d0e48b03…). Loaded via importlib as `n8_system` because both folders have a `system.py`. |
| **NEURON-11** understanding | `neuron11_understanding/engine/pipeline.py:run_a4(raw, context_turns, adapter, gazetteer, card_index)` | NL utterance + prior turns | `{sm, validator, packet, reasoner, plan{act,answer,clarify_target}}` | Callable. Frozen. Official verdict INCONCLUSIVE / NOT SUPPORTED → **shadow only** in JARVIS-1. |
| neuron/reason | `neuron/reason/system.py` | — | — | Audited; not wired (the live evidence audit in chat_rag/reason_sort.py is the callable version). |

Existing tests found: `chat_rag/test_reason_sort.py` (unittest), `neuron/reason/test_system.py`. The NEURON experiments are validated by their `run_*.py` scored runs (not re-run, since they write frozen artifacts). `eval/module_checks.py` re-calls N7/N8/N4 read-only on their own data: N7 HSR 31/31 = frozen 1.0; N8 callosum 31/31 identical answers + message counts vs frozen `predictions.json`; N4 E-auto 6/6 probe answers/abstentions as expected.

## How JARVIS-1 connects them (`jarvis1/`)

```
user text
  └─ frontend.py  normalize + typo repair (card vocab + WordNet + slang), reference resolution
                  (he/she/it/that, "what about X", "both of those", bare "when?"), small talk, arithmetic
  └─ orchestrator.py Jarvis.chat()
       ├─ structured ask? (slot matcher over the 885 N7 facts)
       │     ├─ N8.callosum: A = facts of the top-2 cards N7's Corpus.retrieve picks; B = rest (883 facts)
       │     │     HSR proposes → boundary challenges → N8 fetches ONLY the requested slots / author bridge
       │     ├─ N7.hsr full-corpus fallback (if N8 errors or abstains without a veto)
       │     └─ N4.memory cross-check (agree/disagree recorded in provenance)
       ├─ "what did X write" → N8 Bus.control + fetch({author}) + Bus.send (targeted request)
       ├─ definition → WordNet (lists a second sense when there is one)
       ├─ open question → N4.memory (entity/attr/type guarded) + BM25 curated cards → reason_sort;
       │                  book-pack hits are never presented as answers
       └─ nothing supports it → "I don't know" (status unknown)
  └─ N11.shadow run_a4 on every turn AFTER the live answer is fixed; logged, compared, never used
```

Shared state (`jarvis1/state.py`): `ConversationState{session_id, turns[], focus{work,person,place,it,template,works_recent,last_question}, user_facts}`; each `Turn` holds `corrections, resolved, intent, query, calls[ModuleCall{module,function,request,response,latency_ms,ok,error}], answer, status, decided_by, provenance[], shadow_n11{}`.
Status keeps **known / unknown / false / conflict / uncertain** apart (e.g. "different authors" = false; Kappa 0.42 vs 0.91 = conflict; "~0.55 (approx, unverified)" = uncertain; not in memory = unknown).

## Glue that is JARVIS-1's own code (not a NEURON system)
Typo repair, reference resolution, small talk/joke list, arithmetic, the NL→slot matcher that builds N7/N8 structured queries, answer-type checks, response templates. This glue is where most conversational ability comes from; the NEURON modules do the retrieval/reasoning/communication after it.
