# NEURON-3 Results (run finished 2026-11-05 17:28 ET)
Frozen hashes were checked after the run and match HASHES_AT_PREREG.txt. The full results in results/ (written 17:28) replaced the 16:14 smoke files from seed 0.
n = 1171 test questions, 20 seeds, 620 fact clusters (design asked for at least 600). Per kind: 200 each, except distractor 179 and latest 192, because those pools are small.
Storage check: 140 rows, all with native>0, pad>=0 and native+pad=capped.

| system | correct | confident-wrong (95% CI) | approp. abstain | multi-hop | utility (CI) | storage overhead vs exact |
|---|---|---|---|---|---|---|
| exact search | .432 | .243 (.203–.281) | .297 | .375 | -.05 | 0 |
| RAG | .372 | .124 (.095–.153) | .655 | .045 | +.12 | +10.5x |
| A graph | .639 | .239 (.195–.285) | .500 | .935 | +.16 | +10% |
| B shuffled | .497 | .375 | .165 | .955 | -.25 | +13% |
| C wrong labels | .506 | .297 | .295 | .950 | -.09 | +11% |
| D weighted | .763 | .017 | .978 | .935 | +.73 | +10% |
| E boundary | .924 | .005 (.002–.010) | .985 | .965 | +.91 | +10% |

Holm-corrected false-recall tests:
- A vs exact: -0.003, p=0.91, so no difference.
- A vs B: -0.136, p=0.0003.
- A vs C: -0.058, p=0.0003.
- D vs A: -0.222, p=0.0003.
- E vs A: -0.234, p=0.0003.
- A vs RAG: +0.115 worse, p=0.0003.

Probe macro-F1:
- E .90, D .78, A .58, C .22, B .03.
- E minus A is +0.32 (CI .31–.34).

Verdicts:
- H1 (A beats exact on false recall) is NOT SUPPORTED. It did not replicate.
- H2 (structure matters) and H3 (labels matter) are SUPPORTED.
- H4: D is better than A.
- H5 (boundaries) is SUPPORTED.

Caveats:
- The probe gold labels come from the same metadata E's typer uses, so E's probe win is partly by construction.
- Facts were auto-extracted.
- Exact search got cue boosts before the lock (see Amendment 1).
- E's and D's false-recall wins come mainly from abstaining on conflict and uncertain questions.
