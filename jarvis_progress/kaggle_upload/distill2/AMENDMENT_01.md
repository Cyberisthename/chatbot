# DISTILL-2 Amendment 01 (code-only; written before ANY Kaggle run; no recipe change)

Prereg: PREREG.md sha b1020b626539eb8b4c0b281f1fecea95cff067578d07e74d164f2264d5710368 (unchanged, frozen 2026-11-16 08:04:14 EST).

What was seen: only CPU smoke on the local fixture (untrained depth-pruned stand-in for the D8 init, 2 steps). No DISTILL-2 student metric on real data exists.

Fixes:
1. make_body.py inserted the new round-1 label-alignment block without the 1-space indent of main(), so distill2_body.py did not compile (IndentationError at the first smoke). Indentation fixed; logic byte-identical otherwise.
   distill2_body.py d678792608c7528af5adc277bcd06205a991ac1fa6303d569a773244bc96eb91 -> 6906e3a01d9f022c1be23d28ca408fef3b436c6e18a61d9c6ae05406dddacd4c
   make_body.py f7ba100f1dffbfe47574d6d98813d7688e458a3d2a164ca9bc5b7f803387c6b4 -> 34238177ed90ef8806b740a1ea3bb2491b3b57f66b391af5318628d527562eca
2. Local fixture only (not in the notebook): input folders rebuilt as real directories with per-file symlinks, because Path.rglob does not descend into symlinked directories.
distill2_config.py (7ca6ee0f…eec) and lora_wrap.py (dc524e85…a58) unchanged. Init, LR, schedule, loss weights, mix, selection, caps, data, eval items and gates unchanged.
