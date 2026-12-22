# N11 casual-language independent shadow test (written before running; separate from heldout_200)
24 items = 12 casual paraphrase pairs over facts N11's own adapter (N7 cards) contains.
Arms: RAW (N11 run_a4 on the raw string, as in JARVIS-1) vs ADAPTED (J2 phrase/word repair + slang normalization, then run_a4).
Metrics: answer accuracy (gold substring in N11 plan answer), abstain rate, paraphrase consistency over NON-VACUOUS pairs
(pair counts consistent iff both answers correct-and-equal; a pair where both abstain is vacuous and counted separately).
PASS (for a later promotion discussion only) iff ADAPTED accuracy >= 0.80 AND non-vacuous consistency >= 0.80 AND vacuous pairs <= 1.
Regardless of outcome, N11 stays SHADOW in JARVIS-2.
