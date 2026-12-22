# JARVIS-4 understanding layer

Jarvis4 subclasses frozen Jarvis3. No earlier code/data/eval is edited.

`j4/understanding.py`: normalize informal spellings first; public decision contract: intent, target slot, expected type, needed content/event, verification decisions.
`j4/core.py`: exactly one primary handler, type/slot/evidence verifier, then a guarded J3 fallback. Valid math never reaches a gap fallback. Context and typed pending user-teaching are explicit. Facts/user beliefs/opinions stay separate.
`j4/tutor.py`: safe arithmetic via inherited AST→SymPy; bounded word-problem formulas and authored sourced explanations. Graded assignment completion is declined, practice invited.
`j4/opinions.py`: canonical topic ontology, stable option IDs and stance cache, explicit value weights and authored affinities, separate append-only records, scoped revisions with reasons. Experimental, not cognition.
`j4/library.py`: read-only SQLite FTS5/BM25. Generic retrieved chunks cannot answer until explicit relation extraction and the common verifier pass. No answer-time network.
`web_server.py`: public clean default, /spicy opt-in, no-store headers, visible version/build/variant, X-Jarvis-Build, sessionStorage-backed sid, /health, /sources, /api/chat decision trace. Prewarm :8100 then SIGUSR1 rebinds preloaded engine to :8099. Never touches ngrok.

Eval preregistered before implementation/ingestion. Main 250, opinion40, late normalization10. One final run per variant; no fixes after final runs. Full parent-specified gates, live HTTP post-deploy regression and automatic rollback are recorded in deployment logs.
