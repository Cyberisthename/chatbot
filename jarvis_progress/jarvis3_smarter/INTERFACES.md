# JARVIS-3 architecture / interfaces

Jarvis3 subclasses JarvisN12, which subclasses Jarvis2/Jarvis1. All previous modules, corpora and frozen research/eval files are imported read-only and hash-checked.

## Routing
1. Session-local /clean and /spicy controls; consensual roast guard. Public server passes profanity=False.
2. Hypothetical/uncertain/joke-not-fact guard, before any retrieval or learning.
3. Explicit stored-history questions; raw pending answers, including irregular passive verbs such as built.
4. Three-way epistemic separation; factual teaching stays with N12 provenance=user_taught, verified=false and correction history. No norm/opinion promoted to knowledge.
5. Experimental opinion module (separate runtime gate), session dialogue acts, self-capability registry, and safe local AST/SymPy math.
6. Taught recall; typed/event-specific sourced cards; dictionary single-sense policy; highly conservative human QA span retrieval.
7. Existing N8/N7/N4/J2 fallback, with type/event/correction vetoes. A fallback cannot silently turn a launch date into a sinking date. Missing evidence produces an abstention, not an invented answer.

The fact bank has independent license-family JSONLs and quote/source/card ids. All 87k+ human QA spans are from downloaded SQuAD training data, not an answer-time API. The dialogue bank retains only 11 reviewed generic acknowledgement prefixes from EmpatheticDialogues; every follow-up is hand-written policy using literal session context. This is symbolic/rule/retrieval software, not a newly trained language model.

## Storage classes
- SOURCED: offline source cards (source, support quote, license, provenance=sourced); no claim of independent verification.
- USER-TAUGHT: N12 JSONL append-only snapshots with verified=false and history. J3 live store is an isolated copy of N12's store, not an overwrite.
- OPINIONS: separate opinion JSONL audit log plus session-local stable memory. Position/confidence/evidence/value weights/counterarguments/schema status/timestamp/revisions are never written to sourced fact cards or N12's taught store. Status "independently reasoned position" is the requested label for transparent arithmetic and rules, not a claim of genuine independent cognition.

## Server
`web_server.py --prewarm` loads on localhost:8100 without touching :8099 or ngrok. SIGUSR1 closes only its own listener and rebinds the same loaded engine on :8099. /health names the version, readiness, experiment flag and clean public default. /sources returns license/attribution documentation. HTML displays untrusted user/model content using textContent, not innerHTML.

The server cannot distinguish OAuth visitor identities; all visitors default clean. Explicit /spicy applies only to that session. Local Jarvis3 callers default to the owner-style setting (J3_PROFANITY=1), overridable by config.
