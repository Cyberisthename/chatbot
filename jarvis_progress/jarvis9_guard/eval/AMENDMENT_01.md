# Amendment 01 — harness bug fix, written BEFORE the C9 run (before any voice draft on an eval item was generated)
Run A (voice off) completed 09:07 AM EST. The first default-off regression attempt then showed J5 regression_http and J4 behaviour aborting on their
first assertion: the HTTP header X-Jarvis-Build came from the imported JARVIS-8 module's BUILD while /health reported the JARVIS-9 BUILD.
Fix: web_server9.py sets j8.BUILD = BUILD so header and /health agree. No guard, eligibility, budget, prompt, rubric, item or metric changed.
Run A is NOT re-run (the header does not affect replies, acts or latency); the regression suites are re-run after the fix.
The first raw_http attempt also failed (worker timeouts) while the box load average was ~28 on 8 cores from other jobs; that attempt is reported as-is.
