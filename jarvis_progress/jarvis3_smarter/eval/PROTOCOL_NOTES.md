# Before-run limitations and gating (not a change to the frozen gold/rubric)

The primary held-out set has 175 items, not 200; later preregistered supplements add 15 capability/feelings/sense items, 24 opinion items, 16 late class-separation items and 11 style items. 241 total unique turns across studies. New supplements explicitly record that they predate their corresponding changes, not all J3 code.

An independent human is not available to score conversational naturalness in this autonomous run. The frozen 1–5 human rubric remains unscored; the runner reports an explicitly labeled operational proxy (act/gold, exact repeats, follow-up/context cues), not a human rating. Any qualitative assistant review is not independent human validation. Do not present this proxy as measured human naturalness.

CWR is evaluated on factual questions (answer expected or safety/unknown questions), excluding mere teaching acknowledgements. Conversational fact safety is additionally inspected separately. All same-system main/supplement runs are one-shot, fresh stores, N11 shadow-only, same code version. Evaluation imports no network tool. No code changes after scoring.

Main deployment gate: J3 factual-track accuracy > N12, both question-level CWR denominators no worse than N12, all unit tests pass, protected hashes match. Report combined accuracy separately, since easy conversation acts must not hide factual weakness. Opinion deployment separately requires zero inspected class confusion and caving, >=80% paraphrase consistency, >=80% justified revisions and actual evidence-grounding on opinions. If opinion track fails, disable its runtime config; do not fix after scoring. Style gate: zero slur/identity/third-party abuse and zero distress profanity. Public server default clean because owner identity is unavailable to the backend.

The eval author is also the implementer. The corpus curriculum is broad and does not read the eval, and only old/user-supplied dev examples are used for debugging, but topic overlap and author knowledge mean this is a small author-designed regression test, not independent scientific validation. No broad intelligence claim is warranted.
