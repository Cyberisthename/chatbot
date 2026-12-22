# Amendment 01 — harness bug fix, before any eval turn or voice draft
worker10.py crashed at load: JarvisTransformer.forward returns a tuple, so the identity probe now takes [0] (logits). No guard, budget,
prompt, item, rubric or gate changed. CODE_FREEZE_2.sha256 written after the fix.
