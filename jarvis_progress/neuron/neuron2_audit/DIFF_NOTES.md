# NEURON-2 audit diffs (corpus preservation only)

The file `run_neuron2.py` in this directory is a **byte-identical** reconstruction of the
original run script (`sha256=5f3beb4880b9bca0d4c157761941cd9fd60dd3a9ab0c2aef03646636be318cae`).

It is **not** edited. Necessary corpus preservation is applied by `run_audit_wrapper.py`
via monkeypatch only:

1. **Extra skip prefixes** in `list_source_files` so freeze/audit artifacts created *after*
   the original run do not enter the corpus:
   - `/jarvis/neuron/frozen/`
   - `/jarvis/neuron/neuron2_audit/`
   - `/jarvis/neuron/FREEZE.md` is not matched by the RESULTS/PREREG filters anyway.

2. **Per-question logging** by wrapping `evaluate()` — scoring logic unchanged.

3. **Dual question dump** before the scored run, to verify determinism.

No experiment logic, seeds, systems, or scoring changes.
