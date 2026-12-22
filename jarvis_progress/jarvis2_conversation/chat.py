#!/usr/bin/env python3
"""JARVIS-2 CLI.  nice -n 19 python3 /workspace/jarvis/jarvis2_conversation/chat.py [--debug] [--script ...]"""
import argparse, json, os, sys
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1"); sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/workspace/jarvis/jarvis1_integration")
from jarvis2.core import Jarvis2, trace_dict


def diag_line(t):
    import importlib.util as _u
    _s = _u.spec_from_file_location("j1chat", "/workspace/jarvis/jarvis1_integration/chat.py"); _m = _u.module_from_spec(_s); _s.loader.exec_module(_m)
    return _m.diag_line(t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--debug", action="store_true"); ap.add_argument("--no-shadow", action="store_true")
    ap.add_argument("--script", nargs="*"); a = ap.parse_args()
    j = Jarvis2(shadow_n11=not a.no_shadow)
    print(f"JARVIS-2 ready ({j.diag['total_load_ms']/1000:.1f}s; {j.diag['j2']['history_cards']} history cards; {j.diag['j2']['learned_facts']} learned facts)")
    if a.script is not None:
        for u in a.script:
            t = j.chat(u); print(f"\nYOU: {u}\nJARVIS: {t.response}")
            if a.debug: print(diag_line(t))
        return
    debug = a.debug
    while True:
        try: u = input("you> ")
        except (EOFError, KeyboardInterrupt): print(); break
        c = u.strip().lower()
        if not c: continue
        if c in ("/quit", "/exit"): break
        if c == "/debug": debug = not debug; print("debug", debug); continue
        if c == "/new": print("new session", j.new_session()); continue
        if c == "/trace" and j.state.turns: print(json.dumps(trace_dict(j.state.turns[-1]), default=str, indent=1)[:6000]); continue
        t = j.chat(u); print("jarvis>", t.response)
        if debug: print(diag_line(t))


if __name__ == "__main__":
    main()
