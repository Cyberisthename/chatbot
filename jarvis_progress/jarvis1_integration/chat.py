#!/usr/bin/env python3
"""JARVIS-1 conversational CLI (N8+N7+N4 live, N11 shadow). Production chat_rag/chat.py is untouched.

  nice -n 19 python3 /workspace/jarvis/jarvis1_integration/chat.py            # interactive
  nice -n 19 python3 /workspace/jarvis/jarvis1_integration/chat.py --debug    # show module diagnostics per turn
  python3 chat.py --script "who rote dracula" "what else did he write"        # scripted multi-turn

Commands: /debug  /diag  /new  /trace  /quit
"""
import argparse, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1"); sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logging
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
from jarvis1.orchestrator import Jarvis, trace_dict


def diag_line(turn):
    lines = [f"  [intent={turn.intent} act={getattr(turn,'act',None)} status={turn.status} decided_by={turn.decided_by} {turn.latency_ms:.0f}ms]"]
    if turn.corrections:
        lines.append(f"  [typo fixes: {', '.join(f'{a}->{b}' for a,b in turn.corrections)}]")
    for n in turn.resolution_notes:
        lines.append(f"  [context: {n}]")
    for c in turn.calls:
        resp = c.response
        if c.module == "N8.callosum" and isinstance(resp, dict) and "evidence_packets" in resp:
            msgs = resp.get("messages", [])
            ev = [m for m in msgs if m["type"] == "evidence"]
            resp = {"answer": resp.get("answer"), "decision": resp.get("decision"), "evidence_packets": resp.get("evidence_packets"),
                    "requested_slots": [m["payload"].get("slot") for m in ev], "bytes_moved": resp.get("bytes_moved"), "bytes_if_dumped": resp.get("bytes_if_dumped_B")}
        s = json.dumps(resp, default=str)
        lines.append(f"  - {c.module} ({c.latency_ms:.1f}ms{' ERROR '+str(c.error) if not c.ok else ''}): {s[:260]}")
    if turn.shadow_n11:
        s = turn.shadow_n11
        lines.append(f"  [N11 shadow, not used: act={s.get('n11_act')} answer={s.get('n11_answer')!r} act_agree={s.get('act_agree')} answer_agree={s.get('answer_agree')}]")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-shadow", action="store_true", help="disable N11 shadow")
    ap.add_argument("--script", nargs="*", help="run these user turns in one session and exit")
    ap.add_argument("--json", action="store_true", help="with --script, dump full traces as JSON")
    a = ap.parse_args()
    print("Loading JARVIS-1 (N4 memory, N7 reasoner, N8 bus, N11 shadow)…", flush=True)
    j = Jarvis(shadow_n11=not a.no_shadow)
    errs = j.diag["load_errors"]
    print(f"ready in {j.diag['total_load_ms']/1000:.1f}s; module load errors: {errs or 'none'}; session {j.state.session_id}", flush=True)
    debug = a.debug
    if a.script is not None:
        out = []
        for u in a.script:
            t = j.chat(u)
            print(f"\nYOU: {u}\nJARVIS: {t.response}")
            if debug:
                print(diag_line(t))
            out.append(trace_dict(t))
        if a.json:
            print(json.dumps(out, default=str, indent=1))
        return
    print("Type to chat. /debug toggles diagnostics, /new starts a new conversation, /quit exits.\n")
    while True:
        try:
            u = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not u.strip():
            continue
        cmd = u.strip().lower()
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/debug":
            debug = not debug; print(f"debug {'on' if debug else 'off'}"); continue
        if cmd == "/new":
            print("new session", j.new_session()); continue
        if cmd == "/diag":
            print(json.dumps(j.diag, indent=1)); continue
        if cmd == "/trace":
            if j.state.turns:
                print(json.dumps(trace_dict(j.state.turns[-1]), default=str, indent=1)[:6000])
            continue
        t = j.chat(u)
        print(f"jarvis> {t.response}")
        if debug:
            print(diag_line(t))
    print(f"(session log: {j.log_dir}/sessions/{j.state.session_id}.jsonl)")


if __name__ == "__main__":
    main()
