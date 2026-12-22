#!/bin/bash
# usage: stop.sh <run_name>   (kills only this run's worker11/web_server11; never live PIDs)
H=/workspace/jarvis/jarvis11_distill
for f in "$H/logs/$1/web.pid" "$H/logs/$1/worker.pid"; do
  if [ -f "$f" ]; then
    p=$(cat "$f")
    if [ -n "$p" ] && ps -p "$p" -o args= | grep -qE 'worker11\.py|web_server11\.py'; then
      # never touch live
      case "$p" in 25589|13260|38539|38700) echo "refusing to kill live pid $p"; continue;; esac
      kill "$p" && echo killed "$p" || true
    fi
  fi
done
true
