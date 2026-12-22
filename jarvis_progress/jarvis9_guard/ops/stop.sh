#!/bin/bash
# stops ONLY the staging processes recorded for run $1 (verifies the command line is a J9 staging process)
for f in /workspace/jarvis/jarvis9_guard/logs/$1/{web,worker}.pid; do [ -f $f ] && p=$(cat $f) && ps -p $p -o args= | grep -qE 'worker9\.py|web_server9\.py' && kill $p && echo killed $p; done; true
