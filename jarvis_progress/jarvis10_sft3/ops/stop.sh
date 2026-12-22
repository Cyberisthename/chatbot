#!/bin/bash
for f in /workspace/jarvis/jarvis10_sft3/logs/$1/{web,worker}.pid; do [ -f $f ] && p=$(cat $f) && ps -p $p -o args= | grep -qE 'worker10\.py|web_server10\.py' && kill $p && echo killed $p; done; true
