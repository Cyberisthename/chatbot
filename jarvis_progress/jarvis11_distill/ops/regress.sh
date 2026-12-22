#!/bin/bash
# usage: regress.sh <outprefix> [all|j5j4]
# staging URL only; default http://127.0.0.1:8499
P=/workspace/jarvis/jarvis5_context/.venv/bin/python
U=${U:-http://127.0.0.1:8499}
O=$1
case "$U" in *8099*|*8107*) echo "refusing live URL $U"; exit 2;; esac
run(){ $P "$2" "$U" > ${O}_$1.json 2>&1; echo "$1 exit=$? $(python3 -c "import json
try:
 d=json.load(open('${O}_$1.json'));print('checks',d.get('checks'),'passed',d.get('passed'),'max',d.get('max_wall_seconds'),'own_accepted',d.get('own_accepted'))
except Exception as e:print('FAILED',open('${O}_$1.json').read()[-400:])")"; }
run regression /workspace/jarvis/jarvis5_context/tests/regression_http.py
run context /workspace/jarvis/jarvis5_context/tests/context_http.py
run j4 /workspace/jarvis/jarvis7_better/ops/j4_behavior_http.py
if [ "$2" != j5j4 ]; then
run raw /workspace/jarvis/jarvis6_cooldown/tests/raw_http.py
run voice /workspace/jarvis/jarvis6_cooldown/tests/voice_http.py
fi
