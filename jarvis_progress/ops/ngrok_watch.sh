#!/bin/bash
# Watchdog: every 30 s check the public URL; 302 (OAuth redirect) = healthy.
# After 3 consecutive failures, or if the ngrok pid is gone, restart only our ngrok.
D=/workspace/jarvis/ops; U=https://borrowing-cackle-studio.ngrok-free.dev; fails=0
while true; do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 20 "$U")
  pid=$(cat $D/ngrok.pid 2>/dev/null)
  alive=0; [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && alive=1
  if [ "$code" = "302" ] && [ $alive = 1 ]; then fails=0
  else fails=$((fails+1)); echo "$(date -Is) unhealthy code=$code alive=$alive fails=$fails" >> $D/ngrok_watch.log; fi
  if [ $alive = 0 ] || [ $fails -ge 3 ]; then
    [ $alive = 1 ] && kill "$pid" && sleep 3
    bash $D/start_ngrok.sh; echo "$(date -Is) restarted ngrok pid=$(cat $D/ngrok.pid)" >> $D/ngrok_watch.log; fails=0; sleep 15
  fi
  sleep 30
done
