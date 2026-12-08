#!/usr/bin/env bash
# Waits for understat.com to come back, then runs the real pipeline once.
cd "$(dirname "$0")"
for i in $(seq 1 360); do
  body=$(curl -s --max-time 20 -A "Mozilla/5.0 Chrome/120" https://understat.com/getStatData)
  if [ -n "$body" ] && ! printf '%s' "$body" | grep -q "come back soon"; then
    echo "UP $(date -u +%H:%M:%S)" >> watcher.log
    ./.venv/Scripts/python.exe data.py > pipeline.log 2>&1
    echo "DATA_EXIT=$? $(date -u +%H:%M:%S)" >> watcher.log
    ./.venv/Scripts/python.exe model.py >> pipeline.log 2>&1
    echo "MODEL_EXIT=$? $(date -u +%H:%M:%S)" >> watcher.log
    break
  fi
  sleep 60
done
