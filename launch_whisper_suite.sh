#!/usr/bin/env bash
set -e
echo "Starting Whisper ATLAS on http://127.0.0.1:11435 ..."
python3 -m atlas serve --host 127.0.0.1 --port 11435 &
ATLAS_PID=$!
sleep 2
echo "Starting Whisper APEX Studio on http://127.0.0.1:11436 ..."
python3 -m apex serve --host 127.0.0.1 --port 11436 &
APEX_PID=$!
sleep 2
echo "Whisper ATLAS: http://127.0.0.1:11435/"
echo "Whisper APEX : http://127.0.0.1:11436/"
trap "kill $ATLAS_PID $APEX_PID 2>/dev/null || true" EXIT
wait
