#!/usr/bin/env bash
# Start the local ollama server (planner LLM) if it is not already running.
# Normally the systemd service does this at boot:  sudo systemctl start ollama
# This script is a fallback (e.g. after `sudo systemctl stop ollama`).
#   start:  ~/ros2_ws/src/demo_mission/scripts/start_ollama.sh
#   warm:   ~/ros2_ws/src/demo_mission/scripts/start_ollama.sh --warm   (also loads qwen2.5:3b)
#   stop:   sudo systemctl stop ollama   or   kill <PID printed below>
set -u
HOST=127.0.0.1:11434
MODEL=${OLLAMA_PLANNER_MODEL:-qwen2.5:3b}

if curl -fs "http://$HOST/api/version" >/dev/null; then
  echo "ollama already running on $HOST"
else
  if systemctl list-unit-files ollama.service >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo -n systemctl start ollama
  else
    export OLLAMA_HOST=$HOST OLLAMA_KEEP_ALIVE=2m OLLAMA_NUM_PARALLEL=1 \
           OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=4096 \
           OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0
    nohup /usr/local/bin/ollama serve >"$HOME/.ollama/serve.log" 2>&1 &
    echo "started ollama serve, PID $! (log ~/.ollama/serve.log)"
  fi
  for _ in $(seq 30); do curl -fs "http://$HOST/api/version" >/dev/null && break; sleep 0.5; done
  curl -fs "http://$HOST/api/version" >/dev/null || { echo "ollama failed to start"; exit 1; }
  echo "ollama up on $HOST"
fi

if [ "${1:-}" = "--warm" ]; then
  # empty generate request = load the model into (GPU) memory
  curl -fs "http://$HOST/api/generate" -d "{\"model\":\"$MODEL\",\"keep_alive\":\"2m\"}" >/dev/null \
    && echo "$MODEL loaded" || echo "could not load $MODEL"
fi
