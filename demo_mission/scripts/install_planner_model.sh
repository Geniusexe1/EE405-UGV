#!/bin/bash
# Put a fine-tuned planner model (GGUF from the Colab notebook training/planner_finetune.ipynb) into ollama.
#   scripts/install_planner_model.sh ~/Downloads/team5-planner.Q4_K_M.gguf [name, default team5-planner]
# The file is MOVED into ollama's store (no second copy). Downloading it needs 2.6 GB free: `ollama rm qwen3:4b-instruct` first.
# Then:  python3 scripts/plan_eval.py --model team5-planner --style compact --no-rules
#        ros2 launch demo_mission mission.launch.py ollama_model:=team5-planner ollama_prompt_style:=compact
set -e
GGUF="$(realpath "$1")"; NAME="${2:-team5-planner}"
[ -f "$GGUF" ] || { echo "usage: $0 <file.gguf> [name]"; exit 1; }
BLOBS="$HOME/.ollama/models/blobs"
if [ "$(stat -c %d "$GGUF")" = "$(stat -c %d "$BLOBS")" ]; then
  # same disk: MOVE the file into ollama's store under its hash, so it is not on the disk twice (the robot is ~97 % full)
  echo "hashing ..."; H=$(sha256sum "$GGUF" | cut -d' ' -f1)
  mv "$GGUF" "$BLOBS/sha256-$H"; GGUF="$BLOBS/sha256-$H"
else
  need=$(( $(stat -L -c %s "$GGUF") / 1048576 + 200 )); free=$(df -m --output=avail "$BLOBS" | tail -1)
  [ "$free" -ge "$need" ] || { echo "not enough disk: need ${need} MB, free ${free} MB (ollama rm qwen3:4b-instruct frees 2.5 GB)"; exit 1; }
fi
MF="$(mktemp)"
cat > "$MF" <<MODELFILE
FROM $GGUF
TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}<|im_end|>
{{ end }}{{- end }}<|im_start|>assistant
"""
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
PARAMETER temperature 0
PARAMETER repeat_penalty 1
MODELFILE
ollama create "$NAME" -f "$MF"
rm -f "$MF"
ollama list | grep "$NAME"
echo "installed as $NAME"
