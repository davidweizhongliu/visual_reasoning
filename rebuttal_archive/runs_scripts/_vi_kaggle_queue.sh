#!/usr/bin/env bash
# v5 on Video-Index v1.1 (all 144) with 8 models through the Kaggle proxy, one run at a time (each starts its own GPU
# tool servers). A run that stops early can be resumed by running this script again: finished questions are skipped.
cd /mnt/video/visual_reasoning/runs
while read -r model name; do
  echo "===== $(date -u +%FT%T) start $model -> $name"
  MODEL="$model" NAME="$name" ./_vi_kaggle_model.sh
  echo "===== $(date -u +%FT%T) end $model"
done <<'LIST'
anthropic/claude-opus-5-5 vi144_v05_opus55
openai/gpt-6.1-sol vi144_v05_gpt61sol
google/gemini-4-argon vi144_v05_gemini4argon
openai/gpt-6.1-terra vi144_v05_gpt61terra
anthropic/claude-sonnet-5-5 vi144_v05_sonnet55
openai/gpt-6-luna vi144_v05_gpt6luna
google/gemini-3.8-flash vi144_v05_gemini38flash
anthropic/claude-haiku-5-5 vi144_v05_haiku55
LIST
echo "ALL MODELS DONE $(date -u +%FT%T)"
