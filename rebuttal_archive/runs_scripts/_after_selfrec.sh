#!/usr/bin/env bash
# Queued 2026-11-13: after the self-recorded v5 run, (1) resume it once to redo errored questions (e.g. q372, a dropped
# DeepSeek stream), then (2) the tool-menu ablation (flat model commands) on Video-Index 144, DeepSeek, 12 workers.
while kill -0 3194636 2>/dev/null; do sleep 60; done
echo "self-recorded v5 finished at $(date -u); resuming it for errored questions"
cd /home/ubuntu/video/visual_reasoning/harness
set -a; . ~/.secrets/deepseek.env; set +a
export VT_SANDBOX_HIDE=/mnt/video/vtdev VT_DSH_HOME=/mnt/video/dsh_home
IDX=$(python3 -c "import json;print(' '.join(f'--index {i}' for i in json.load(open('../scripts/evaluation/frozen_samples/vstat_selfrecorded100.json'))['indices']))")
.venv/bin/python run_eval.py --dataset ../datasets/vstat --runs ../runs --name vstat_selfrec100_vtools_v05_01 --workers 12   --vtools --overview --origins --reconcile --speech-overview $IDX 2>&1 | tee -a ../runs/vstat_selfrec100_vtools_v05_01.log
.venv/bin/python score.py ../runs/vstat_selfrec100_vtools_v05_01 2>&1 | tee -a ../runs/vstat_selfrec100_vtools_v05_01.log
echo "starting the tool-menu ablation at $(date -u)"
cd /mnt/video/vr_ablation_tools/harness
export VT_RUNS=/mnt/video/visual_reasoning/runs
export VT_SANDBOX_HIDE=/mnt/video/vtdev:/mnt/video/visual_reasoning/datasets:/mnt/video/vr_ablation:/mnt/video/vr_native
.venv/bin/python run_eval.py --dataset /mnt/video/visual_reasoning/datasets/video_index_v1_1 --runs "$VT_RUNS"   --name vi144_vtools_v05models_01 --workers 12 --vtools --overview --origins --reconcile --speech-overview --tools models   --all 2>&1 | tee -a "$VT_RUNS/vi144_vtools_v05models_01.log"
