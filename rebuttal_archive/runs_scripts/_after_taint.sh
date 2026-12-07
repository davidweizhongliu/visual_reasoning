#!/usr/bin/env bash
# After the taint redos (pid 2766248): resume ONLY the Kaggle queue (YouTube numeric, self-recorded, YouTube MCQ last).
# The DeepSeek ablations are NOT started here: the user starts them after checking CPU load (2026-11-15).
cd /mnt/video/visual_reasoning/runs
while [ -e /proc/2766248 ]; do sleep 60; done
echo "taint redos finished $(date -u)"
tmux new-window -d -t runs -n queue_main "cd /mnt/video/visual_reasoning/runs && SKIP_DEEPSEEK=1 LANES=2 python3 _queue_kaggle3.py 2>&1 | tee -a _queue_kaggle3.log; exec bash"
echo "Kaggle queue resumed $(date -u)"
