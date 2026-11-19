#!/usr/bin/env bash
# After a VM rebuild (bootstrap.sh, install.sh, setup_env.sh done): restart the long-running jobs in tmux session
# `runs`. Every run resumes where it stopped (finished questions are kept). Starts:
#   vtsrv     - shared vt servers for native v5 runs (writes runs/_vt_servers.json)
#   proxywatch - stops Kaggle runs if the key is rejected
#   queue_main - the Kaggle queue (runs/_queue_plan.json, 2 lanes, key guard)
#   deepseek_abl (only with ABLATIONS=1) - the DeepSeek sealed ablations
#   bash /mnt/video/visual_reasoning/runs/resume_runs.sh
set -euo pipefail
R=/mnt/video/visual_reasoning/runs
export NVM_DIR="$HOME/.nvm"; [[ -s "$NVM_DIR/nvm.sh" ]] && . "$NVM_DIR/nvm.sh"
tmux has-session -t runs 2>/dev/null && tmux set-environment -t runs PATH "$PATH"   # windows get Node
tmux has-session -t runs 2>/dev/null || tmux new-session -d -s runs -n status "cd $R && watch -n 60 python3 _native_status.py"
w() { tmux list-windows -t runs -F '#{window_name}' | grep -qx "$1" || tmux new-window -d -t runs -n "$1" "$2; exec bash"; }
rm -f $R/_vt_servers.json
w vtsrv "cd /mnt/video/vr_native/harness && VT_RUNS=$R .venv/bin/python vt_shared_servers.py $R/_vt_servers.json"
for i in $(seq 1 60); do [[ -f $R/_vt_servers.json ]] && break; sleep 5; done
[[ -f $R/_vt_servers.json ]] && echo "vt servers: $(cat $R/_vt_servers.json)" || echo "!! vt servers not up yet (window vtsrv)"
w proxywatch "cd $R && python3 _proxy_watch.py 2>&1 | tee -a _proxy_watch.log"
rm -f $R/_queue_claims.txt                          # claims of the old VM's processes are stale
w queue_main "cd $R && SKIP_DEEPSEEK=1 LANES=\${LANES:-2} python3 _queue_kaggle3.py 2>&1 | tee -a _queue_kaggle3.log"
[[ "${ABLATIONS:-0}" == 1 ]] && w deepseek_abl "bash $R/_queue_deepseek_ablations.sh 2>&1 | tee -a $R/_queue_deepseek_ablations.log"
tmux list-windows -t runs -F '#{window_name}' | tr '\n' ' '; echo
echo "RESUMED. Progress: tmux attach -t runs (window status). Gemini 3.6 Flash Video-Index stragglers are not in the queue."
