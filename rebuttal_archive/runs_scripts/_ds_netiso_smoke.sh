#!/usr/bin/env bash
# 2026-12-06: smoke of DeepSeek with network isolation (VT_NET_ISOLATE=1: agents/planners in vtagentds.slice, loopback only,
# model API via _agent_egress_proxy.py; .git + HF caches hidden; private /tmp). HSS q2 with the planner, 1 worker, 1 vt server
# (GPU 0). Same flags as the DeepSeek video-plan runs (--plan-agent, --timeout 999999 = no limit, no --reconcile).
export PATH=$HOME/.nvm/versions/node/v26.13.0/bin:$HOME/.local/bin:$PATH
set -a; . ~/.secrets/deepseek.env; set +a
export VT_RUNS=/mnt/video/visual_reasoning/runs VT_DSH_HOME=/mnt/video/dsh_home VT_SERVERS_PER_GPU=1 VT_SERVER_MEMORY_MAX=20G VT_GPUS=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8 VT_NET_ISOLATE=1
export XDG_RUNTIME_DIR=/run/user/$(id -u)
HIDE=$(grep -o '^HIDE=[^ ]*' /mnt/video/visual_reasoning/runs/_plan_agent_nocap.sh | cut -d= -f2-)
R=/mnt/video/visual_reasoning/runs
bash $R/_agent_netblock.sh check | grep -q REJECT || { echo "net block not up: stop"; exit 1; }
cd /mnt/video/vr_ablation/harness && VT_SANDBOX_HIDE=$HIDE .venv/bin/python run_eval.py --dataset /mnt/video/visual_reasoning/datasets/hss \
  --index 2 --name dev_ds_netiso_smoke --runs $R --workers 1 --timeout 999999 --vtools --overview --origins --speech-overview --plan-agent 2>&1 | tee -a $R/dev_ds_netiso_smoke.log
