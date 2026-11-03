#!/usr/bin/env bash
# Checks that this machine can run the expanding harness after setup_site.sh: paths, environments, checkpoints,
# dataset, the answer sandbox, the GPU and the network endpoints the agents use. Prints one line per check and
# exits non-zero if any required check fails. The API key is only tested for presence, never printed.
#
#   bash scripts/setup/check_site.sh
set -uo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
root="$(dirname -- "$repo")"
failed=0
ok()   { printf '  ok    %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; failed=1; }
note() { printf '  note  %s\n' "$1"; }
check() { local label=$1; shift; if "$@" >/dev/null 2>&1; then ok "$label"; else bad "$label"; fi; }

echo "site root $root"
if grep -rqs /scratch/gpfs/KARTHIKN/dl3533 "$repo/scripts/evaluation/config.yaml" "$repo/scripts/evaluation/sandboxed_npx" \
     && [[ "$root" != /scratch/gpfs/KARTHIKN/dl3533 ]]; then
  bad "paths still point at Della: run python3 scripts/setup/relocate.py --root $root"
else ok "paths point at $root"; fi

venv="$repo/tools/video_mcp_v2/.venv/bin/python"
check "tool venv imports (mcp, cv2, numpy)" "$venv" -c 'import mcp, cv2, numpy'
check "agent python3 + Whisper toolbox" env PATH="$repo/scripts/evaluation/whisper_shim:$PATH" \
  python3 -c 'import faster_whisper, cv2, numpy, scipy, sklearn'
check "dsh env: node and npx" test -x "$root/conda/envs/dsh/bin/npx"
check "sam3 env imports sam3 and torch" "$root/conda/envs/sam3/bin/python" -c 'import sam3, torch'
check "d4rt env imports torch" "$root/conda/envs/d4rt/bin/python" -c 'import torch'
check "SAM3 checkpoint" test -s "$root/hf_cache/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt"
check "OpenD4RT checkpoint" test -s "$repo/models/Open-d4rt/checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG/opend4rt.ckpt"
check "Whisper models (large-v3, small)" test -d "$root/hf_cache/hub/models--Systran--faster-whisper-large-v3" -a \
  -d "$root/hf_cache/hub/models--Systran--faster-whisper-small"
check "research cache (LFS objects present, not pointers)" bash -c \
  "test -d '$repo/scripts/evaluation/results/research_cache/training' && ! grep -rqs '^version https://git-lfs' '$repo/scripts/evaluation/results/research_cache/training'"
check "Video-Index v1.1 matches Della's (sha256 of vstat_qa_clean.json)" bash -c \
  "echo '3cedbbbb0de730b7262c80738368179a569034886e487446759fc5abde333aeb  $repo/datasets/video_index_v1_1/vstat_qa_clean.json' | sha256sum -c --quiet"
check "ffmpeg and ffprobe" bash -c 'command -v ffmpeg && command -v ffprobe'

# The sandbox must hide the dataset from the agent: an empty listing inside, a non-empty one outside.
inside=$(VR_SANDBOX_CHECK=1 "$repo/scripts/evaluation/sandboxed_npx" bash -c "ls -A '$repo/datasets' | wc -l" 2>&1)
if [[ "$inside" == 0 ]]; then ok "answer sandbox hides datasets/ (bwrap + user namespaces)"
else bad "answer sandbox: bwrap failed or datasets/ visible inside ($inside)"; fi

# The model builder's online stage runs in its own minimal sandbox (build_model_locally.sh): check that it resolves
# hosts too (a /etc/resolv.conf linked into /run, or a proxy-only network, breaks every model build).
resolv="$(readlink -f /etc/resolv.conf 2>/dev/null || true)"; net_mounts=()
[[ -n "$resolv" && "$resolv" != /etc/* && -e "$resolv" ]] && net_mounts=(--ro-bind "$(dirname "$resolv")" "$(dirname "$resolv")")
proxy_env=(); for name in http_proxy https_proxy no_proxy all_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY ALL_PROXY; do
  [[ -n "${!name:-}" ]] && proxy_env+=("$name=${!name}"); done
lib64_mount=(); [[ -e /lib64 ]] && lib64_mount=(--ro-bind /lib64 /lib64)
if env -i PATH=/usr/bin:/bin "${proxy_env[@]}" bwrap --die-with-parent --unshare-pid --ro-bind /usr /usr --ro-bind /bin /bin \
     --ro-bind /lib /lib "${lib64_mount[@]}" --ro-bind /etc /etc "${net_mounts[@]}" --proc /proc --dev /dev --tmpfs /tmp \
     getent hosts pypi.org github.com huggingface.co >/dev/null 2>&1; then
  ok "model-build sandbox resolves pypi.org, github.com, huggingface.co"
else bad "model-build sandbox cannot resolve hosts: every model build would fail"; fi
[[ ${#proxy_env[@]} -gt 0 ]] && note "proxy variables set: passed into model builds"
# Builds also need HTTPS: their Python is mounted at /runner_python and reads certificates from its original prefix,
# which build_model_locally.sh mounts at that path (a prefix outside /usr, e.g. Miniforge, otherwise fails every download).
runner_base="$("$venv" -c 'import pathlib,sys; print(pathlib.Path(sys.base_prefix).resolve())')"
runner_rel="$("$venv" -c 'import pathlib,sys; print(pathlib.Path(sys._base_executable).resolve().relative_to(pathlib.Path(sys.base_prefix).resolve()))')"
if https=$(env -i PATH=/usr/bin:/bin "${proxy_env[@]}" bwrap --die-with-parent --unshare-pid --ro-bind /usr /usr --ro-bind /bin /bin \
     --ro-bind /lib /lib "${lib64_mount[@]}" --ro-bind /etc /etc "${net_mounts[@]}" --proc /proc --dev /dev --tmpfs /tmp \
     --ro-bind "$runner_base" /runner_python --ro-bind-try "$runner_base/ssl" "$runner_base/ssl" \
     "/runner_python/$runner_rel" -I -c 'import urllib.request; print(urllib.request.urlopen("https://pypi.org/simple/pip/", timeout=30).status)' 2>&1) \
   && [[ "$https" == 200 ]]; then
  ok "model-build sandbox downloads over HTTPS (certificates verified)"
else bad "model-build sandbox HTTPS fails: ${https##*$'\n'}"; fi

if command -v nvidia-smi >/dev/null; then
  ok "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
  check "sam3 env sees CUDA" "$root/conda/envs/sam3/bin/python" -c 'import torch; assert torch.cuda.is_available()'
  check "d4rt env sees CUDA" "$root/conda/envs/d4rt/bin/python" -c 'import torch; assert torch.cuda.is_available()'
else bad "no nvidia-smi: SAM3, D4RT and model builds need a GPU"; fi
if command -v sbatch >/dev/null; then note "Slurm found: GPU jobs that do not finish locally go to Slurm"
else note "no Slurm: the launcher sets VR_GPU_QUEUE=local (GPU jobs run on this host only)"; fi

for url in https://api.deepseek.com https://openrouter.ai https://registry.npmjs.org https://huggingface.co https://github.com https://pypi.org; do
  check "reach $url" curl -sS -m 15 -o /dev/null "$url"
done
# The model is reached with either key (scripts/evaluation/inference/llm_route.py). With only OPENROUTER_API_KEY set,
# runs use OpenRouter: one tiny request checks that it serves the model from DeepSeek itself and sees images.
if [[ "${VR_LLM_ROUTE:-}" != openrouter && -n "${DEEPSEEK_API_KEY:-}" ]]; then ok "DEEPSEEK_API_KEY is set (route: DeepSeek's API)"
elif [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
  if out=$("$venv" "$repo/scripts/setup/check_openrouter.py" 2>&1); then ok "OpenRouter route: $out"
  else bad "OpenRouter route: ${out//$'\n'/; }"; fi
else note "neither DEEPSEEK_API_KEY nor OPENROUTER_API_KEY is set in this shell"; fi
command -v checkquota >/dev/null || note "free space at $root: $(df -h --output=avail "$root" | tail -1 | tr -d ' ')"

[[ $failed == 0 ]] && echo "all required checks passed" || echo "some checks failed"
exit $failed
