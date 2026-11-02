#!/usr/bin/env bash
# Builds Della's site layout on another Linux machine, so the Video-Index expanding runs (and the harnesses in
# general) run there unchanged. The repository must already be cloned at <root>/visual_reasoning; <root> is its
# parent. Every step is skipped when its result exists, so rerunning after a failure continues.
#
#   git clone <repo> <root>/visual_reasoning && cd <root>/visual_reasoning
#   hf auth login                               # a token with access to the gated facebook/sam3
#   bash scripts/setup/setup_site.sh            # then: bash scripts/setup/check_site.sh
#
# Needs on the host: conda (or mamba), git with git-lfs, bwrap with unprivileged user namespaces, ffmpeg/ffprobe,
# curl, and an NVIDIA driver new enough for CUDA 12.8 (the sam3 env). Downloads ~35 GB of videos and ~18 GB of
# checkpoints. Versions and revisions are Della's, pinned below.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
root="$(dirname -- "$repo")"
[[ "$(basename -- "$repo")" == visual_reasoning ]] || { echo "clone the repository as <root>/visual_reasoning" >&2; exit 2; }
export HF_HOME="$root/hf_cache" UV_CACHE_DIR="$root/.uv/cache"
uv="$root/.uv/bin/uv"
conda_bin="$(command -v mamba || command -v conda || true)"
[[ -n "$conda_bin" ]] || { echo "conda or mamba is required on PATH" >&2; exit 2; }
step() { echo; echo "== $*"; }

VIDEO_INDEX_REVISION=cafb5bddb933bfcb76a3f394d15249432c1ad4a1
VIDEO_INDEX_SHA256=3cedbbbb0de730b7262c80738368179a569034886e487446759fc5abde333aeb   # vstat_qa_clean.json
SAM3_REVISION=3c879f39826c281e95690f02c7821c4de09afae7
D4RT_CHECKPOINT=checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG
WHISPER_MODELS=("Systran/faster-whisper-large-v3 edaa852ec7e145841d8ffdb056a99866b5f0a478"
                "Systran/faster-whisper-small 536b0662742c02347bc0e980a01041f333bce120")
DSH_PACKAGE=@deepseek-ai/dsh@0.2.1-rc.2

step "paths: Della's /scratch/gpfs/KARTHIKN/dl3533 -> $root"
python3 "$repo/scripts/setup/relocate.py" --root "$root"
mkdir -p "$root/hf_cache" "$root/dsh_home" "$root/conda/envs" "$root/pylibs"

step "git: LFS research cache and the model submodules"
git -C "$repo" lfs install --local >/dev/null
git -C "$repo" lfs pull
git -C "$repo" submodule update --init models/sam3 models/Open-d4rt

step "uv"
if [[ ! -x "$uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$root/.uv/bin" INSTALLER_NO_MODIFY_PATH=1 sh
fi

step "tool venv: tools/video_mcp_v2/.venv (Python 3.14, requirements-lock.txt)"
venv="$repo/tools/video_mcp_v2/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
  "$uv" venv -q -p 3.14 "$venv"
  VIRTUAL_ENV="$venv" "$uv" pip install -q -r "$repo/tools/video_mcp_v2/requirements-lock.txt"
fi

step "agent python3: $root/agent_python (Della's Anaconda base package set)"
if [[ ! -x "$root/agent_python/bin/python3" ]]; then
  "$uv" venv -q -p 3.14 "$root/agent_python"
  VIRTUAL_ENV="$root/agent_python" "$uv" pip install -q --no-deps --only-binary :all: \
    -r "$repo/env/requirements-agent-python.txt"
fi

step "Whisper toolbox: $root/pylibs/whisper"
if [[ ! -d "$root/pylibs/whisper/faster_whisper" ]]; then
  "$uv" pip install -q --python "$root/agent_python/bin/python3" --target "$root/pylibs/whisper" \
    -r "$repo/env/requirements-whisper.txt"
fi

step "conda envs: dsh (Node), sam3, d4rt"
make_env() {   # name, extra pip index for the CUDA wheels
  local name=$1 index=${2:-}
  [[ -x "$root/conda/envs/$name/bin/python" || -x "$root/conda/envs/$name/bin/node" ]] && return 0
  local spec
  spec="$(mktemp --suffix .yml)"
  grep -v "^      - sam3==" "$repo/env/conda-$name.yml" > "$spec"   # sam3 itself is the editable submodule
  PIP_EXTRA_INDEX_URL="$index" "$conda_bin" env create -q -p "$root/conda/envs/$name" -f "$spec"
  rm -f "$spec"
}
make_env dsh
make_env sam3 https://download.pytorch.org/whl/cu128
make_env d4rt https://download.pytorch.org/whl/cu124
if [[ ! -e "$root/conda/envs/sam3/lib/python3.12/site-packages/__editable__.sam3-0.1.0.pth" ]]; then
  "$root/conda/envs/sam3/bin/python" -m pip install -q --no-deps -e "$repo/models/sam3"
fi

step "DeepSeek CLI $DSH_PACKAGE into the npm cache"
PATH="$root/conda/envs/dsh/bin:$PATH" npx -y "$DSH_PACKAGE" --version

step "checkpoints: SAM3, OpenD4RT, Whisper"
hf=("$venv/bin/hf")
"${hf[@]}" download facebook/sam3 sam3.pt config.json --revision "$SAM3_REVISION" >/dev/null
if [[ ! -s "$repo/models/Open-d4rt/$D4RT_CHECKPOINT/opend4rt.ckpt" ]]; then
  "${hf[@]}" download Lijiaxin0111/OpenD4RT --include "$D4RT_CHECKPOINT/*" --local-dir "$repo/models/Open-d4rt" >/dev/null
fi
for model in "${WHISPER_MODELS[@]}"; do
  read -r name revision <<< "$model"
  "${hf[@]}" download "$name" --revision "$revision" >/dev/null
done

step "dataset: Video-Index v1.1 -> datasets/video_index_v1_1"
data="$repo/datasets/video_index_v1_1"
if [[ ! -f "$data/vstat_qa_clean.json" ]]; then
  "${hf[@]}" download Video-Index/Video-Index-v1-1 --repo-type dataset --revision "$VIDEO_INDEX_REVISION" \
    --local-dir "$data" >/dev/null
  "$venv/bin/python" "$repo/scripts/evaluation/convert_video_index.py" "$data"
fi
echo "$VIDEO_INDEX_SHA256  $data/vstat_qa_clean.json" | sha256sum -c --quiet \
  || { echo "datasets/video_index_v1_1/vstat_qa_clean.json differs from Della's: question indices would not match" >&2; exit 1; }

echo; echo "Setup done. Next: bash scripts/setup/check_site.sh"
