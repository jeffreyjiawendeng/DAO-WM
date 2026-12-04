#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${DAO_WM_WORK_ROOT:-}" ]]; then
    WORK_ROOT="${DAO_WM_WORK_ROOT}"
elif command -v ws_allocate >/dev/null 2>&1; then
    WORK_ROOT="$(ws_allocate dao_wm 30)"
else
    WORK_ROOT="/scratch3/workspace/${USER}_dao_wm"
fi

export WORK_ROOT
mkdir -p "${WORK_ROOT}"/{envs,hf_cache,warp_cache,raw_data,checkpoints,logs,media,containers}

printf 'export DAO_WM_WORK_ROOT="%s"\n' "${WORK_ROOT}" > .unity_work_root.sh
if [[ ! -e logs ]]; then
    ln -s "${WORK_ROOT}/logs" logs
fi

module purge
module load conda/latest
module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true

if [[ ! -d "${WORK_ROOT}/envs/dao_wm" ]]; then
    conda create -y -p "${WORK_ROOT}/envs/dao_wm" python=3.11
fi

eval "$(conda shell.bash hook)"
conda activate "${WORK_ROOT}/envs/dao_wm"

pip install --upgrade pip uv
uv pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install warp-lang mujoco mujoco-mjx hydra-core pyyaml pyarrow pandas \
    safetensors transformers accelerate matplotlib seaborn "imageio[ffmpeg]" pytest ruff
uv pip install mujoco-warp || uv pip install "git+https://github.com/google-deepmind/mujoco_warp.git"
uv pip install -e .

echo "Unity environment ready at: ${WORK_ROOT}"
