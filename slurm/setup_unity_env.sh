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
export DAO_WM_WORK_ROOT="${WORK_ROOT}"
export CONDA_PKGS_DIRS="${WORK_ROOT}/conda_pkgs"
export UV_CACHE_DIR="${WORK_ROOT}/uv_cache"
export UV_LINK_MODE="copy"
export UV_CONCURRENT_INSTALLS="1"
export PIP_CACHE_DIR="${WORK_ROOT}/pip_cache"
export HF_HOME="${WORK_ROOT}/hf_cache"
export WARP_CACHE_PATH="${WORK_ROOT}/warp_cache/setup"

mkdir -p "${WORK_ROOT}"/{envs,conda_pkgs,uv_cache,pip_cache,hf_cache,warp_cache/setup,runs,datasets,logs,media,raw_data,checkpoints,containers}

printf 'export DAO_WM_WORK_ROOT="%s"\n' "${WORK_ROOT}" > .unity_work_root.sh

for LINK_DIR in logs runs datasets; do
    if [[ ! -e "${LINK_DIR}" ]]; then
        ln -s "${WORK_ROOT}/${LINK_DIR}" "${LINK_DIR}"
    fi
done

set +u
if command -v module >/dev/null 2>&1; then
    module purge
    module load conda/latest
    module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true
fi

if [[ ! -d "${WORK_ROOT}/envs/dao_wm" ]]; then
    conda create -y -p "${WORK_ROOT}/envs/dao_wm" python=3.11
fi

eval "$(conda shell.bash hook)"
conda activate "${WORK_ROOT}/envs/dao_wm"
set -u

# Clean any partial .data wheel staging folders left by interrupted parallel unpacks on network scratch.
rm -rf "${WORK_ROOT}/envs/dao_wm/lib/python3.11/site-packages/"*.data 2>/dev/null || true

# Skip PyTorch reinstall if CUDA-enabled torch is already present in the environment.
if ! python -c "import torch; assert torch.version.cuda is not None" >/dev/null 2>&1; then
    python -m pip install --prefer-binary torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu124
fi

# Use sequential pip extraction to avoid multi-threaded rmdir lock contention (os error 16) on /scratch4.
python -m pip install --prefer-binary \
    warp-lang mujoco mujoco-warp hydra-core pyyaml pyarrow pandas \
    safetensors matplotlib seaborn "imageio[ffmpeg]" pytest ruff \
    || (
        python -m pip install --prefer-binary \
            warp-lang mujoco hydra-core pyyaml pyarrow pandas \
            safetensors matplotlib seaborn "imageio[ffmpeg]" pytest ruff
        python -m pip install --no-build-isolation "git+https://github.com/google-deepmind/mujoco_warp.git"
    )

# Remove stray optional packages (e.g. kernels/mujoco-mjx) whose broken setuptools entry points
# block editable metadata generation when huggingface_hub or jax are not installed.
python -m pip uninstall -y kernels mujoco-mjx >/dev/null 2>&1 || true

python -m pip install --no-build-isolation --no-deps -e .

echo "Unity environment ready at: ${WORK_ROOT}"
echo "Run 'source .unity_work_root.sh' in your login shell before submitting jobs."
