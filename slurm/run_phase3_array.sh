#!/usr/bin/env bash
#SBATCH --job-name=daowm_p3
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:10:00
#SBATCH --output=logs/p3_%A_%a.out
#SBATCH --error=logs/p3_%A_%a.err

set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    # shellcheck disable=SC1091
    source .unity_work_root.sh
fi

WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
export DAO_WM_WORK_ROOT="${WORK_ROOT}"
export WARP_CACHE_PATH="${TMPDIR:-/tmp}/warp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
export MUJOCO_GL="egl"

mkdir -p "${WARP_CACHE_PATH}" "${WORK_ROOT}/runs" "${WORK_ROOT}/datasets" "${WORK_ROOT}/logs" logs
if [[ ! -e runs ]]; then
    ln -s "${WORK_ROOT}/runs" runs
fi

if [[ -f "${HOME}/.bashrc" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.bashrc"
fi

if [[ -d "${WORK_ROOT}/envs/dao_wm" ]]; then
    conda activate "${WORK_ROOT}/envs/dao_wm"
else
    conda activate "${DAO_WM_CONDA_ENV:-daowm}"
fi

EXPECTED_GPU="${DAO_WM_EXPECTED_GPU:-L40S}"

python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Bound GPU:', torch.cuda.get_device_name(0))"

python scripts/phase3_worker.py \
  --mode manuscript \
  --manifest configs/phase3_unity_manifest.jsonl \
  --index "${SLURM_ARRAY_TASK_ID}" \
  --runs-root "${WORK_ROOT}/runs" \
  --datasets-root "${WORK_ROOT}/datasets" \
  --expected-gpu "${EXPECTED_GPU}"
