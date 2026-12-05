#!/usr/bin/env bash
#SBATCH --job-name=daowm_p0_mvp
#SBATCH --partition=gpu-preempt-highvram,gpu-preempt
#SBATCH --constraint="[a100|h100|l40s|l4]"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-5
#SBATCH --output=logs/p0_mvp_%A_%a.out
#SBATCH --error=logs/p0_mvp_%A_%a.err

set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    source .unity_work_root.sh
fi
export WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
export HF_HOME="${WORK_ROOT}/hf_cache"
export WARP_CACHE_PATH="${WORK_ROOT}/warp_cache/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export MUJOCO_GL="egl"
mkdir -p "${WARP_CACHE_PATH}" "${WORK_ROOT}/raw_data/mvp" "${WORK_ROOT}/checkpoints/mvp"

module purge
module load conda/latest
module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "${WORK_ROOT}/envs/dao_wm"

ALGOS=("dao_wm" "dao_wm" "dao_wm" "ppo" "ppo" "ppo")
SEEDS=(42 1024 2026 42 1024 2026)

ALGO="${ALGOS[$SLURM_ARRAY_TASK_ID]}"
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

srun python scripts/train.py \
    cluster=unity_a100 \
    env=sphere_hoop \
    algo="${ALGO}" \
    seed="${SEED}" \
    max_gpu_hours=0.75 \
    output_dir="${WORK_ROOT}/checkpoints/mvp/${ALGO}_seed${SEED}" \
    raw_log_dir="${WORK_ROOT}/raw_data/mvp"

srun python scripts/evaluate.py \
    checkpoint_dir="${WORK_ROOT}/checkpoints/mvp/${ALGO}_seed${SEED}" \
    eval_episodes=500 \
    perturbation_suite=true \
    raw_out="${WORK_ROOT}/raw_data/mvp/eval_${ALGO}_sphere_hoop_seed${SEED}.parquet"
