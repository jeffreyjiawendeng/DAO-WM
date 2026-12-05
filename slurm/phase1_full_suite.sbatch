#!/usr/bin/env bash
#SBATCH --job-name=daowm_full_suite
#SBATCH --partition=gpu-preempt-highvram,gpu-preempt
#SBATCH --constraint="[a100|h100|l40s|l4]"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-26%12
#SBATCH --output=logs/full_suite_%A_%a.out
#SBATCH --error=logs/full_suite_%A_%a.err

set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    source .unity_work_root.sh
fi
export WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
export HF_HOME="${WORK_ROOT}/hf_cache"
export WARP_CACHE_PATH="${WORK_ROOT}/warp_cache/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export MUJOCO_GL="egl"
mkdir -p "${WARP_CACHE_PATH}" "${WORK_ROOT}/raw_data/full_suite/train_curves" "${WORK_ROOT}/checkpoints/full_suite"

module purge
module load conda/latest
module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "${WORK_ROOT}/envs/dao_wm"

TASKS=("sphere_hoop" "disc_slot" "box_bin")
ALGOS=("dao_wm" "ppo" "dynamic_vla")
SEEDS=(42 1024 2026)

# Decode 27 combinations: 3 algos x 3 tasks x 3 seeds.
ALGO_IDX=$(( SLURM_ARRAY_TASK_ID / 9 ))
REM=$(( SLURM_ARRAY_TASK_ID % 9 ))
TASK_IDX=$(( REM / 3 ))
SEED_IDX=$(( REM % 3 ))

ALGO="${ALGOS[$ALGO_IDX]}"
TASK="${TASKS[$TASK_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"

if [[ "${ALGO}" == "ppo" ]]; then
    BUDGET_HOURS="0.75"
else
    BUDGET_HOURS="0.50"
fi

srun python scripts/train.py \
    cluster=unity_a100 \
    env="${TASK}" \
    algo="${ALGO}" \
    seed="${SEED}" \
    max_gpu_hours="${BUDGET_HOURS}" \
    output_dir="${WORK_ROOT}/checkpoints/full_suite/${ALGO}_${TASK}_seed${SEED}" \
    raw_log_dir="${WORK_ROOT}/raw_data/full_suite/train_curves"

srun python scripts/evaluate.py \
    checkpoint_dir="${WORK_ROOT}/checkpoints/full_suite/${ALGO}_${TASK}_seed${SEED}" \
    eval_episodes=1000 \
    perturbation_suite=true \
    raw_out="${WORK_ROOT}/raw_data/full_suite/eval_${ALGO}_${TASK}_seed${SEED}.parquet"
