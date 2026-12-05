#!/usr/bin/env bash
#SBATCH --job-name=daowm_ablations
#SBATCH --partition=gpu-preempt-highvram,gpu-preempt
#SBATCH --constraint="[a100|h100|l40s|l4]"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-47%12
#SBATCH --output=logs/ablations_%A_%a.out
#SBATCH --error=logs/ablations_%A_%a.err

set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    source .unity_work_root.sh
fi
export WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
export HF_HOME="${WORK_ROOT}/hf_cache"
export WARP_CACHE_PATH="${WORK_ROOT}/warp_cache/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export MUJOCO_GL="egl"
mkdir -p "${WARP_CACHE_PATH}" "${WORK_ROOT}/raw_data/ablations" "${WORK_ROOT}/checkpoints/ablations"

module purge
module load conda/latest
module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "${WORK_ROOT}/envs/dao_wm"

VARIANTS=(
    "no_muon"
    "no_context"
    "no_heft"
    "no_clip"
    "no_semi_implicit"
    "horizon_8"
    "horizon_16"
    "horizon_64"
)
OVERRIDES=(
    "algo.optim.use_muon=false"
    "algo.context.use_context=false"
    "algo.context.use_heft_history=false"
    "algo.optim.cotangent_clip_kappa=inf"
    "algo.world_model.semi_implicit=false"
    "algo.policy.imagination_horizon=8"
    "algo.policy.imagination_horizon=16"
    "algo.policy.imagination_horizon=64"
)
TASKS=("sphere_hoop" "disc_slot")
SEEDS=(42 1024 2026)

# Decode 48 combinations: 8 variants x 2 tasks x 3 seeds.
VAR_IDX=$(( SLURM_ARRAY_TASK_ID / 6 ))
REM=$(( SLURM_ARRAY_TASK_ID % 6 ))
TASK_IDX=$(( REM / 3 ))
SEED_IDX=$(( REM % 3 ))

TAG="${VARIANTS[$VAR_IDX]}"
EXTRA="${OVERRIDES[$VAR_IDX]}"
TASK="${TASKS[$TASK_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"

srun python scripts/train.py \
    cluster=unity_a100 \
    env="${TASK}" \
    algo=dao_wm \
    algo.tag="${TAG}" \
    "${EXTRA}" \
    seed="${SEED}" \
    max_iterations=2000 \
    max_gpu_hours=0.25 \
    output_dir="${WORK_ROOT}/checkpoints/ablations/${TAG}_${TASK}_seed${SEED}" \
    raw_log_dir="${WORK_ROOT}/raw_data/ablations"

srun python scripts/evaluate.py \
    checkpoint_dir="${WORK_ROOT}/checkpoints/ablations/${TAG}_${TASK}_seed${SEED}" \
    eval_episodes=500 \
    perturbation_suite=true \
    raw_out="${WORK_ROOT}/raw_data/ablations/eval_${TAG}_${TASK}_seed${SEED}.parquet"
