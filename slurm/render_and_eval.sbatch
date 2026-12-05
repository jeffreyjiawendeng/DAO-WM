#!/usr/bin/env bash
#SBATCH --job-name=daowm_render_eval
#SBATCH --partition=gpu-preempt-highvram,gpu-preempt
#SBATCH --constraint="[l40s|a100|l4]"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/render_eval_%j.out
#SBATCH --error=logs/render_eval_%j.err

set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    source .unity_work_root.sh
fi
export WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
export MUJOCO_GL="egl"
mkdir -p "${WORK_ROOT}/figures_ieee" "${WORK_ROOT}/figures_slides" "${WORK_ROOT}/tables" "${WORK_ROOT}/media"

module purge
module load conda/latest
module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "${WORK_ROOT}/envs/dao_wm"

python scripts/generate_plots.py \
    --raw-dir "${WORK_ROOT}/raw_data" \
    --out-dir "${WORK_ROOT}/figures_ieee" \
    --style ieee_paper

python scripts/generate_plots.py \
    --raw-dir "${WORK_ROOT}/raw_data" \
    --out-dir "${WORK_ROOT}/figures_slides" \
    --style slide_16x9

python scripts/generate_tables.py \
    --raw-dir "${WORK_ROOT}/raw_data" \
    --out-dir "${WORK_ROOT}/tables"

DAO_CKPT="${WORK_ROOT}/checkpoints/full_suite/dao_wm_sphere_hoop_seed42"
PPO_CKPT="${WORK_ROOT}/checkpoints/full_suite/ppo_sphere_hoop_seed42"
if [[ ! -d "${DAO_CKPT}" ]]; then
    DAO_CKPT="${WORK_ROOT}/checkpoints/mvp/dao_wm_seed42"
    PPO_CKPT="${WORK_ROOT}/checkpoints/mvp/ppo_seed42"
fi

if [[ -d "${DAO_CKPT}" ]]; then
    if [[ -d "${PPO_CKPT}" ]]; then
        python scripts/render_videos.py \
            --checkpoint-dir "${DAO_CKPT}" \
            --ppo-checkpoint-dir "${PPO_CKPT}" \
            --out-dir "${WORK_ROOT}/media"
    else
        python scripts/render_videos.py \
            --checkpoint-dir "${DAO_CKPT}" \
            --out-dir "${WORK_ROOT}/media"
    fi
fi

for EXTRA_TASK in "disc_slot" "box_bin"; do
    EXTRA_CKPT="${WORK_ROOT}/checkpoints/full_suite/dao_wm_${EXTRA_TASK}_seed42"
    if [[ -d "${EXTRA_CKPT}" ]]; then
        python scripts/render_videos.py \
            --checkpoint-dir "${EXTRA_CKPT}" \
            --out-dir "${WORK_ROOT}/media"
    fi
done

if [[ -d "${DAO_CKPT}" ]]; then
    python -c "
from pathlib import Path
from scripts.render_videos import render_multitask_filmstrip_figure
root = Path('${WORK_ROOT}')
ckpts = [
    root / 'checkpoints/full_suite/dao_wm_sphere_hoop_seed42',
    root / 'checkpoints/full_suite/dao_wm_disc_slot_seed42',
    root / 'checkpoints/full_suite/dao_wm_box_bin_seed42',
]
outs = [
    root / 'figures_ieee/fig7_multitask_rollout_filmstrip.pdf',
    root / 'figures_ieee/fig7_multitask_rollout_filmstrip.png',
    root / 'figures_slides/fig7_multitask_rollout_filmstrip.png',
]
render_multitask_filmstrip_figure(ckpts, outs)
"
fi
