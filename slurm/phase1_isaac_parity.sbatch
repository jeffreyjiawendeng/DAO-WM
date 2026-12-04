#!/usr/bin/env bash
#SBATCH --job-name=daowm_isaac
#SBATCH --partition=gpu-preempt-highvram
#SBATCH --constraint=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/isaac_%j.out
#SBATCH --error=logs/isaac_%j.err

set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    source .unity_work_root.sh
fi
export WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
mkdir -p "${WORK_ROOT}/raw_data/isaac_parity" "${WORK_ROOT}/checkpoints/isaac_parity"

module purge
module load apptainer

apptainer exec --nv \
    --bind "${WORK_ROOT}:/workspace/data" \
    --bind "${PWD}:/workspace/dao_wm" \
    "${WORK_ROOT}/containers/isaaclab_2.3.sif" \
    /isaac-sim/python.sh /workspace/dao_wm/scripts/train.py \
    simulator=isaac_lab \
    env=sphere_hoop \
    algo=dao_wm \
    headless=true \
    max_gpu_hours=0.70 \
    output_dir=/workspace/data/checkpoints/isaac_parity/dao_wm_seed42 \
    raw_log_dir=/workspace/data/raw_data/isaac_parity
