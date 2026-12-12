#!/usr/bin/env bash
set -euo pipefail

if [[ -f .unity_work_root.sh ]]; then
    # shellcheck disable=SC1091
    source .unity_work_root.sh
fi

CONSTRAINT="${DAO_WM_GPU_CONSTRAINT:-l40s}"
EXPECTED_GPU="${DAO_WM_EXPECTED_GPU:-L40S}"
if [[ -n "${DAO_WM_PARTITION:-}" ]]; then
    PARTITION="${DAO_WM_PARTITION}"
else
    PARTITION="gpu"
    if command -v sinfo >/dev/null 2>&1; then
        FOUND_PART=""
        for CAND_PART in gpu gpu-preempt gpu-preempt-highvram gpu-long; do
            if sinfo -h -p "${CAND_PART}" -o "%f" 2>/dev/null | tr ',' '\n' | grep -Fxq "${CONSTRAINT}"; then
                FOUND_PART="${CAND_PART}"
                break
            fi
        done
        if [[ -z "${FOUND_PART}" ]]; then
            while read -r RAW_PART RAW_FEATS; do
                CLEAN_PART="${RAW_PART%\*}"
                if printf '%s\n' "${RAW_FEATS}" | tr ',' '\n' | grep -Fxq "${CONSTRAINT}"; then
                    FOUND_PART="${CLEAN_PART}"
                    break
                fi
            done < <(sinfo -h -o "%P %f" 2>/dev/null || true)
        fi
        if [[ -n "${FOUND_PART}" ]]; then
            PARTITION="${FOUND_PART}"
        fi
    fi
fi
WORK_ROOT="${DAO_WM_WORK_ROOT:-/scratch3/workspace/${USER}_dao_wm}"
export DAO_WM_WORK_ROOT="${WORK_ROOT}"
export DAO_WM_EXPECTED_GPU="${EXPECTED_GPU}"

mkdir -p "${WORK_ROOT}/runs" "${WORK_ROOT}/datasets" "${WORK_ROOT}/logs"
for LINK_DIR in logs runs datasets; do
    if [[ ! -e "${LINK_DIR}" ]]; then
        ln -s "${WORK_ROOT}/${LINK_DIR}" "${LINK_DIR}"
    fi
done

echo "=== Selected Unity partition '${PARTITION}' for homogeneous constraint '${CONSTRAINT}' ==="
if command -v sinfo >/dev/null 2>&1; then
    sinfo -p "${PARTITION}" -o "%P %G %f %m %D" | grep -iE "PARTITION|${CONSTRAINT}" || sinfo -p "${PARTITION}" -o "%P %G %f %m %D"
fi

ENV_BOOTSTRAP="set -euo pipefail; [[ -f .unity_work_root.sh ]] && source .unity_work_root.sh; set +u; if command -v module >/dev/null 2>&1; then module purge; module load conda/latest; module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true; elif [[ -f ~/.bashrc ]]; then source ~/.bashrc || true; fi; if command -v conda >/dev/null 2>&1; then eval \"\$(conda shell.bash hook)\"; if [[ -d '${WORK_ROOT}/envs/dao_wm' ]]; then conda activate '${WORK_ROOT}/envs/dao_wm'; else conda activate '${DAO_WM_CONDA_ENV:-daowm}'; fi; fi; set -u; export MUJOCO_GL=egl; export PYTHONPATH=\"\${PWD}:\${PYTHONPATH:-}\""

# Stage 0: Pre-build ScriptedElite demonstration datasets once so Stage 1 scripted AC-BC jobs share them cleanly.
SCRIPTED_DS_JOBID=$(sbatch --parsable \
  --job-name=daowm_ds_scr \
  --partition="${PARTITION}" \
  --gpus=1 \
  --constraint="${CONSTRAINT}" \
  --cpus-per-task=4 \
  --mem=12G \
  --time=00:25:00 \
  --output=logs/p3_ds_scripted_%j.out \
  --error=logs/p3_ds_scripted_%j.err \
  --wrap="${ENV_BOOTSTRAP}; export WARP_CACHE_PATH=\"\${TMPDIR:-/tmp}/warp_ds_\${SLURM_JOB_ID}\"; mkdir -p \"\${WARP_CACHE_PATH}\"; python scripts/phase3_build_bc_datasets.py --mode manuscript --kind scripted --runs-root '${WORK_ROOT}/runs' --datasets-root '${WORK_ROOT}/datasets' --expected-gpu '${EXPECTED_GPU}'")
echo "Submitted Stage 0 ScriptedElite Dataset Job: ${SCRIPTED_DS_JOBID}"

# Stage 1a: Online main benchmark (DAO-WM + PPO) and all 11 leave-one-out ablations (210 jobs).
STAGE1_ONLINE_JOBID=$(sbatch --parsable \
  --partition="${PARTITION}" \
  --constraint="${CONSTRAINT}" \
  --cpus-per-task=4 \
  --mem=12G \
  --time=01:10:00 \
  --array=0-44,105-269%20 \
  slurm/run_phase3_array.sh)
echo "Submitted Stage 1a Online Main + Ablations Array (0-44,105-269%20): ${STAGE1_ONLINE_JOBID}"

# Stage 1b: Offline AC-BC on ScriptedElite (15 jobs, fast 20-minute wall-time allocation).
STAGE1_SCRIPTED_BC_JOBID=$(sbatch --parsable \
  --partition="${PARTITION}" \
  --constraint="${CONSTRAINT}" \
  --cpus-per-task=4 \
  --mem=12G \
  --time=00:20:00 \
  --dependency="afterok:${SCRIPTED_DS_JOBID}" \
  --array=45-59%15 \
  slurm/run_phase3_array.sh)
echo "Submitted Stage 1b Scripted AC-BC Array (45-59%15): ${STAGE1_SCRIPTED_BC_JOBID}"

# Stage 2a: Build OracleExpert datasets from converged DAO-WM seed=42 checkpoints once Stage 1a finishes.
DATASET_JOBID=$(sbatch --parsable \
  --job-name=daowm_ds_ora \
  --partition="${PARTITION}" \
  --gpus=1 \
  --constraint="${CONSTRAINT}" \
  --cpus-per-task=4 \
  --mem=12G \
  --time=00:25:00 \
  --dependency="afterok:${STAGE1_ONLINE_JOBID}" \
  --output=logs/p3_ds_oracle_%j.out \
  --error=logs/p3_ds_oracle_%j.err \
  --wrap="${ENV_BOOTSTRAP}; export WARP_CACHE_PATH=\"\${TMPDIR:-/tmp}/warp_ora_\${SLURM_JOB_ID}\"; mkdir -p \"\${WARP_CACHE_PATH}\"; python scripts/phase3_build_bc_datasets.py --mode manuscript --kind all --runs-root '${WORK_ROOT}/runs' --datasets-root '${WORK_ROOT}/datasets' --expected-gpu '${EXPECTED_GPU}'")
echo "Submitted Stage 2a OracleExpert Dataset Builder (afterok:${STAGE1_ONLINE_JOBID}): ${DATASET_JOBID}"

# Stage 2b: Offline Oracle BC / AC-BC array (45 jobs, fast 20-minute wall-time allocation).
STAGE2_ORACLE_BC_JOBID=$(sbatch --parsable \
  --partition="${PARTITION}" \
  --constraint="${CONSTRAINT}" \
  --cpus-per-task=4 \
  --mem=12G \
  --time=00:20:00 \
  --dependency="afterok:${DATASET_JOBID}" \
  --array=60-104%15 \
  slurm/run_phase3_array.sh)
echo "Submitted Stage 2b Oracle BC/AC-BC Array (60-104%15, afterok:${DATASET_JOBID}): ${STAGE2_ORACLE_BC_JOBID}"

# Stage 2c: MuJoCo Warp finite-difference gradient-trust & grasp-gate Jacobian diagnostic.
DIAG_JOBID=$(sbatch --parsable \
  --job-name=daowm_gtrust \
  --partition="${PARTITION}" \
  --gpus=1 \
  --constraint="${CONSTRAINT}" \
  --cpus-per-task=4 \
  --mem=12G \
  --time=00:25:00 \
  --dependency="afterok:${STAGE1_ONLINE_JOBID}" \
  --output=logs/p3_grad_trust_%j.out \
  --error=logs/p3_grad_trust_%j.err \
  --wrap="${ENV_BOOTSTRAP}; export WARP_CACHE_PATH=\"\${TMPDIR:-/tmp}/warp_gt_\${SLURM_JOB_ID}\"; mkdir -p \"\${WARP_CACHE_PATH}\"; python scripts/phase3_gradient_trust.py --mode manuscript --runs-root '${WORK_ROOT}/runs' --expected-gpu '${EXPECTED_GPU}'")
echo "Submitted Stage 2c Gradient-Trust Diagnostic (afterok:${STAGE1_ONLINE_JOBID}): ${DIAG_JOBID}"

echo "=== Homogeneous Unity pipeline queued (${EXPECTED_GPU}) ==="
echo "After completion, verify and aggregate via:"
echo "  python scripts/phase3_verify.py --runs-root '${WORK_ROOT}/runs' --expected-gpu '${EXPECTED_GPU}'"
echo "  python scripts/phase3_aggregate.py --runs-root '${WORK_ROOT}/runs' --out-dir results --expected-gpu '${EXPECTED_GPU}'"
