#!/bin/bash
# Benchmark sweep on one GPU of a Slurm cluster (A100, V100, ...).
#
#   sbatch bench_remote/slurm_single_gpu.sh                       # quick preset
#   PRESET=full LABEL=a100-mycluster sbatch bench_remote/slurm_single_gpu.sh
#
# Adjust the #SBATCH lines and the module/env section to the cluster.
# Results are appended to docs/runs/runs.jsonl in the submit directory;
# copy that file back (or commit it on the cluster) afterwards.
#SBATCH --job-name=batchnpa-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=batchnpa-%j.out
# #SBATCH --partition=gpu
# #SBATCH --constraint=a100          # or v100
# #SBATCH --account=<project>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

# --- environment: edit for the cluster ---------------------------------------
# module load cuda/12 python/3.11
if [ ! -d .venv ]; then
    python3 -m venv .venv
    .venv/bin/pip install -q -e ".[gpu,dev]" nvidia-ml-py
fi
# ------------------------------------------------------------------------------

export BATCHNPA_PLATFORM="cluster:${SLURM_CLUSTER_NAME:-unknown}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # BLAS inside certification threads
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '-')
PRESET=${PRESET:-quick}
LABEL=${LABEL:-"cluster-${GPU}-${PRESET}"}

nvidia-smi
.venv/bin/python -c "import jax; print(jax.devices())"
.venv/bin/pytest -q tests/test_admm_jax.py
.venv/bin/python -m batchnpa.bench.sweep --preset "$PRESET" --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --log --label "$LABEL" ${EXTRA:-}
