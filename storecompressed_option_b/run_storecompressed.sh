#!/bin/bash
#SBATCH --job-name=vr_storeB
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-node=1 --mem=64g
#SBATCH --time=00:59:00
#SBATCH --output=/path/to/team_workdir/storecompressed_option_b/storeB_%j.out
#SBATCH --error=/path/to/team_workdir/storecompressed_option_b/storeB_%j.err
# GPU = A100, matching the paper's cost table (§14.1: "Llama-3.1-8B, A100, ctx=16384")
# and the paper's A100 jobs (baselines/qq_kzpin_ll_musique_a100.sh). Same env as
# baselines/efficiency_bench_v3.sh (the cost-table launcher).
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/storecompressed_option_b

# 0) validate the packing/rank/GEMM geometry on CPU (fast, no GPU needed) -- MUST pass before the GPU run
echo "==================== GEOMETRY SELF-TEST (CPU) ===================="
python selftest_geometry.py || { echo "SELFTEST_FAILED -- do not trust the GPU numbers"; exit 1; }

# 1) the real measurement. Model/basis/ctx overridable via env; defaults = the paper's operating point.
export MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
export PCA_BASES="${PCA_BASES:-/path/to/team_workdir/pca_bases_llama31.pt}"
export CTX="${CTX:-16384}"
export KR="${KR:-0.20}"

echo "==================== STORE_DTYPE=fp16 (the ~20% footprint the paper claims) ===================="
STORE_DTYPE=fp16 CROSS_CHECK=1 python run_storecompressed.py     # CROSS_CHECK=1: assert the mirror matches the shipped codec

echo "==================== STORE_DTYPE=fp32 (guaranteed bit-identical, larger footprint) ===================="
STORE_DTYPE=fp32 python run_storecompressed.py

echo "STOREB_DONE"
