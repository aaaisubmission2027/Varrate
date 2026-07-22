#!/bin/bash
#SBATCH --job-name=vr_fp16acc
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-node=1 --mem=64g
#SBATCH --time=00:59:00
#SBATCH --output=/path/to/team_workdir/storecompressed_option_b/fp16acc_%x_%j.out
#SBATCH --error=/path/to/team_workdir/storecompressed_option_b/fp16acc_%x_%j.err
# One (task, config) per job -> fits the 1h interactive cap and runs 6-way parallel. Same A100 form as the
# store-compressed jobs and the paper's A100 script (baselines/qq_kzpin_ll_musique_a100.sh).
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/baselines/kvpress/evaluation   # so benchmarks/varrate_press/pca_press resolve to the paper's copies

export MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
export PCA_BASES="${PCA_BASES:-/path/to/team_workdir/pca_bases_llama31.pt}"
export KR="${KR:-0.20}" RUN_FRACTION="${RUN_FRACTION:-1.0}" QUERY_AWARE="${QUERY_AWARE:-1}"
# RUN_TASKS (one task), CONFIG (fp32|fp16), RUN_TAG (unique output name) are passed per job via --export
export RUN_TASKS CONFIG RUN_TAG

python /path/to/team_workdir/storecompressed_option_b/run_fp16_accuracy.py \
       /path/to/team_workdir/storecompressed_option_b/fp16_acc
echo "FP16ACC_SH_DONE"
