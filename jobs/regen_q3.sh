#!/bin/bash
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpub066,gpub088
#SBATCH --job-name=regen_q3
#SBATCH --output=/path/to/team_workdir/KV_compression/jobs/regen_q3_%j.out
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/baselines/kvpress/evaluation
export RUN_TASKS="passage_retrieval_en musique" RUN_CONFIGS="varrateq:0.20:3" RUN_FRACTION=1.0
python router_run.py /path/to/team_workdir/kvpress_results/compose_q3
mkdir -p /path/to/team_workdir/KV_compression/results/composability
cp /path/to/team_workdir/kvpress_results/compose_q3/results.json /path/to/team_workdir/KV_compression/results/composability/varrate_q3_passage_musique.json
echo "Q3_DONE_AND_COPIED"
