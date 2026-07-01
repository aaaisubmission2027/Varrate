#!/bin/bash
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct" PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt
cd /path/to/team_workdir/baselines/kvpress/evaluation
export RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="full,snapkv:0.15,pca:0.15,varrate:0.15,snapkv:0.20,pca:0.20,varrate:0.20,snapkv:0.25,pca:0.25,varrate:0.25" RUN_FRACTION=1.0
python router_run.py "/path/to/team_workdir/kvpress_results/qwen_main/passage"
echo "QMT_DONE"
