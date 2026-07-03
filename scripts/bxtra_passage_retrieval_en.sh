#!/bin/bash
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/baselines/kvpress/evaluation
export RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="pyramidkv:0.15,pyramidkv:0.20,pyramidkv:0.25,adakv:0.15,adakv:0.20,adakv:0.25" RUN_FRACTION=1.0
python router_run.py /path/to/team_workdir/kvpress_results/baselines_extra/passage_retrieval_en
echo "BXTRA_passage_retrieval_en_DONE"
