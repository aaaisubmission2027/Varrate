#!/bin/bash
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/baselines/kvpress/evaluation
export CALIB_TASKS="narrativeqa gov_report hotpotqa" CALIB_SLICE=4 CALIB_OUT=/path/to/team_workdir/pca_bases_v1.pt
python calibrate_pca.py || { echo CALIB_FAILED; exit 1; }
export PCA_BASES=/path/to/team_workdir/pca_bases_v1.pt
export RUN_TASKS="passage_retrieval_en musique gov_report" RUN_CONFIGS="pca:0.20,varrate:0.20" RUN_FRACTION=1.0
python router_run.py /path/to/team_workdir/kvpress_results/calib_robust/v1
echo "ROBUST_DONE"
