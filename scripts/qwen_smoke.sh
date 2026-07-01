#!/bin/bash
# Qwen2.5-7B generalization smoke: calibrate Qwen PCA basis, then full/snapkv/pca/varrate on passage_retrieval n=50.
# Validates: KVPress supports Qwen, presses handle 4-KV-head dims, varrate ~ full, pca has the retrieval deficit.
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
cd /path/to/team_workdir/baselines/kvpress/evaluation
if [ ! -f /path/to/team_workdir/pca_bases_qwen.pt ]; then
  echo "=== CALIBRATING QWEN BASIS ==="
  export CALIB_TASKS="narrativeqa gov_report hotpotqa" CALIB_SLICE=0 CALIB_OUT=/path/to/team_workdir/pca_bases_qwen.pt
  python calibrate_pca.py || { echo "CALIB_FAILED"; exit 1; }
fi
echo "=== QWEN SMOKE: passage_retrieval n=50 ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt
export RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="full,snapkv:0.20,pca:0.20,varrate:0.20" RUN_FRACTION=0.25
python router_run.py /path/to/team_workdir/kvpress_results/qwen_smoke
echo "QWEN_SMOKE_DONE"
