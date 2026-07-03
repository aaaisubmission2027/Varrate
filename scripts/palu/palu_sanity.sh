#!/bin/bash
# SANITY GATE: run patched Palu LongBench eval on the UNCOMPRESSED Llama-3.1-8B-Instruct.
# Tests the llama3 RoPE injection end-to-end. passage_retrieval_en must land ~100 (matches VarRate full=100).
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate Palu
export PYTHONNOUSERSITE=1                                              # isolate env from ~/.local pollution
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/baselines/Palu
python -c "import torch; torch.zeros(1); import utils, run_long_bench; print('IMPORTS OK | tf', __import__('transformers').__version__)" || { echo "PALU_IMPORT_FAILED"; exit 1; }
python run_long_bench.py --model_name_or_path meta-llama/Llama-3.1-8B-Instruct --datasets passage_retrieval_en --lt_bits 16
echo "PALU_SANITY_DONE"
