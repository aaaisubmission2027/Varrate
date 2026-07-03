#!/bin/bash
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate Palu
export PYTHONNOUSERSITE=1 HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/team_workdir/baselines/Palu
R=$1
python compress.py --model_id meta-llama/Llama-3.1-8B-Instruct --calib_dataset wikitext2 --param_ratio_target $R --search_method fisher_uniform --head_group_size 4 --dump_huggingface_model || { echo "COMPRESS_FAILED"; exit 1; }
MD="Llama-3.1-8B-Instruct_ratio-${R}_gs-4-fisher_uniform-whiten"
echo "=== compressed -> $MD ; evaluating ==="
python run_long_bench.py --model_name_or_path "$MD" --datasets passage_retrieval_en,musique,gov_report --lt_bits 16
echo "PALU_${R}_DONE"
