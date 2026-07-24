#!/bin/bash
#SBATCH --job-name=aggsw_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive partition, <1h): proves the aggressive-budget sweep path on a GPU
# node before the two canonical mains are submitted. The runner is UNCHANGED for this ablation -- the
# smoke validates spec parsing at the new budgets + the kivi branch + pex dumps, on both models.
#   step 0: tag-arithmetic unit test (int(kr*100) float-trap at 0.08/0.10/0.12 -> kr8/kr10/kr12)
#   step 1: Llama 2% @KR8: varrate+snapkv+kivi through the real path, tags + dumps asserted
#   step 2: Qwen  2% @KR8: same (the collapse cell's model; canonical basis loads)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/aggsweep_smoke_interactive

echo "=== STEP 0: tag arithmetic (float trap: int(kr*100) must give 8/10/12) ==="
python - <<'EOF'
for kr, want in ((0.08, 8), (0.10, 10), (0.12, 12), (0.20, 20)):
    got = int(kr * 100)
    assert got == want, f"TAG TRAP: int({kr}*100) == {got}, wanted {want}"
print("  OK tags: kr8/kr10/kr12/kr20 arithmetic exact under float")
EOF

echo "=== STEP 1: Llama 2% @KR8 (varrate+snapkv+kivi; tags + dumps asserted) ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.08,snapkv:0.08,kivi:2" RUN_FRACTION=0.02 RUN_DUMP_PEX=1 \
  python "$PEX" "${OUT}/ll" || { echo "SMOKE_FAILED_LLAMA"; exit 1; }
for f in pex_varrate_kr8_passage_retrieval_en.json pex_snapkv_kr8_passage_retrieval_en.json pex_kivi_k2v2_passage_retrieval_en.json; do
  [ -f "${OUT}/ll/$f" ] || { echo "SMOKE_FAILED: missing ${f}"; exit 1; }
done
echo "  OK Llama: kr8 tags parsed, kivi branch ran, 3 pex dumps present"

echo "=== STEP 2: Qwen 2% @KR8 (canonical basis; the collapse cell's model) ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt
MODEL_NAME="Qwen/Qwen2.5-7B-Instruct" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.08,snapkv:0.08,kivi:2" RUN_FRACTION=0.02 RUN_DUMP_PEX=1 \
  python "$PEX" "${OUT}/qw" || { echo "SMOKE_FAILED_QWEN"; exit 1; }
[ -f "${OUT}/qw/pex_varrate_kr8_passage_retrieval_en.json" ] || { echo "SMOKE_FAILED: missing qwen pex"; exit 1; }
echo "  OK Qwen: kr8 path + canonical basis"

rm -rf "$OUT"
echo "AGGSW_SMOKE_ALL_OK"
