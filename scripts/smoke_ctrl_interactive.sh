#!/bin/bash
#SBATCH --job-name=ctrl_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive partition, <1h): proves the new control-press code path on a GPU node
# before the full canonical jobs (ctrl_ll_canon / ctrl_qw_canon) reach the head of the queue.
#   step 0: guard + control-math unit test (no pipeline load)
#   step 1: Llama 2% smoke through varrate:shuffle + varrate:position (real compress path + pex dump)
#   step 2: Qwen  2% smoke, same configs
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
cp "$REPO/src/varrate_control_press.py" "$EVAL/varrate_control_press.py"
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/ctrl_smoke_interactive

echo "=== STEP 0: guard + control-math unit test ==="
python - <<'EOF'
import torch
from varrate_control_press import VarRateControlPress
# construct both controls; canonical defaults must be intact
for sig in ("shuffle", "position"):
    p = VarRateControlPress("/path/to/team_workdir/pca_bases_llama31.pt", target_kr=0.20, signal=sig)
    assert (p.compression_ratio, p.rmin, p.stride, p.recent, p.knn, p.qbits) == (0.8, 16, 16, 64, 4, 16)
print("  OK construct: shuffle/position, canonical defaults intact")
# guard: the real method's signals must FAIL loudly (a mislabeled control would be vacuous)
for bad in ("mass", "random", "fisher"):
    try: VarRateControlPress("/x.pt", signal=bad); raise SystemExit(f"GUARD FAILED for {bad}")
    except AssertionError: pass
print("  OK guard: rejects mass/random/fisher")
# shuffle block math: permutation preserves the multiset (rank marginal) and is seed-deterministic
scn = torch.rand(500); l, L = 7, 4096
g = torch.Generator().manual_seed(l * 6151 + L); s1 = scn[torch.randperm(500, generator=g)]
g = torch.Generator().manual_seed(l * 6151 + L); s2 = scn[torch.randperm(500, generator=g)]
assert torch.equal(s1, s2) and torch.equal(s1.sort().values, scn.sort().values) and not torch.equal(s1, scn)
print("  OK shuffle math: deterministic, multiset preserved, order destroyed")
# position block math: content-free, sink bump at doc start, recency rising to doc end
pos = torch.arange(0, 4000).float(); L = 4096
scp = pos / max(1.0, L - 1.0) + torch.exp(-pos / max(1.0, 0.01 * L))
scn2 = (scp - scp.min()) / (scp.max() - scp.min() + 1e-6)
assert scn2[0] > 0.9 and scn2[2000] < scn2[3999] and scn2.argmin() > 100
print("  OK position math: sink bump + rising recency, minimum in the middle")
EOF

echo "=== STEP 1: Llama 2% smoke (real compress path + pex dump) ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:shuffle,varrate:0.20:position" RUN_FRACTION=0.02 RUN_DUMP_PEX=1 \
  python "$PEX" "${OUT}/ll" || { echo "SMOKE_FAILED_LLAMA"; exit 1; }

echo "=== STEP 2: Qwen 2% smoke ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt
MODEL_NAME="Qwen/Qwen2.5-7B-Instruct" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:shuffle,varrate:0.20:position" RUN_FRACTION=0.02 RUN_DUMP_PEX=1 \
  python "$PEX" "${OUT}/qw" || { echo "SMOKE_FAILED_QWEN"; exit 1; }

rm -rf "$OUT"
echo "CTRL_SMOKE_ALL_OK"
