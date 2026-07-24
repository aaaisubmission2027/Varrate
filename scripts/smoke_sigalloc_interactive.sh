#!/bin/bash
#SBATCH --job-name=sigalloc_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive partition, <1h): proves the fisher-press port on a GPU node before
# the full canonical jobs (sigalloc_ll_canon / sigalloc_qw_canon) are submitted.
#   step 0: guard + BRUTE-FORCE check of the fisher algebra (einsum recipe vs the literal double sum)
#   step 1: Llama 2% smoke through varrate:fisher + varrate:mass:fixed (real compress path + pex dump)
#   step 2: Qwen  2% smoke, same configs (exercises the GQA repeat_interleave path, 4 KV heads)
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
cp "$REPO/src/varrate_fisher_press.py" "$EVAL/varrate_fisher_press.py"
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/sigalloc_smoke_interactive

echo "=== STEP 0: guard + fisher-algebra brute-force test ==="
python - <<'EOF'
import torch
from varrate_fisher_press import VarRateFisherPress
# construct; canonical defaults + fisher plumbing must be intact
p = VarRateFisherPress("/path/to/team_workdir/pca_bases_llama31.pt", target_kr=0.20, signal="fisher")
assert (p.compression_ratio, p.rmin, p.stride, p.recent, p.knn, p.qbits, p.window) == (0.8, 16, 16, 64, 4, 16, 64)
print("  OK construct: fisher, canonical defaults + window intact")
# guard: any other signal must FAIL loudly (a mislabeled arm would silently run mass and be vacuous)
for bad in ("mass", "random", "shuffle", "position"):
    try: VarRateFisherPress("/x.pt", signal=bad); raise SystemExit(f"GUARD FAILED for {bad}")
    except AssertionError: pass
print("  OK guard: rejects mass/random/shuffle/position")
# algebra: the einsum recipe used in _fisher_score must equal the literal double sum
# c_n = sum_m a_mn^2 ||u_n - ubar_m||^2  (identity-expanded vs brute force, random tensors)
torch.manual_seed(0)
nh, W, L, dh = 3, 5, 17, 8
a = torch.rand(1, nh, W, L); a = a / a.sum(-1, keepdim=True)
u = torch.randn(1, nh, L, dh)
ubar = torch.einsum('bhmn,bhnd->bhmd', a, u)
unorm = (u * u).sum(-1); ubarn = (ubar * ubar).sum(-1); A2 = a * a
S0 = A2.sum(-2); S2 = torch.einsum('bhmn,bhm->bhn', A2, ubarn)
T = torch.einsum('bhmn,bhmd->bhnd', A2, ubar); cross = (u * T).sum(-1)
c = unorm * S0 - 2 * cross + S2                                   # the recipe (as in _fisher_score)
cb = torch.zeros(1, nh, L)                                        # the literal double sum
for m in range(W):
    d = u - ubar[:, :, m:m+1, :]
    cb += (a[:, :, m, :] ** 2) * (d * d).sum(-1)
assert torch.allclose(c, cb, atol=1e-4), f"algebra mismatch {(c-cb).abs().max()}"
assert (c > -1e-6).all()                                          # PSD: the clamp only ever removes fp dust
print("  OK fisher algebra: einsum recipe == brute-force double sum; non-negative")
EOF

echo "=== STEP 1: Llama 2% smoke (real fisher/fixed compress + pex dump) ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:fisher,varrate:0.20:mass:fixed" RUN_FRACTION=0.02 RUN_DUMP_PEX=1 \
  python "$PEX" "${OUT}/ll" || { echo "SMOKE_FAILED_LLAMA"; exit 1; }

echo "=== STEP 2: Qwen 2% smoke (GQA path) ==="
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt
MODEL_NAME="Qwen/Qwen2.5-7B-Instruct" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:fisher,varrate:0.20:mass:fixed" RUN_FRACTION=0.02 RUN_DUMP_PEX=1 \
  python "$PEX" "${OUT}/qw" || { echo "SMOKE_FAILED_QWEN"; exit 1; }

rm -rf "$OUT"
echo "SIGALLOC_SMOKE_ALL_OK"
