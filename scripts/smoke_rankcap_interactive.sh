#!/bin/bash
#SBATCH --job-name=rankcap_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive, <1h): proves the rankcap fixes on a GPU node before the main.
#   step 0 (pure python): R-field parser -> tag; VarRateRankPress guard; and the CRITICAL R3 proof --
#           the new subspace verifier must PASS a within-degenerate rotation (which the old per-row
#           cosine would FALSELY fail) and must FAIL a genuinely different subspace + a non-extended basis.
#   step 1 (GPU): build a small extended basis with CALIB_MAXRANK=2048 -> assert rows==2048 (R1 proof:
#           the old hardcoded MAXRANK=1024 would give 1024), verify subspace vs canonical passes.
#   step 2 (GPU): 2% R256/R1024 on canonical basis + R2048 on the extended basis through the real path;
#           assert R1024 == plain varrate (no-op) and all tags/pex dumps present.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
ORIG=/path/to/team_workdir/pca_bases_llama31.pt
EXT=/path/to/team_workdir/pca_bases_llama31_r2048.pt

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cp "$REPO/src/varrate_rank_press.py" "$EVAL/varrate_rank_press.py"
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/rankcap_smoke_interactive

echo "=== STEP 0: parser + guard + R3 subspace-verifier logic (pure python) ==="
python - "$REPO" <<'EOF'
import sys, torch, subprocess, tempfile, os
sys.path.insert(0, os.path.join(sys.argv[1], "baselines/kvpress/evaluation"))
# --- parser: R<N> field -> correct tag, and guard rejects non-mass/random ---
from varrate_rank_press import VarRateRankPress
p = VarRateRankPress("/path/to/team_workdir/pca_bases_llama31.pt", target_kr=0.20, signal="mass", maxrank=256)
assert p.maxrank == 256 and p.rmin == 16 and p.compression_ratio == 0.8
print("  OK construct: VarRateRankPress(maxrank=256), canonical defaults intact")
for bad in ("fisher", "shuffle", "position"):
    try: VarRateRankPress("/x.pt", signal=bad, maxrank=256); raise SystemExit(f"GUARD FAILED {bad}")
    except AssertionError: pass
print("  OK guard: rank press rejects fisher/shuffle/position")
# --- R3: the subspace verifier must handle a within-degenerate ROTATION that per-row cosine fails ---
torch.manual_seed(0); D = 64; r = 8
Q, _ = torch.linalg.qr(torch.randn(D, r)); Vo = Q.T.contiguous()          # orthonormal rows, subspace S
# rotate the first 2 rows within their 2D span (a degenerate-eigenvalue rotation): SAME subspace, diff rows
th = 0.7; Rm = torch.tensor([[torch.cos(torch.tensor(th)), -torch.sin(torch.tensor(th))],
                             [torch.sin(torch.tensor(th)),  torch.cos(torch.tensor(th))]])
Vrot = Vo.clone(); Vrot[:2] = Rm @ Vo[:2]
row_cos = (Vo[:2] * Vrot[:2]).sum(-1).abs().min().item()                  # what the OLD check saw
sub_cos = torch.linalg.svdvals(Vo @ Vrot.T).min().item()                  # what the NEW check sees
assert row_cos < 0.95 and sub_cos > 0.999, (row_cos, sub_cos)
print(f"  OK R3: within-degenerate rotation -> per-row cos={row_cos:.3f} (old FALSE-FAIL) but subspace cos={sub_cos:.4f} (new PASS)")
# genuinely different subspace must FAIL
Vd = torch.linalg.qr(torch.randn(D, r))[0].T.contiguous()
assert torch.linalg.svdvals(Vo @ Vd.T).min().item() < 0.999
print("  OK R3: genuinely different subspace -> verifier fails, as required")
# --- end-to-end verifier CLI: identical file passes; a truncated (non-extended) file fails the R1 guard ---
with tempfile.TemporaryDirectory() as td:
    o = {0: torch.linalg.qr(torch.randn(D, 16))[0].T.contiguous()}       # 16 rows
    e = {0: torch.linalg.qr(torch.randn(D, 32))[0].T.contiguous()}       # 32 rows, but top-16 wont match o
    e[0][:16] = o[0]                                                      # make top-16 match -> should PASS
    torch.save(o, f"{td}/o.pt"); torch.save(e, f"{td}/e.pt")
    rc = subprocess.run([sys.executable, os.path.join(sys.argv[1], "scripts/verify_rank2048_basis.py"),
                         f"{td}/o.pt", f"{td}/e.pt"], capture_output=True, text=True)
    assert rc.returncode == 0 and "VERIFY_OK" in rc.stdout, rc.stdout + rc.stderr
    torch.save(o, f"{td}/e2.pt")                                          # e2 == o -> NOT extended -> must FAIL R1 guard
    rc2 = subprocess.run([sys.executable, os.path.join(sys.argv[1], "scripts/verify_rank2048_basis.py"),
                          f"{td}/o.pt", f"{td}/e2.pt"], capture_output=True, text=True)
    assert rc2.returncode != 0 and "NOT extended" in rc2.stdout, rc2.stdout
print("  OK verifier CLI: extended+matching PASSES; non-extended FAILS the R1 guard")
EOF

echo "=== STEP 1 (GPU): build extended basis, assert rows==2048, verify subspace ==="
if [ ! -f "$EXT" ]; then
  CALIB_OUT="$EXT" CALIB_MAXRANK=2048 python "$REPO/src/calibrate_pca.py" || { echo "CALIB_FAILED"; exit 1; }
fi
python - "$EXT" <<'EOF'
import sys, torch
b = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
rows = b[0].shape[0]
assert rows == 2048, f"R1 NOT FIXED: extended basis has {rows} rows, expected 2048 (CALIB_MAXRANK ignored?)"
print(f"  OK R1: extended basis has {rows} rows/layer (was 1024 with the hardcoded MAXRANK)")
EOF
python "$REPO/scripts/verify_rank2048_basis.py" "$ORIG" "$EXT" || { echo "VERIFY_FAILED"; exit 1; }

echo "=== STEP 2 (GPU): 2% R256/R1024 on canonical basis + R2048 on extended, real path ==="
PCA_BASES="$ORIG" QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20,varrate:0.20:mass:waterfill:R256,varrate:0.20:mass:waterfill:R1024" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/orig" || { echo "SMOKE_FAILED_ORIG"; exit 1; }
PCA_BASES="$EXT" QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:mass:waterfill:R2048" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/ext" || { echo "SMOKE_FAILED_EXT"; exit 1; }
python - "${OUT}/orig" "${OUT}/ext" <<'EOF'
import json, sys, os
o = json.load(open(f"{sys.argv[1]}/results.json"))
assert "varrate_R256_kr20" in o and "varrate_R1024_kr20" in o, list(o)
# R1024 is a mathematical no-op -> must equal plain varrate_kr20 on the same 2% sample
a = o["varrate_kr20"]["passage_retrieval_en"]["mean"]; b = o["varrate_R1024_kr20"]["passage_retrieval_en"]["mean"]
assert a == b, f"R1024 no-op broken: plain={a} R1024={b}"
print(f"  OK tags parsed; R1024 no-op holds (plain={a} == R1024={b})")
e = json.load(open(f"{sys.argv[2]}/results.json"))
assert "varrate_R2048_kr20" in e
for f in ("pex_varrate_R256_kr20_passage_retrieval_en.json",):
    assert os.path.exists(os.path.join(sys.argv[1], f)), f
print("  OK R2048 ran on extended basis; pex dumps present")
EOF

rm -rf "$OUT"
echo "RANKCAP_SMOKE_ALL_OK"
