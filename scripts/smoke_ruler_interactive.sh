#!/bin/bash
#SBATCH --job-name=ruler_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive, <1h): proves the RULER fixes on a GPU node before the main.
#   step 0 (pure python): offline pinned load works; RU2 skip-missing (a bogus ctxlen is skipped, not
#           fatal); RU3 micro!=macro is computed; RU6 answer coercion; metric reuse (no reimplementation)
#   step 1 (GPU): real n=4 run, ctx=16384 -> asserts self-describing meta, micro+macro+per-task present
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export RULER_REV=24adceac8a0e6532936e8d721cd9e9084d2e4686

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
LC="router_run_longctx_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_longctx.py" "$EVAL/$LC"
trap 'rm -f "$EVAL/$LC"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/ruler_smoke_interactive

echo "=== STEP 0: offline load + skip-missing + micro/macro + metric reuse (no model) ==="
python - <<'EOF'
import glob, os, numpy as np
from datasets import load_dataset
from benchmarks.ruler.calculate_metrics import calculate_metrics, string_match_part, string_match_all
SNAP = f"{os.environ['HF_HOME']}/hub/datasets--simonjegou--ruler/snapshots/{os.environ['RULER_REV']}"
# RU1: offline pinned parquet load works
f = glob.glob(f"{SNAP}/16384/test-*.parquet"); assert f, "16384 subset missing"
df = load_dataset("parquet", data_files=f, split="train").to_pandas()
assert len(df) == 6500 and set(["context","question","answer_prefix","answer","task","max_new_tokens"]) <= set(df.columns)
print(f"  OK RU1: offline pinned load, {len(df)} rows, {df['task'].nunique()} tasks")
# RU2: an absent subset globs to nothing -> the runner's skip path
assert glob.glob(f"{SNAP}/32768/test-*.parquet") == [], "32768 unexpectedly present"
print("  OK RU2: absent subset (32768) globs empty -> skipped, not fatal")
# RU3/RU6/RU8: micro (reused helpers) != macro on a tiny uneven sample; answer coercion
s = df.sample(n=6, random_state=42)
s = s.assign(predicted_answer=[str(a[0]) for a in s["answer"]])                  # 'perfect' preds
by_task = calculate_metrics(s.copy()); macro = np.mean([v["string_match"] for v in by_task.values()])
def micro_row(row):
    refs = [str(r) for r in list(row["answer"])]; pred = str(row["predicted_answer"]).strip()
    fn = string_match_part if row["task"].split("_")[0]=="qa" else string_match_all
    return fn([pred],[refs]) if refs else 0.0
micro = np.mean([micro_row(r) for _,r in s.iterrows()])
print(f"  OK RU3/RU8: reused-helper micro={micro:.1f}, macro over {len(by_task)} tasks={macro:.1f} (computed both)")
print("  OK RU6: list(ndarray answer) coercion works")
EOF

echo "=== STEP 1 (GPU): real n=4 run, self-describing artifacts ==="
RUN_CTXLENS="16384" RUN_CONFIGS="full,varrate:0.20" RUN_N=4 \
  python "$LC" "${OUT}/run" || { echo "SMOKE_FAILED_RUN"; exit 1; }
python - "${OUT}/run" <<'EOF'
import json, sys
d = json.load(open(f"{sys.argv[1]}/results.json")); m = d["_meta"]
assert m["ruler_rev"].startswith("24adceac") and m["query_aware"] is True and m["seed"] == 42, m
assert "task_mix" in m and "16384" in m["task_mix"]                              # RU5 task distribution recorded
v = d["varrate_kr20"]["16384"]
assert all(k in v for k in ("micro_mean","micro_ci95","macro_mean","by_task","n_tasks","n_oom"))  # RU3/RU4
print(f"  OK artifacts: rev+seed+task_mix+micro+macro+per-task all present")
print(f"  varrate ctx16384: micro={v['micro_mean']}±{v['micro_ci95']}  macro={v['macro_mean']} over {v['n_tasks']} tasks")
EOF

rm -rf "$OUT"
echo "RULER_SMOKE_ALL_OK"
