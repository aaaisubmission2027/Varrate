#!/bin/bash
#SBATCH --job-name=ruler_gen_probe
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=cpu-interactive
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# F4 FEASIBILITY PROBE (decides whether follow-up F4 is worth building at all).
# the ablation branch's EMPIRICAL_FOLLOWUPS.md records 16.4 MINUTES to generate 2 samples at 4096 tokens.
# Taken at face value that extrapolates to ~96 GPU-free CPU-hours for that configured sweep
# (NUM_SAMPLES=60 x 4 tasks x 3 lengths = 720 samples, at 8-32x the context length) -- which would
# make F4 infeasible. But most of that 16.4 min is plausibly ONE-TIME setup (essay corpus load,
# tokenizer init) rather than per-sample cost. This probe separates the two by timing
#   n=2 and n=8 at 32768, same task
# and reporting the implied fixed cost + marginal per-sample cost, then extrapolating the real sweep.
#
# RUN THIS ON THE LOGIN NODE:  bash scripts/probe_ruler_gen_timing.sh
# The SBATCH header above is vestigial -- this account (bdjd-delta-gpu) is GPU-type, and SLURM rejects
# CPU-partition jobs from it ("Jobs requesting no GPU resources must be submitted under CPU type
# accounts"). Submitting to a GPU partition instead would burn GPU-hours on pure CPU text assembly
# (the allocation has ~260 GPU-hours left), and compute nodes here frequently have no outbound
# network, which this step needs (git clone + corpus downloads). So the login node is both the only
# and the correct option -- which is what the ablation branch's own setup script says too.
#
# Isolation (audit F4-6): RULER's generator needs nltk/tenacity/wonderwords/html2text/beautifulsoup4,
# which this project's env does not otherwise use. They go into a THROWAWAY venv, never into the
# shared pytorch_fresh env that every verified number in this project depends on.
# Pinning (audit F4-5): RULER is cloned at a PINNED commit, recorded in the log for reproducibility.
set -e
RULER_COMMIT="${RULER_COMMIT:-}"      # empty -> pin to whatever HEAD is now and PRINT it loudly
PROBE=/path/to/team_workdir/ruler_probe
RULER_HOME="$PROBE/RULER"
VENV="$PROBE/venv"
DATA="$PROBE/data"
mkdir -p "$PROBE"

echo "=== 0. isolated venv (never touches pytorch_fresh) ==="
if [ ! -x "$VENV/bin/python" ]; then
  /path/to/team_workdir/miniconda3/envs/pytorch_fresh/bin/python -m venv "$VENV"
fi
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet nltk tenacity wonderwords html2text beautifulsoup4 transformers || {
  echo "PROBE_FAILED: pip install blocked (cluster policy?) -- pre-install these 6 packages manually"; exit 1; }
echo "  venv ready: $("$VENV/bin/python" -V)"

# nltk's __init__ imports a corpus reader needing sqlite3; shim only if that import actually fails.
if ! "$VENV/bin/python" -c "import nltk" 2>/dev/null; then
  SHIM=$(mktemp -d); : > "$SHIM/sqlite3.py"; export PYTHONPATH="$SHIM:${PYTHONPATH:-}"
  echo "  (shimmed a broken sqlite3 binding for nltk)"
fi
"$VENV/bin/python" -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)" || true

echo "=== 1. clone RULER at a PINNED commit (audit F4-5) ==="
if [ ! -d "$RULER_HOME/.git" ]; then
  git clone --quiet https://github.com/hsiehjackson/RULER "$RULER_HOME" || {
    echo "PROBE_FAILED: cannot reach github.com from a compute node -- run the clone where network is available"; exit 1; }
fi
if [ -n "$RULER_COMMIT" ]; then git -C "$RULER_HOME" checkout --quiet "$RULER_COMMIT"; fi
PINNED=$(git -C "$RULER_HOME" rev-parse HEAD)
echo "  RULER pinned at: $PINNED   <-- record this in any F4 rerun"

SCRIPTS="$RULER_HOME/scripts"
[ -d "$SCRIPTS/data" ] || { echo "PROBE_FAILED: RULER layout changed (no scripts/data)"; exit 1; }

echo "=== 2. source corpora (PaulGraham essays; qa_1 needs SQuAD but this probe uses niah only) ==="
cd "$SCRIPTS/data/synthetic/json/"
[ -f PaulGrahamEssays.json ] || "$VENV/bin/python" download_paulgraham_essay.py || {
  echo "PROBE_FAILED: essay download blocked"; exit 1; }
ls -la PaulGrahamEssays.json | sed 's/^/  /'
cd "$SCRIPTS"

echo "=== 3. TIMED generation: n=2 then n=8 at 32768 (same task) ==="
gen () {  # $1=n  $2=outdir
  local t0=$SECONDS
  "$VENV/bin/python" data/prepare.py --save_dir "$2" --benchmark synthetic --task niah_single_1 \
    --tokenizer_path meta-llama/Llama-3.1-8B-Instruct --tokenizer_type hf \
    --max_seq_length 32768 --model_template_type base --num_samples "$1" >/dev/null 2>&1 \
    || { echo "PROBE_FAILED: prepare.py errored at n=$1"; exit 1; }
  echo $((SECONDS - t0))
}
export HF_HOME=/path/to/team_workdir/hf_cache
T2=$(gen 2 "$DATA/n2")
echo "  n=2  at 32K: ${T2}s"
T8=$(gen 8 "$DATA/n8")
echo "  n=8  at 32K: ${T8}s"

echo "=== 4. decompose fixed vs marginal cost and extrapolate ==="
python3 - "$T2" "$T8" <<'EOF'
import sys
t2, t8 = float(sys.argv[1]), float(sys.argv[2])
marg = max(0.0, (t8 - t2) / 6.0)          # 6 extra samples between n=2 and n=8
fixed = max(0.0, t2 - 2 * marg)
print(f"  fixed setup cost   ~ {fixed/60:.1f} min per prepare.py invocation")
print(f"  marginal per sample~ {marg:.1f} s  at 32K")
# that configured sweep: 60 samples x 4 tasks x 3 lengths, one invocation per (task,length)
inv = 4 * 3
# assume marginal scales linearly with context length relative to 32K
scale = {32768: 1.0, 65536: 2.0, 131072: 4.0}
tot = 0.0
for L, s in scale.items():
    tot += 4 * (fixed + 60 * marg * s)     # 4 tasks at this length
print(f"  -> that configured sweep (60 samples x 4 tasks x 3 lengths, {inv} invocations):")
print(f"     estimated {tot/3600:.1f} CPU-hours (assumes marginal cost scales linearly with length)")
verdict = "FEASIBLE" if tot < 6*3600 else ("BORDERLINE" if tot < 24*3600 else "INFEASIBLE as configured")
print(f"     VERDICT: {verdict}")
if tot >= 6*3600:
    for n in (20, 10, 5):
        t = sum(4*(fixed + n*marg*s) for s in scale.values())
        print(f"     at NUM_SAMPLES={n}: {t/3600:.1f} CPU-hours")
EOF

echo "=== 5. sanity-check the generated data actually parses the way F4's loader expects ==="
python3 - "$DATA/n8" <<'EOF'
import glob, json, sys
fs = glob.glob(f"{sys.argv[1]}/**/*.jsonl", recursive=True)
assert fs, f"no jsonl written under {sys.argv[1]}"
r = json.loads(open(fs[0]).readline())
print(f"  {fs[0].split('/')[-3:]}")
print(f"  keys: {sorted(r)}")
for k in ("input", "outputs"):
    assert k in r, f"missing '{k}' -- F4's load_local_ruler reads these directly"
print(f"  input chars={len(r['input'])}  outputs={r['outputs']}")
print(f"  input tail: {r['input'][-90:]!r}")
print("  OK the local loader's assumed schema (input/outputs) holds")
EOF
echo "RULER_GEN_PROBE_DONE"
