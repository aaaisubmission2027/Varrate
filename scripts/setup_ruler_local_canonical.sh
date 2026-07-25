#!/bin/bash
# Review follow-up F4, step 1/2: generate RULER data LOCALLY at 32K/65K/128K, closing the gap
# App. app:ruler documents ("the HF mirror does not host 32768/65536/131072-token subsets at all" --
# verified: simonjegou/ruler hosts only 4096/8192/16384). RULER's own generator spans 4K-128K.
#
# RUN ON THE LOGIN NODE:  bash scripts/setup_ruler_local_canonical.sh
# It needs outbound network (git clone + corpus downloads) which compute nodes here often lack, it is
# pure CPU, and this allocation is GPU-type so SLURM refuses CPU-partition jobs from it anyway.
#
# MEASURED COST (probe, 2026-07-25): ~28s for n=2 @32K, ~27s for n=8 @32K, ~33s for n=8 @128K -- i.e.
# essentially all fixed setup, marginal <1s/sample, 128K barely dearer than 32K. The whole sweep
# (4 tasks x 3 lengths = 12 invocations) is ~6-18 minutes. the ablation branch's doc reports "16.4 minutes
# for 2 samples at 4096", which was almost certainly one-time setup (the essay download alone is ~62s,
# plus first-use tokenizer fetch) rather than per-sample cost.
#
# *** THE CRITICAL FIX (found by the probe) ***
# RULER's prepare.py shells out to data/synthetic/<task>.py with a BARE `python`, and when that
# subprocess dies it still prints a success line and EXITS 0:
#     Error output: ModuleNotFoundError: No module named 'wonderwords'
#     Prepare niah_single_1 with lines: 2 to .../validation.jsonl
#     Used time: 0.0 minutes                       <- exit 0, wrote NOTHING
# So exit status is not evidence of success. This script (a) puts the isolated venv first on PATH so
# the subprocess resolves the right interpreter, and (b) ASSERTS a non-empty jsonl after every single
# invocation. the ablation branch's setup script does neither and would silently produce no data.
#
# Isolation: RULER's generator needs 5 packages this project does not otherwise use. They go into a
# throwaway venv, never into the shared pytorch_fresh env that every verified number depends on.
# Pinning: RULER is checked out at a pinned commit (upstream is unpinned and has already drifted once
# -- it is what broke kvpress's vendored get_dataframe()).
set -e
RULER_COMMIT="${RULER_COMMIT:-c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a}"   # pinned by the probe
BASE="${RULER_BASE:-/path/to/team_workdir/ruler_local}"
RULER_HOME="$BASE/RULER"; VENV="$BASE/venv"
DATA="${RULER_DATA_DIR:-$BASE/data}"
TOKENIZER="${RULER_TOKENIZER:-meta-llama/Llama-3.1-8B-Instruct}"
TASKS=(niah_single_1 niah_multikey_1 niah_multivalue qa_1)
SEQ_LENGTHS=(32768 65536 131072)
NUM_SAMPLES="${RULER_NUM_SAMPLES:-60}"
mkdir -p "$BASE"
export HF_HOME=/path/to/team_workdir/hf_cache

echo "=== 0. isolated venv (--system-site-packages: inherits torch/transformers from pytorch_fresh, "
echo "       so only the 5 generator-only packages are installed here; base env is never mutated) ==="
if [ ! -x "$VENV/bin/python" ]; then
  /path/to/team_workdir/miniconda3/envs/pytorch_fresh/bin/python -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/pip" install --quiet nltk tenacity wonderwords html2text beautifulsoup4 || {
  echo "SETUP_FAILED: pip install blocked"; exit 1; }
if ! "$VENV/bin/python" -c "import nltk" 2>/dev/null; then      # only if this Python's sqlite3 is broken
  SHIM=$(mktemp -d); : > "$SHIM/sqlite3.py"; export PYTHONPATH="$SHIM:${PYTHONPATH:-}"
  echo "  (shimmed a broken sqlite3 binding so nltk imports; RULER only uses sent_tokenize)"
fi
"$VENV/bin/python" -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)" || true
export PATH="$VENV/bin:$PATH"                                    # <-- so prepare.py's bare `python` is THIS one
echo "  subprocess python: $(which python)"

echo "=== 1. RULER at the pinned commit ==="
[ -d "$RULER_HOME/.git" ] || git clone --quiet https://github.com/hsiehjackson/RULER "$RULER_HOME"
git -C "$RULER_HOME" checkout --quiet "$RULER_COMMIT"
echo "  RULER pinned at $(git -C "$RULER_HOME" rev-parse HEAD)"

echo "=== 2. source corpora ==="
cd "$RULER_HOME/scripts/data/synthetic/json/"
[ -f PaulGrahamEssays.json ] || python download_paulgraham_essay.py    # writes PaulGrahamEssays.json
# qa_1 is SQuAD-based; fetch it directly rather than RULER's download_qa_dataset.sh, which also tries
# HotpotQA's original host (unreachable in testing, ~2min of retries) that this task subset never needs.
[ -f squad.json ] || wget -q https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -O squad.json
ls -la PaulGrahamEssays.json squad.json | sed 's/^/  /'
cd "$RULER_HOME/scripts"

echo "=== 3. generate (asserting real output after EVERY invocation) ==="
fail=0
for L in "${SEQ_LENGTHS[@]}"; do
  for T in "${TASKS[@]}"; do
    OUTD="$DATA/$L"
    t0=$SECONDS
    python data/prepare.py --save_dir "$OUTD" --benchmark synthetic --task "$T" \
      --tokenizer_path "$TOKENIZER" --tokenizer_type hf --max_seq_length "$L" \
      --model_template_type base --num_samples "$NUM_SAMPLES" >/tmp/ruler_gen_$$.log 2>&1 || true
    n=$(cat "$OUTD/$T"/*.jsonl 2>/dev/null | wc -l)
    if [ "$n" -lt 1 ]; then                                      # exit code is NOT trustworthy here
      echo "  FAILED task=$T len=$L : no rows written. prepare.py said:"; tail -5 /tmp/ruler_gen_$$.log | sed 's/^/      /'
      fail=1
    else
      echo "  ok task=$T len=$L : $n rows in $((SECONDS-t0))s"
    fi
  done
done
rm -f /tmp/ruler_gen_$$.log
[ "$fail" = "0" ] || { echo "SETUP_FAILED: at least one (task,length) produced no data"; exit 1; }

echo "=== 4. schema check (what the eval loader relies on) ==="
python3 - "$DATA" <<'EOF'
import glob, json, sys
fs = sorted(glob.glob(f"{sys.argv[1]}/*/*/*.jsonl"))
r = json.loads(open(fs[0]).readline())
need = {"input", "outputs", "answer_prefix"}
assert need <= set(r), f"missing {need - set(r)} -- RULER schema changed, check the pin"
print(f"  {len(fs)} jsonl files; keys={sorted(r)}")
print(f"  answer_prefix present and NON-EMPTY: {bool(r['answer_prefix'].strip())}  -> the eval loader must USE it")
print(f"  token_position_answer available: {'token_position_answer' in r}  -> exact needle position")
EOF
echo "RULER_LOCAL_SETUP_DONE -- data at $DATA/{32768,65536,131072}/<task>/*.jsonl"
