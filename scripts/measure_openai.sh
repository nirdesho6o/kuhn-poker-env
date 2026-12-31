#!/usr/bin/env bash
# Exact exploitability of several OpenAI models, one JSON per model in results/openai/<effort>/.
# Needs OPENAI_API_KEY. Finished models are skipped, so it is safe to stop and rerun.
#   bash scripts/measure_openai.sh          full run
#   EFFORT=medium MAX_TOKENS=16000 bash scripts/measure_openai.sh   more reasoning
#   SAMPLES=2 OUT=/tmp/try bash scripts/measure_openai.sh   cheap trial
set -uo pipefail
cd "$(dirname "$0")/.."
: "${OPENAI_API_KEY:?set OPENAI_API_KEY first}"
EFFORT=${EFFORT:-low}; MAX_TOKENS=${MAX_TOKENS:-4000}
OUT=${OUT:-results/openai/$EFFORT}; SAMPLES=${SAMPLES:-64}; CONCURRENCY=${CONCURRENCY:-8}
BASE_URL=${BASE_URL:-https://api.openai.com/v1}
mkdir -p "$OUT"
run() {  # model, then extra flags
  local model=$1; shift
  local f="$OUT/$model.json"
  [ -s "$f" ] && { echo "skip $model (done)"; return; }
  echo "running $model ..."
  if python3 -m kuhn_fp.measure --base-url "$BASE_URL" --model "$model" --samples "$SAMPLES" \
      --concurrency "$CONCURRENCY" --keep-raw 100000 "$@" > "$f.part"; then
    mv "$f.part" "$f"
    python3 - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); lo, hi = d["exploitability_ci95"]; u = d["usage"]
prices = {"gpt-6-luna": (0.1, 0.5), "gpt-6.1-terra": (1, 5), "gpt-6.2-sol": (2, 10), "gpt-6.3-astra": (8, 40)}
p = prices.get(d["model"])  # USD per 1M tokens in, out; OpenAI's list prices on 2027-01-01
cost = f", about ${(u['prompt_tokens'] * p[0] + u['completion_tokens'] * p[1]) / 1e6:.2f}" if p else ""
print(f"  exploitability {d['exploitability']:.3f} [{lo:.3f}, {hi:.3f}], illegal {d['illegal_rate']:.1%}, "
      f"tokens in {u['prompt_tokens']:,} out {u['completion_tokens']:,}{cost}")
PY
  else
    rm -f "$f.part"; echo "  $model FAILED (see the last error line above)"
  fi
}
# Default list, cheapest first. Name models to run others: bash scripts/measure_openai.sh gpt-6.3-astra
[ $# -gt 0 ] || set -- gpt-6-luna gpt-6.1-terra gpt-6.2-sol
for m in "$@"; do
  case $m in
    gpt-4*) run "$m" ;;
    *) run "$m" --reasoning-effort "$EFFORT" --max-tokens "$MAX_TOKENS" ;;  # reasoning models
  esac
done
