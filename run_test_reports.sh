#!/usr/bin/env bash
# Build the AutoFL-style failing-test reports for every bug in the 244-bug RQ1 set that does
# not have one yet (datasets/swebench_noissue/test.jsonl), in batches:
#   1. no-op predictions -> SWE-bench harness runs the FAIL_TO_PASS tests on the buggy code
#   2. swebench_to_failing_test.py replays them and writes the reports (merged into test.jsonl)
#   3. the batch's instance images are deleted, so the disk does not fill up
# Safe to stop and re-run: bugs already tried are listed in tried_reports.txt and skipped.
# REPLAY=1: retry every bug still without a report, skipping the harness (its logs are kept);
# only the replay step runs, which pulls each bug's image again.
#
# Run inside WSL with Docker Desktop running:
#   bash /mnt/c/Users/USER/Documents/IIT/4thYear/FYP/Agentless/run_test_reports.sh
set -u
AG=/mnt/c/Users/USER/Documents/IIT/4thYear/FYP/Agentless
PY=~/swe/bin/python
BATCH=${BATCH:-20}
WORKERS=${WORKERS:-2}
REPLAY=${REPLAY:-0}
RUN_ID=buggy_main
cd ~/swebench_runs || exit 1
export REPLAY
touch tried_reports.txt

docker info >/dev/null 2>&1 || { echo "Docker is not running - start Docker Desktop first"; exit 1; }

todo=$($PY - "$AG" <<'EOF'
import csv, json, os, sys
ag = sys.argv[1]
have = {json.loads(l)["instance_id"] for l in open(f"{ag}/datasets/swebench_noissue/test.jsonl", encoding="utf-8") if l.strip()}
tried = set() if os.environ.get("REPLAY") == "1" else set(open("tried_reports.txt").read().split())
ids = [r["instance_id"] for r in csv.DictReader(open(f"{ag}/../capstone/swebench_faithfulness_2way.csv", encoding="utf-8"))]
assert len(ids) == 244, len(ids)
# sorted, so each batch holds bugs of the same project and shares downloaded image layers
print(" ".join(sorted(i for i in ids if i not in have and i not in tried)))
EOF
)
set -- $todo
echo "$# bugs still need a report (batches of $BATCH)"

while [ $# -gt 0 ]; do
  batch=("${@:1:$BATCH}")
  shift $(( $# < BATCH ? $# : BATCH ))
  echo "=== $(date '+%d %b %H:%M')  batch of ${#batch[@]}  ($# left after this)"
  if [ "$REPLAY" != 1 ]; then
  $PY make_noop_preds.py preds_main.jsonl "${batch[@]}"
  $PY -m swebench.harness.run_evaluation --dataset_name SWE-bench/SWE-bench_Verified \
      --predictions_path preds_main.jsonl --max_workers "$WORKERS" --run_id "$RUN_ID" \
      2>&1 | tail -3
  # stop (without marking the batch as tried) if the harness itself failed to start
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "!! harness failed - stopping, batch NOT marked as tried"; exit 1; fi
  fi
  (cd "$AG" && $PY -u swebench_to_failing_test.py --logs ~/swebench_runs/logs/run_evaluation \
      --out datasets/swebench_noissue "${batch[@]}") 2>&1 | grep -E "^(OK|!!|   |[0-9]+ bug)"
  printf '%s\n' "${batch[@]}" >> tried_reports.txt
  for i in "${batch[@]}"; do
    docker rmi -f "sweb.eval.x86_64.${i//__/_1776_}:latest" "swebench/sweb.eval.x86_64.${i//__/_1776_}:latest" >/dev/null 2>&1
  done
  docker image prune -f >/dev/null 2>&1
done
echo "done - see the OK / !! lines above; !! bugs have no report"
