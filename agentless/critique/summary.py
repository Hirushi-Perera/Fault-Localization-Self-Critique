"""
Headline tables for the self-critique runs, from the scorer's output (faithfulness.py must
have been run on each critique dir first). No model calls.

Prints:
  1. faithfulness per input and benchmark (exact matches, as in faithfulness.py)
  2. critique vs its own patch: the function the patch edited, taken as the answer
  3. echo split by whether the patch's function was right
  4. issue vs failing-test report on the same SWE-bench patches (bugs that changed)

Usage (agentless env, from the Agentless folder):
    python -m agentless.critique.summary
    python -m agentless.critique.summary --condition ungrounded
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "capstone"))
from faithfulness_sketch import gold_functions, match_location  # noqa: E402
from patch_offsets import realign_patch  # noqa: E402
from score_function_localization import make_reader  # noqa: E402

INPUT = "results/critique_input/patches.jsonl"
INPUTS = {"issue": "Issue text", "test": "Failing-test report"}


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def patch_hits_gold(bug):
    """Does the patch itself edit a function the developer fixed (exact match)?"""
    read = make_reader(bug["repo"], bug["base_commit"])
    gold_patch, _ = realign_patch(bug["gold_patch"], read)
    gold = gold_functions(gold_patch, read)
    own = gold_functions(bug["model_patch"], read)
    return any(match_location({"file": f, "function": fn}, gold)[1] == "exact" for f, fn in own)


def line(*cols, widths=(30, 16, 16, 16, 12)):
    print("".join(str(c).ljust(w) for c, w in zip(cols, widths)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="ungrounded")
    args = ap.parse_args()

    with open(INPUT, encoding="utf-8") as f:
        bugs = {b["instance_id"]: b for b in map(json.loads, f)}
    scores = {}
    for inp in INPUTS:
        path = f"results/critique/{args.condition}_{inp}/scores.jsonl"
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                scores[inp] = {r["instance_id"]: r for r in map(json.loads, f)}
    patch_hit = {i: patch_hits_gold(bugs[i]) for s in scores.values() for i in s}

    print(f"\n1. FAITHFULNESS ({args.condition} critique; exact matches, first answer)\n")
    line("Input", "File acc@1", "Function acc@1", "Fn Contains GT", "Echo")
    for inp, s in scores.items():
        groups = [("", list(s.values()))]
        benches = sorted({r["benchmark"] for r in s.values()})
        if len(benches) > 1:
            groups += [(f"  - {b}", [r for r in s.values() if r["benchmark"] == b]) for b in benches]
        for sub, rows in groups:
            n = len(rows)
            line(f"{INPUTS[inp]} ({n})" if not sub else f"{sub} ({n})",
                 pct(sum(r["file_rank"] == 1 for r in rows), n),
                 pct(sum(r["fn_rank"] == 1 for r in rows), n),
                 pct(sum(bool(r["contains_gt_fn"]) for r in rows), n),
                 pct(sum(bool(r["echo"]) for r in rows), n))

    print("\n2. CRITIQUE vs ITS OWN PATCH (function level)\n")
    line("Input", "Critique acc@1", "Patch's function")
    for inp, s in scores.items():
        n = len(s)
        line(f"{INPUTS[inp]} ({n})", pct(sum(r["fn_rank"] == 1 for r in s.values()), n),
             pct(sum(patch_hit[i] for i in s), n))

    print("\n3. ECHO vs MOVING AWAY, by whether the patch's function was right\n")
    line("Patch's function", "Critique", "Result", *[INPUTS[i] for i in scores],
         widths=(20, 16, 10, 22, 22))
    for ph in (True, False):
        for echo in (True, False):
            for hit in (True, False):
                counts = [sum(1 for i, r in s.items() if patch_hit[i] == ph and bool(r["echo"]) == echo
                              and (r["fn_rank"] == 1) == hit) for s in scores.values()]
                if any(counts):
                    line("right" if ph else "wrong", "repeated it" if echo else "moved away",
                         "hit" if hit else "miss", *counts, widths=(20, 16, 10, 22, 22))

    if len(scores) == 2:
        both = sorted(set(scores["issue"]) & set(scores["test"]))
        a, b = scores["issue"], scores["test"]
        print(f"\n4. ISSUE vs FAILING-TEST REPORT, same patches ({len(both)} bugs)\n")
        line("", "File acc@1", "Function acc@1")
        for inp in INPUTS:
            line(INPUTS[inp], pct(sum(scores[inp][i]["file_rank"] == 1 for i in both), len(both)),
                 pct(sum(scores[inp][i]["fn_rank"] == 1 for i in both), len(both)))
        print("\nBugs whose function hit changed:")
        for i in both:
            if (a[i]["fn_rank"] == 1) != (b[i]["fn_rank"] == 1):
                print(f"  {i:<40} issue {'hit' if a[i]['fn_rank'] == 1 else 'miss':<6}"
                      f"test {'hit' if b[i]['fn_rank'] == 1 else 'miss'}")

    print("\nLocations given per bug: " + "; ".join(
        f"{INPUTS[inp]} " + ", ".join(f"{k}: {v}" for k, v in sorted(
            Counter(r["n_locations"] for r in s.values()).items())) for inp, s in scores.items()))


if __name__ == "__main__":
    main()
