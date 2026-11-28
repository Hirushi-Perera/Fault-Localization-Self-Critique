"""
Is a difference between two conditions real? Paired tests on the scorer's output
(faithfulness.py must have been run first). No model calls.

Each side of a comparison is a critique dir (results/critique/<condition>_<input>) or
"patch:<critique dir>" = the function the patch itself edited, for the bugs in that dir.
Only bugs present on both sides are compared (paired: same bugs, hit / miss each).

For each comparison it prints:
    rates      hit rate on each side, with a 95% Wilson confidence interval
    McNemar    test on the bugs that flipped (b: only A hit, c: only B hit). Each bug is run
               once, so McNemar is the right test (Dietterich 1998). Mid-p is the headline
               (Mohammadi et al. 2019: the exact test is too conservative); exact p shown too
    bootstrap  95% CI of the difference (B - A, percentage points): resample the bugs with
               replacement 10,000 times (fixed seed) and take the 2.5th / 97.5th percentiles
--by repeats the comparison inside each benchmark / bug type / patch layer (robustness:
does the difference point the same way in every slice?).

Usage (agentless env, from the Agentless folder):
    python -m agentless.critique.stats                       # the RQ1 comparisons
    python -m agentless.critique.stats --a results/critique/ungrounded_test \
        --b results/critique/grounded_test --by category     # e.g. RQ2 later
    python -m agentless.critique.stats --level file          # file-level hits instead
"""
import argparse
import json
import os
import random
from math import comb, sqrt

from agentless.critique.summary import patch_hits_gold

INPUT = "results/critique_input/patches.jsonl"
RQ1 = [("patch:results/critique/ungrounded_issue", "results/critique/ungrounded_issue"),
       ("patch:results/critique/ungrounded_test", "results/critique/ungrounded_test"),
       ("results/critique/ungrounded_issue", "results/critique/ungrounded_test")]
BOOT, SEED = 10000, 0


def load(side, level, bugs):
    """-> {instance_id: (hit, score row)}"""
    path = side.split(":", 1)[-1]
    with open(os.path.join(path, "scores.jsonl"), encoding="utf-8") as f:
        rows = {r["instance_id"]: r for r in map(json.loads, f)}
    if side.startswith("patch:"):
        return {i: (patch_hits_gold(bugs[i]), r) for i, r in rows.items()}
    key = "fn_rank" if level == "function" else "file_rank"
    return {i: (r[key] == 1, r) for i, r in rows.items()}


def name(side):
    path = side.split(":", 1)[-1].rstrip("/\\")
    base = os.path.basename(path)
    return f"patch's own function ({base.split('_')[-1]})" if side.startswith("patch:") else base


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (centre - half), 100 * (centre + half)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def mcnemar_midp(b, c):
    """Mid-p: 2 x (one-sided exact p - half the probability of the observed count). Less
    conservative than the exact test; recommended by Mohammadi et al. (IEEE TKDE 2019)."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    one_sided = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * (one_sided - comb(n, k) / 2 ** n / 2))


def bootstrap(pairs):
    rng = random.Random(SEED)
    n = len(pairs)
    diffs = sorted(100 * sum(bh - ah for ah, bh in (rng.choice(pairs) for _ in range(n))) / n
                   for _ in range(BOOT))
    return diffs[int(0.025 * BOOT)], diffs[int(0.975 * BOOT) - 1]


def compare(pairs, label):
    n = len(pairs)
    ka, kb = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    lo, hi = bootstrap(pairs)
    wa, wb = wilson(ka, n), wilson(kb, n)
    p, mid = mcnemar_exact(b, c), mcnemar_midp(b, c)
    print(f"  {label:<22} n={n:<4} A {ka}/{n} ({100 * ka / n:.0f}%, CI {wa[0]:.0f}-{wa[1]:.0f})   "
          f"B {kb}/{n} ({100 * kb / n:.0f}%, CI {wb[0]:.0f}-{wb[1]:.0f})")
    print(f"  {'':<22} difference B-A {100 * (kb - ka) / n:+.0f} pts (bootstrap 95% CI {lo:+.0f} to "
          f"{hi:+.0f})   flips: only A {b}, only B {c}   McNemar mid-p = {mid:.3f}"
          f"{'  significant' if mid < 0.05 else ''} (exact p = {p:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--level", choices=["function", "file"], default="function")
    ap.add_argument("--by", choices=["benchmark", "category", "layer"], action="append", default=[])
    args = ap.parse_args()
    if bool(args.a) != bool(args.b):
        ap.error("give both --a and --b, or neither (the RQ1 comparisons)")

    with open(INPUT, encoding="utf-8") as f:
        bugs = {b["instance_id"]: b for b in map(json.loads, f)}
    for a_side, b_side in ([(args.a, args.b)] if args.a else RQ1):
        A, B = load(a_side, args.level, bugs), load(b_side, args.level, bugs)
        common = sorted(set(A) & set(B))
        print(f"\nA = {name(a_side)}   vs   B = {name(b_side)}   ({args.level} acc@1)")
        compare([(A[i][0], B[i][0]) for i in common], "all bugs")
        for key in args.by:
            for value in sorted({str(B[i][1][key]) for i in common}):
                sub = [i for i in common if str(B[i][1][key]) == value]
                compare([(A[i][0], B[i][0]) for i in sub], f"{key} = {value}")


if __name__ == "__main__":
    main()
