"""
Patch counts for the check run (capstone/CHECK_RUN_BUGS.md), layer by layer, on the SAME bugs:

    1. plain Agentless   - greedy answer, Agentless's own reader (output_0_processed.jsonl)
    2. + tolerant reader - same answer re-read (output_0_processed_tolerant.jsonl)
    3. + extra samples   - for bugs still empty: first of 3 answers at temperature 0.8 that
                           gives a patch (results/check_samples/..., re-read tolerantly)
    4. + rescue pass     - for bugs still empty: repair re-run with stage 2's locations added
                           (make_rescue_locs.py, run_rescue.ps1; greedy + 3 samples, first
                           that gives a patch; results/check_rescue/...)

Same layers as the pilot's 13 -> 23 -> 34 of 48. A patch = applies and changes real code;
NOT necessarily a correct fix. Bugs whose localization gave no edit locations never reach
repair and count as no patch.

McNemar exact test, plain Agentless vs final (paired, same bugs). The layers only add patches,
so every discordant pair is a gain; the test asks whether the gain is more than chance.

Usage (agentless env, from the Agentless folder):
    python count_check_patches.py              # table
    python count_check_patches.py --empty swe_issue   # bugs still empty after layer 2
"""
import argparse
import json
import os
from math import comb

CHECK, SAMPLES, RESCUE = "results/check", "results/check_samples", "results/check_rescue"
BUGS = {
    "swe_issue": {
        "CRASH": ["mwaskom__seaborn-3190", "matplotlib__matplotlib-25442", "pytest-dev__pytest-7168",
                  "django__django-14997", "sympy__sympy-12454", "scikit-learn__scikit-learn-15084"],
        "LOGIC": ["django__django-10097", "django__django-12308", "django__django-15098",
                  "django__django-15503", "sympy__sympy-21596", "sympy__sympy-22080"],
    },
    "bugsinpy": {
        "CRASH": ["bugsinpy__youtube-dl-22", "bugsinpy__tornado-13", "bugsinpy__httpie-3",
                  "bugsinpy__youtube-dl-37"],
        "LOGIC": ["bugsinpy__youtube-dl-43", "bugsinpy__black-4", "bugsinpy__black-14",
                  "bugsinpy__youtube-dl-31"],
    },
}


def has_patch(path):
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as f:
        return bool(json.loads(f.readline()).get("model_patch", "").strip())


def layers(cond, bug):
    rep = os.path.join(CHECK, cond, bug, "repair")
    plain = has_patch(os.path.join(rep, "output_0_processed.jsonl"))
    tolerant = plain or has_patch(os.path.join(rep, "output_0_processed_tolerant.jsonl"))
    srep = os.path.join(SAMPLES, cond, bug, "repair")
    sampled = tolerant or any(has_patch(os.path.join(srep, f"output_{i}_processed_tolerant.jsonl"))
                              for i in (1, 2, 3))
    rrep = os.path.join(RESCUE, cond, bug, "repair")
    rescued = sampled or any(has_patch(os.path.join(rrep, f"output_{i}_processed_tolerant.jsonl"))
                             for i in range(4))
    return plain, tolerant, sampled, rescued


def mcnemar_exact(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--empty", metavar="COND", help="print bugs still empty after the tolerant "
                    "reader whose repair ran (input for the samples step)")
    args = ap.parse_args()

    if args.empty:
        for bugs in BUGS[args.empty].values():
            for bug in bugs:
                ran = os.path.isfile(os.path.join(CHECK, args.empty, bug, "repair",
                                                  "output_0_processed.jsonl"))
                if ran and not layers(args.empty, bug)[1]:
                    print(bug)
        return

    print(f"{'':<22}{'n':>4}{'plain':>8}{'+tolerant':>11}{'+samples':>10}{'+rescue':>9}")
    total = [0, 0, 0, 0, 0]
    gains = 0
    for cond, groups in BUGS.items():
        rows = {t: [layers(cond, b) for b in bugs] for t, bugs in groups.items()}
        rows["all"] = rows["CRASH"] + rows["LOGIC"]
        for t, r in rows.items():
            c = [sum(x[i] for x in r) for i in range(4)]
            print(f"{cond + ' ' + t:<22}{len(r):>4}{c[0]:>8}{c[1]:>11}{c[2]:>10}{c[3]:>9}")
        r = rows["all"]
        g = sum(x[2] and not x[0] for x in r)
        lost = sum(x[0] and not x[2] for x in r)
        print(f"{'':<22}McNemar plain vs +samples: {g} gained, {lost} lost, "
              f"exact p = {mcnemar_exact(g, lost):.3f}; rescue pass adds "
              f"{sum(x[3] and not x[2] for x in r)}\n")
        total = [total[0] + len(r)] + [total[i + 1] + sum(x[i] for x in r) for i in range(4)]
        gains += g
    print(f"{'ALL':<22}{total[0]:>4}{total[1]:>8}{total[2]:>11}{total[3]:>10}{total[4]:>9}")
    print(f"{'':<22}McNemar plain vs +samples: {gains} gained, exact p = "
          f"{mcnemar_exact(gains, 0):.3f}")


if __name__ == "__main__":
    main()
