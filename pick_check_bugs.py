"""
Pick the SWE-bench bugs for the check run (step 2 of the patch-risk plan): ~20 bugs NOT in
the 244-bug main set and NOT in the 16-bug pilot, run with the frozen settings to see whether
the patch rate holds before the main run.

    LOGIC - spare SWE-bench Verified LOGIC bugs (v2 labels), random with seed 42.
    CRASH - all 122 Verified CRASH bugs are in the main set, so these come from full
            SWE-bench outside Verified. They are unscreened, so we keep only bugs that look
            like Verified ones and are clearly crashes:
              * repo is one of Verified's 12 repos
              * issue text has a Python traceback and is at least 40 words
              * gold patch edits source files only (no test files) and has failing tests
            In SWE-bench Lite first (an extra filter for self-contained issues), then the rest.
            No filter on patch size, so the check is not tilted towards easy bugs.
            Prints a SHORTLIST (2x the number needed) to hand-check against the CRASH
            convention in capstone/LABELS_V2_AUDIT.md; keep the first N that pass.
    MULTI   --multi multi-file bugs per group (default 1 of 6), matching the main set's share
            (13% of CRASH, 10% of LOGIC change 2+ files), so the check is not easier than
            the main run.

Final hand-checked list (4 Nov 2026, seed 42):
    CRASH  seaborn-3190, matplotlib-25442, pytest-7168, django-14997, sympy-12454,
           scikit-learn-15084 (multi-file); skipped pylint-7228 (invalid user regex, fix is a
           clearer message), django-16408 (wrong object = LOGIC), django-12915 (close to
           FEATURE), matplotlib-23563 (dropped for repo spread), matplotlib-24013 (multi-file,
           "not sure if this is a bug")
    LOGIC  django-10097, django-12308, django-15098, django-15503, sympy-21596,
           sympy-22080 (multi-file)

BugsInPy check bugs come from find_bugsinpy_candidates.py (skip the 16 already run).

Prints IDs and one-line hints only; never prints the data files.

Usage (agentless env, needs `datasets`):
    python pick_check_bugs.py
    python pick_check_bugs.py --logic 6 --crash 6
"""
import argparse
import csv
import json
import random
import re

from datasets import load_dataset

CAPSTONE = "../capstone"
PILOT_JSONL = "datasets/swebench_noissue/test.jsonl"  # the 16 SWE pilot bugs
TRACEBACK = "Traceback (most recent call last)"


def read_ids(path, category=None):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["instance_id"] for r in csv.DictReader(f)
                if category is None or r["category"] == category}


def patch_files(patch):
    return re.findall(r"^diff --git a/(\S+)", patch, flags=re.M)


def is_test_file(path):
    return re.search(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$", path) is not None


def exception_line(issue):
    """Last 'SomethingError: ...' line after the traceback - a hint for the hand-check."""
    tail = issue.split(TRACEBACK, 1)[1]
    hits = re.findall(r"^\s*([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)\b.*)$", tail, flags=re.M)
    return hits[-1].strip()[:90] if hits else "(no exception line found)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logic", type=int, default=6)
    ap.add_argument("--crash", type=int, default=6)
    ap.add_argument("--multi", type=int, default=1,
                    help="multi-file bugs per group (main set: 13%% of CRASH, 10%% of LOGIC)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    main_set = read_ids(f"{CAPSTONE}/swebench_faithfulness_2way.csv")
    with open(PILOT_JSONL, encoding="utf-8") as f:
        pilot = {json.loads(line)["instance_id"] for line in f}
    used = main_set | pilot

    verified = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    verified_ids = set(verified["instance_id"])
    repos = set(verified["repo"])
    n_files = {r["instance_id"]: len(patch_files(r["patch"])) for r in verified}

    # LOGIC: spare Verified bugs. If the random pick has fewer than --multi multi-file bugs,
    # swap in random spare multi-file ones, replacing the last picks from the most common repo.
    logic_all = read_ids(f"{CAPSTONE}/swebench_bugtypes.csv", "LOGIC")
    spare = sorted(logic_all - used)
    logic = sorted(rng.sample(spare, args.logic))
    need = args.multi - sum(n_files[i] > 1 for i in logic)
    if need > 0:
        spare_multi = sorted(i for i in spare if i not in logic and n_files[i] > 1)
        swap_in = random.Random(args.seed).sample(spare_multi, need)
        top_repo = max({i.split("__")[0] for i in logic}, key=lambda r: sum(i.startswith(r) for i in logic))
        swap_out = [i for i in logic if i.startswith(top_repo) and n_files[i] == 1][-need:]
        logic = sorted(set(logic) - set(swap_out) | set(swap_in))
        print(f"LOGIC  swapped out {swap_out} for multi-file {swap_in}")
    print(f"LOGIC  spare Verified LOGIC bugs: {len(spare)}  -> picked {len(logic)}")
    for i in logic:
        print(f"  {i}  files={n_files[i]}")

    # CRASH: full SWE-bench outside Verified
    lite_ids = set(load_dataset("princeton-nlp/SWE-bench_Lite", split="test")["instance_id"])
    full = load_dataset("princeton-nlp/SWE-bench", split="test")

    cands = []
    for row in full:
        iid, issue = row["instance_id"], row["problem_statement"]
        if iid in verified_ids or iid in used or row["repo"] not in repos:
            continue
        if TRACEBACK not in issue or len(issue.split()) < 40:
            continue
        files = patch_files(row["patch"])
        if not files or any(is_test_file(p) for p in files):
            continue
        if not json.loads(row["FAIL_TO_PASS"]):
            continue
        cands.append((iid, row["repo"], len(files), iid in lite_ids, exception_line(issue)))

    # Single-file: Lite first. Multi-file: Lite has none (single-file only), so from the rest.
    in_lite = [c for c in cands if c[3]]
    rest = [c for c in cands if not c[3]]
    rng.shuffle(in_lite)
    rng.shuffle(rest)
    n_single = args.crash - args.multi
    single = [c for c in in_lite + rest if c[2] == 1][: 2 * n_single]
    multi = [c for c in cands if c[2] > 1]
    random.Random(args.seed).shuffle(multi)
    multi = multi[: max(3, 2 * args.multi)]
    print(f"\nCRASH  candidates outside Verified: {len(cands)} ({len(in_lite)} in Lite)")
    for name, short, keep in (("single-file", single, n_single), ("multi-file", multi, args.multi)):
        print(f"  {name} shortlist: keep the first {keep} that pass the hand-check"
              f" (prefer a repo not already picked)")
        for iid, repo, nfiles, lite, exc in short:
            print(f"    {iid:<45} files={nfiles} lite={'Y' if lite else 'n'}  {exc}")


if __name__ == "__main__":
    main()
