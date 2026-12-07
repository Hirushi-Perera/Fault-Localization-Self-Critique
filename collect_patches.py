"""
Freeze ONE patch per bug for the self-critique (RQ1), using the approved rule (supervisor,
week of 9 Nov 2026): the first layer that gives a patch, in this order -

    plain     Agentless's greedy answer, Agentless's own reader
    tolerant  the same answer re-read with the fence-tolerant reader (no new model call)
    samples   3 extra answers at temperature 0.8, only if still empty (first that gives one)
    rescue    stage 2 locations added, greedy + 3 samples, only if still empty

A patch = applies and changes real code; NOT necessarily a correct fix.

Bugs: every bug run WITH the issue (SWE-bench) plus BugsInPy - the pilot and the check run.
The pilot's SWE-bench no-issue patches are NOT used: the issue/no-issue comparison now
critiques the same patch with each input (OPEN_QUESTIONS #16).

Each output row carries what the critique and the scorer need, so they never re-read the
layers: the patch, its layer, the bug type, both bug-report inputs and the developer's fix.
    issue_report  SWE-bench issue text (None for BugsInPy - it has no issue)
    test_report   failing-test report: BugsInPy's own; SWE-bench's from the no-issue dataset
                  (datasets/swebench_noissue, pilot bugs only so far - None where not built)

Output: results/critique_input/patches.jsonl (bugs with a patch) and a summary printed per
group. Bugs without a patch are listed, not written.

Usage (agentless env, from the Agentless folder; SWE-bench rows come from the cached HF set):
    python collect_patches.py                       # the pilot set (28 bugs)
    python collect_patches.py --set main            # the main run -> results/critique_input_main/
    python collect_patches.py --empty main_swe      # bugs with no patch yet (used by run_main.ps1)
"""
import argparse
import csv
import json
import os

from count_check_patches import BUGS as CHECK_BUGS

OUT = "results/critique_input/patches.jsonl"
LABELS = "../capstone/swebench_bugtypes.csv"
NOISSUE = "datasets/swebench_noissue/test.jsonl"

# group -> (run folder, samples folder, rescue folder, benchmark)
GROUPS = {
    "pilot_swe": [("results/pilot_full_v2", "results/repair_samples/pilot_full_v2",
                   "results/pilot_rescue/pilot_full_v2"),
                  ("results/multifile", "results/repair_samples/multifile",
                   "results/pilot_rescue/multifile")],
    "pilot_bugsinpy": [("results/bugsinpy_pilot", "results/repair_samples/bugsinpy_pilot",
                        "results/pilot_rescue/bugsinpy_pilot"),
                       ("results/bugsinpy_multifile", "results/repair_samples/bugsinpy_multifile",
                        "results/pilot_rescue/bugsinpy_multifile")],
    "check_swe": [("results/check/swe_issue", "results/check_samples/swe_issue",
                   "results/check_rescue/swe_issue")],
    "check_bugsinpy": [("results/check/bugsinpy", "results/check_samples/bugsinpy",
                        "results/check_rescue/bugsinpy")],
    # main run (RQ1): the 244-bug SWE-bench Verified set, run_main.ps1
    "main_swe": [("results/main/swe", "results/main_samples/swe", "results/main_rescue/swe")],
}
# Which groups each critique set takes, and where it is written. The check run only tested the
# patch settings (and its SWE-bench CRASH bugs are outside Verified), so it is never critiqued.
SETS = {"pilot": ({"pilot_swe", "pilot_bugsinpy"}, OUT),
        "main": ({"main_swe"}, "results/critique_input_main/patches.jsonl")}


def read_first(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.loads(f.readline())


def final_patch(run, samples, rescue, bug):
    """(layer, answer index, record) of the first layer with a patch, or (None, None, None)."""
    order = [("plain", 0, os.path.join(run, bug, "repair", "output_0_processed.jsonl")),
             ("tolerant", 0, os.path.join(run, bug, "repair", "output_0_processed_tolerant.jsonl"))]
    order += [("samples", i, os.path.join(samples, bug, "repair",
                                          f"output_{i}_processed_tolerant.jsonl")) for i in (1, 2, 3)]
    order += [("rescue", i, os.path.join(rescue, bug, "repair",
                                         f"output_{i}_processed_tolerant.jsonl")) for i in range(4)]
    for layer, i, path in order:
        rec = read_first(path)
        if rec and rec.get("model_patch", "").strip():
            return layer, i, rec
    return None, None, None


def load_rows(dataset, cache={}):
    if dataset not in cache:
        from datasets import load_dataset   # imported here so bug_tracker.py can reuse this file
        cache[dataset] = {r["instance_id"]: r for r in load_dataset(dataset, split="test")}
    return cache[dataset]


def bug_dirs(run):
    """Bugs in a run folder whose repair step ran (a missing folder = not run yet)."""
    if not os.path.isdir(run):
        return []
    return [b for b in sorted(os.listdir(run))
            if os.path.isfile(os.path.join(run, b, "repair", "args.json"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="pilot",
                    help="which bugs to write for the critique (default: the pilot)")
    ap.add_argument("--empty", metavar="GROUP",
                    help="only print the bugs in GROUP with no patch from any layer so far")
    args = ap.parse_args()
    if args.empty:
        for run, samples, rescue in GROUPS[args.empty]:
            for bug in bug_dirs(run):
                if final_patch(run, samples, rescue, bug)[0] is None:
                    print(bug)
        return
    critique_groups, out_path = SETS[args.set]

    with open(LABELS, encoding="utf-8") as f:
        swe_labels = {r["instance_id"]: r["category"] for r in csv.DictReader(f)}
    for groups in CHECK_BUGS.values():                  # check-run CRASH bugs are outside Verified
        for cat, bugs in groups.items():
            swe_labels.update({b: cat for b in bugs if not b.startswith("bugsinpy__")})
    with open(NOISSUE, encoding="utf-8") as f:
        test_reports = {r["instance_id"]: r["problem_statement"] for r in map(json.loads, f)}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    written, layers_seen = 0, {}
    with open(out_path, "w", encoding="utf-8") as out:
        for group, runs in GROUPS.items():
            n = got = 0
            missing = []
            for run, samples, rescue in runs:
                for bug in bug_dirs(run):
                    args_path = os.path.join(run, bug, "repair", "args.json")
                    n += 1
                    layer, i, rec = final_patch(run, samples, rescue, bug)
                    if layer is None:
                        missing.append(bug)
                        continue
                    if group not in critique_groups:
                        got += 1
                        continue
                    with open(args_path, encoding="utf-8") as f:
                        dataset = json.load(f)["dataset"]
                    row = load_rows(dataset)[bug]
                    bugsinpy = bug.startswith("bugsinpy__")
                    out.write(json.dumps({
                        "instance_id": bug,
                        "group": group,
                        "benchmark": "bugsinpy" if bugsinpy else "swebench",
                        "category": row["category"] if bugsinpy else swe_labels.get(bug),
                        "layer": layer,
                        "answer": i,
                        "model_patch": rec["model_patch"],
                        "edited_files": rec.get("edited_files"),
                        "issue_report": None if bugsinpy else row["problem_statement"],
                        "test_report": row["problem_statement"] if bugsinpy
                                       else test_reports.get(bug),
                        "dataset": dataset,
                        "repo": row["repo"],
                        "base_commit": row["base_commit"],
                        "gold_patch": row["patch"],
                    }) + "\n")
                    got += 1
                    written += 1
                    layers_seen[layer] = layers_seen.get(layer, 0) + 1
            if n == 0:
                continue                                  # group not run yet
            note = "" if group in critique_groups else "   (not written: not in this set)"
            print(f"{group:<16} {got:>3}/{n:<3} patched   no patch: {', '.join(missing) or '-'}{note}")
    print(f"\nWritten {written} bugs to {out_path}")
    print("Patch came from: " + ", ".join(f"{k} {v}" for k, v in layers_seen.items()))


if __name__ == "__main__":
    main()
