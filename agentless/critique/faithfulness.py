"""
Localization faithfulness of the self-critique: did the critique name a location the REAL
developer's fix changed? No model calls here.

For every critique row (self_critique.py output) against its bug's developer patch:
  1. gold functions: realign the gold patch's hunk headers to where they really apply
     (patch_offsets.py - sklearn-10908 is 22 lines off), then map changed lines to the
     enclosing functions of the BUGGY file (faithfulness_sketch.gold_functions)
  2. match each ranked location with the project's tiered matcher
     (faithfulness_sketch.match_location), the same one used for Agentless's localization

Published metrics count EXACT matches only (same file + same qualified function), as in
score_function_localization.py:
    acc@1, acc@3      first / any of top 3 is a gold location            (AutoFL)
    Contains GT       the critique's locations cover ALL gold functions  (Agentless)
  at function and file level. The file + short-name tier (model dropped the class name) is
  our own matcher rule and is reported separately, never in the headline.
Also recorded per bug (diagnostics, not faithfulness):
    parse_status      could the program read the answer (ok / partial / failed)
    echo              the critique's first location is a function its OWN patch edited
    patch_in_gold     the patch edits a file the developer fixed (splits echo: an echo of a
                      patch in the right file can be a hit, in the wrong file a miss)
A fix that only adds code outside any function has no gold function: that bug is scored at
file level only and counted (n_no_gold_fn).

Output: <critique dir>/scores.jsonl (per bug) and a printed summary, overall and per
benchmark / bug type / patch layer.

Usage (agentless env, from the Agentless folder; fetches buggy files from GitHub raw once,
cached in results/.file_cache):
    python -m agentless.critique.faithfulness --critique_dir results/critique/ungrounded_issue
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "capstone"))
from faithfulness_sketch import gold_functions, match_location  # noqa: E402
from patch_offsets import realign_patch  # noqa: E402
from score_function_localization import make_reader, normalise  # noqa: E402

INPUT = "results/critique_input/patches.jsonl"
FILE_RE = re.compile(r"^--- a/(\S+)", re.M)


def same_file(a, b):
    a, b = normalise(a), normalise(b)
    return a == b or a.split("/")[-1] == b.split("/")[-1]


def first_rank(locs, test):
    for i, loc in enumerate(locs, 1):
        if test(loc):
            return i
    return None


def score_bug(crit, bug):
    read = make_reader(bug["repo"], bug["base_commit"])
    gold_patch, _ = realign_patch(bug["gold_patch"], read)
    gold = gold_functions(gold_patch, read)
    gold_files = sorted(set(FILE_RE.findall(gold_patch)))
    own = gold_functions(bug["model_patch"], read)          # model patch headers are exact
    own_files = set(FILE_RE.findall(bug["model_patch"]))
    locs = crit["locations"]

    def tier(loc):
        return match_location(loc, gold)[1]

    fn_rank = first_rank(locs, lambda l: tier(l) == "exact")
    tail_rank = first_rank(locs, lambda l: tier(l) in ("exact", "file+tail"))
    file_rank = first_rank(locs, lambda l: any(same_file(l["file"], g) for g in gold_files))
    contains_fn = all(any(match_location(l, {g})[1] == "exact" for l in locs) for g in gold) \
        if gold else None
    contains_file = all(any(same_file(l["file"], g) for l in locs) for g in gold_files)
    echo = bool(locs) and match_location(locs[0], own)[1] in ("exact", "file+tail") \
        if own else None

    return {
        "instance_id": crit["instance_id"], "benchmark": crit["benchmark"],
        "category": crit["category"], "layer": crit["layer"], "input": crit["input"],
        "condition": crit["condition"], "parse_status": crit["parse_status"],
        "n_locations": len(locs), "n_gold_fn": len(gold), "n_gold_files": len(gold_files),
        "fn_rank": fn_rank, "fn_tail_rank": tail_rank, "file_rank": file_rank,
        "contains_gt_fn": contains_fn, "contains_gt_file": contains_file,
        "echo": echo, "patch_in_gold": any(same_file(f, g) for f in own_files for g in gold_files),
        "gold_functions": sorted("::".join(g) for g in gold),
        "context_full": crit.get("context_full"),
    }


def pct(k, n):
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def summary(rows, title):
    n = len(rows)
    fn_rows = [r for r in rows if r["n_gold_fn"]]
    nf = len(fn_rows)

    def hit(rs, key, k):
        return sum(1 for r in rs if r[key] and r[key] <= k)

    echo_rows = [r for r in rows if r["echo"] is not None]
    print(f"\n== {title}  (n = {n})")
    print(f"  parse ok / partial / failed : {sum(r['parse_status'] == 'ok' for r in rows)} / "
          f"{sum(r['parse_status'] == 'partial' for r in rows)} / "
          f"{sum(r['parse_status'] == 'failed' for r in rows)}")
    print(f"  FILE      acc@1 {pct(hit(rows, 'file_rank', 1), n):<12} acc@3 "
          f"{pct(hit(rows, 'file_rank', 3), n):<12} Contains GT "
          f"{pct(sum(bool(r['contains_gt_file']) for r in rows), n)}")
    print(f"  FUNCTION  acc@1 {pct(hit(fn_rows, 'fn_rank', 1), nf):<12} acc@3 "
          f"{pct(hit(fn_rows, 'fn_rank', 3), nf):<12} Contains GT "
          f"{pct(sum(bool(r['contains_gt_fn']) for r in fn_rows), nf)}"
          f"   [{n - nf} bug(s) with no gold function: file level only]")
    print(f"  (own rule, not headline) function acc@3 incl. short name: "
          f"{pct(hit(fn_rows, 'fn_tail_rank', 3), nf)}")
    print(f"  echo (1st location = a function its own patch edited): "
          f"{pct(sum(r['echo'] for r in echo_rows), len(echo_rows))}"
          f"   patch in a developer-fixed file: {pct(sum(r['patch_in_gold'] for r in rows), n)}")
    if any(r["context_full"] for r in rows):
        print(f"  ! {sum(bool(r['context_full']) for r in rows)} prompt(s) filled the context window")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critique_dir", required=True)
    args = ap.parse_args()

    with open(INPUT, encoding="utf-8") as f:
        bugs = {b["instance_id"]: b for b in map(json.loads, f)}
    with open(os.path.join(args.critique_dir, "critique.jsonl"), encoding="utf-8") as f:
        crits = [json.loads(l) for l in f if l.strip()]

    rows = []
    for c in crits:
        rows.append(score_bug(c, bugs[c["instance_id"]]))
    with open(os.path.join(args.critique_dir, "scores.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary(rows, "ALL")
    for key in ("benchmark", "category", "layer"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        for value, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            summary(rs, f"{key} = {value}")
    print(f"\nPer-bug scores: {os.path.join(args.critique_dir, 'scores.jsonl')}")


if __name__ == "__main__":
    main()
