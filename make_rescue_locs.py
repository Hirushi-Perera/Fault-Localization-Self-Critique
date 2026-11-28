"""
Rescue pass, step 1: widen the locations given to repair, for bugs still empty after the
earlier layers (plain, tolerant reader, samples). Approved by the supervisor (week of 9 Nov
2026); tested on the check run 6 Nov (capstone/CHECK_RUN_BUGS.md).

Repair only sees code around stage 3's edit locations. For some bugs stage 3 is empty (repair
never runs), or it covers a different file from the one the model wants to edit (seaborn-3190:
stage 2 found scales.py, stage 3 kept only bar.py). The rescue keeps stage 3's locations and
ADDS stage 2's related functions/classes, for the same top-n files repair is given. Both come
from Agentless's own localization output; no new model calls here, Agentless is not modified.

Covers every group in collect_patches.GROUPS (pilot + check run). Output, per bug:
<rescue folder>/<bug>/loc_rescue.jsonl (same format as the merged loc file; only
found_edit_locs changes, plus a "rescue_added" field).

Usage (agentless env, from the Agentless folder):
    python make_rescue_locs.py            # writes the files, prints the bugs to rescue
    python make_rescue_locs.py --list     # only "<run> <rescue> <bug>" lines (for run_rescue.ps1)
"""
import argparse
import json
import os

from collect_patches import GROUPS, bug_dirs, final_patch


def widen(loc, top_n):
    """found_edit_locs + found_related_locs, per file, for the first top_n found files."""
    edit = loc.get("found_edit_locs") or {}
    related = loc.get("found_related_locs") or {}
    widened, added = {}, {}
    for f in loc["found_files"][:top_n]:
        extra = [s for s in related.get(f, []) if s.strip()]
        locs = [s for s in edit.get(f, []) if s.strip()] + extra
        if locs:
            widened[f] = locs
        if extra:
            added[f] = extra
    return widened, added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--group", choices=list(GROUPS), help="only this group (default: all)")
    args = ap.parse_args()

    for name, runs in GROUPS.items():
        if args.group and name != args.group:
            continue
        for run, samples, rescue in runs:
            for bug in bug_dirs(run):
                args_path = os.path.join(run, bug, "repair", "args.json")
                layer = final_patch(run, samples, rescue, bug)[0]
                if layer not in (None, "rescue"):
                    continue                              # patched before the rescue layer
                with open(args_path, encoding="utf-8") as f:
                    ran = json.load(f)
                with open(ran["loc_file"], encoding="utf-8") as f:
                    loc = json.loads(f.readline())
                widened, added = widen(loc, ran["top_n"])
                if not added:
                    if not args.list:
                        print(f"{run:<28} {bug:<36} nothing to add from stage 2 - skipped")
                    continue
                out = os.path.join(rescue, bug)
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, "loc_rescue.jsonl"), "w", encoding="utf-8") as f:
                    f.write(json.dumps({**loc, "found_edit_locs": widened,
                                        "rescue_added": added}) + "\n")
                if args.list:
                    print(run, rescue, bug)
                else:
                    had = "had stage-3 locations" if loc.get("found_edit_locs") else \
                        "NO stage-3 locations"
                    print(f"{run:<28} {bug:<36} {had}; + stage 2 in {sorted(added)}")


if __name__ == "__main__":
    main()
