"""
Bug tracker for the RQ1 main run: one row per bug in the 244-bug SWE-bench Verified set,
built ONLY from the run's own files (logs, outputs, settings), so every cell can be traced
back to a record on disk. Read-only: it never changes a result folder, so it is safe to run
while run_main.ps1 is still going. Re-run it any time to refresh.

Columns: project, CRASH/LOGIC, status in plain words, the patch layer that produced the
frozen patch (plain / tolerant / samples / rescue, same order as collect_patches.py), how
many candidate files the model was shown and how many valid files it picked, whether each
stage gave output, how often a model call timed out and was retried, whether a failing-test
report exists, first/last activity time, and a link to the bug's folder.

Statuses
  Patched                        a layer produced a patch (applies, changes real code)
  No patch yet                   repair ran; a later layer may still produce one
  Run failure: empty file list   the model was shown NO candidate files (download/read
                                 problem, not a model failure) -> re-run the bug
  No valid file picked           the model was shown files but none of its answers matched
  No valid file picked (file list not logged)
                                 as above, but the log does not show the list it was given
  Stage 2 gave nothing / Stage 3 gave nothing
                                 a localization step returned no locations, so repair
                                 never ran
  In progress / Not started

Usage (any Python with openpyxl; the `datasets` package is NOT needed):
    python bug_tracker.py                                   # -> results/main/bug_tracker.xlsx
    python bug_tracker.py --out "C:/Users/USER/OneDrive/FYP Research/Bug Tracker.xlsx"
"""
import argparse
import csv
import glob
import json
import os
import re
import time
from collections import Counter
from datetime import datetime

from collect_patches import GROUPS, final_patch

BUG_LIST = "../capstone/swebench_faithfulness_2way.csv"
TEST_REPORTS = "datasets/swebench_noissue/test.jsonl"
RUN, SAMPLES, RESCUE = GROUPS["main_swe"][0]
RUNNING_WINDOW = 2 * 3600          # a bug touched in the last 2 h with no result = in progress

COLOURS = {"Patched": "2E9E5B", "No patch yet": "E69500", "In progress": "3B82C4",
           "Not started": "8A94A6"}
FAILURE_COLOUR = "C0392B"          # every other status is some kind of failure


def first_line_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        line = f.readline()
    return json.loads(line) if line.strip() else None


def candidate_count(bug_dir, bug):
    """Number of candidate files listed in the stage-1 prompt (None = prompt not in the log)."""
    log = os.path.join(bug_dir, "localization_logs", bug + ".log")
    if not os.path.isfile(log):
        return None
    with open(log, encoding="utf-8", errors="replace") as f:
        m = re.search(r"### Candidate Files ###\n(.*?)\n###", f.read(), re.S)
    return len([l for l in m.group(1).splitlines() if l.strip()]) if m else None


def bug_logs(bug):
    return [p for root in (RUN, SAMPLES, RESCUE)
            for p in glob.glob(os.path.join(root, bug, "**", "*.log"), recursive=True)]


def times(bug):
    """(first log timestamp, last write time) over every file of this bug in all layers."""
    first, last = None, None
    for log in bug_logs(bug):
        with open(log, encoding="utf-8", errors="replace") as f:
            m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", f.readline())
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            first = t if first is None or t < first else first
    for root in (RUN, SAMPLES, RESCUE):
        for p in glob.glob(os.path.join(root, bug, "**", "*"), recursive=True):
            if os.path.isfile(p):
                t = os.path.getmtime(p)
                last = t if last is None or t > last else last
    return first, (datetime.fromtimestamp(last) if last else None)


def timeouts(bug):
    n = 0
    for log in bug_logs(bug):
        with open(log, encoding="utf-8", errors="replace") as f:
            n += f.read().count("Request timed out")
    return n


def row_for(bug, repo, category, reports):
    d = os.path.join(RUN, bug)
    r = {"Bug": bug, "Project": repo, "Type": category,
         "Test report": "yes" if bug in reports else "no"}
    if not os.path.isdir(d):
        r["Status"] = "Not started"
        return r
    stage1 = first_line_json(os.path.join(d, "loc_outputs.jsonl"))
    related = os.path.join(d, "related", "loc_outputs.jsonl")
    editloc = os.path.join(d, "edit_loc", "loc_outputs.jsonl")
    repaired = os.path.isfile(os.path.join(d, "repair", "args.json"))
    layer = final_patch(RUN, SAMPLES, RESCUE, bug)[0]
    shown = candidate_count(d, bug)
    picked = (stage1 or {}).get("found_files") or []
    first, last = times(bug)
    recent = last is not None and time.time() - last.timestamp() < RUNNING_WINDOW

    if layer:
        status = "Patched"
    elif repaired:
        status = "No patch yet"
    elif stage1 is None:
        status = "In progress" if recent else "Stopped in stage 1"
    elif not picked:
        status = ("Run failure: empty file list" if shown == 0 else
                  "No valid file picked (file list not logged)" if shown is None else
                  "No valid file picked")
    elif not os.path.isfile(related):
        status = "In progress" if recent else "Stage 2 gave nothing"
    elif not os.path.isfile(editloc):
        status = "In progress" if recent else "Stage 3 gave nothing"
    else:
        status = "In progress" if recent else "Stopped before repair"

    r.update({
        "Status": status,
        "Patch layer": layer or "",
        "Files shown": "not logged" if shown is None else shown,
        "Files picked": len(picked),
        "Picked files": "\n".join(picked[:5]),
        "Stage 2": "yes" if os.path.isfile(related) else "no",
        "Stage 3": "yes" if os.path.isfile(editloc) else "no",
        "Repair ran": "yes" if repaired else "no",
        "Timeouts": timeouts(bug),
        "Started": first,
        "Last activity": last,
        "Folder": os.path.abspath(d),
    })
    return r


COLUMNS = ["#", "Bug", "Project", "Type", "Status", "Patch layer", "Files shown",
           "Files picked", "Picked files", "Stage 2", "Stage 3", "Repair ran", "Timeouts",
           "Test report", "Started", "Last activity", "Folder"]
WIDTHS = [5, 30, 22, 9, 30, 11, 11, 11, 46, 8, 8, 10, 9, 11, 17, 17, 12]


def write_xlsx(rows, out):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    hdr = PatternFill("solid", start_color="1F3A5F", end_color="1F3A5F")
    thin = Side(style="thin", color="D0D5DD")
    wb = Workbook()
    ws = wb.active
    ws.title = "Bugs"
    ws.append(COLUMNS)
    for i, r in enumerate(rows, 1):
        ws.append([i] + [r.get(c, "") for c in COLUMNS[1:-1]] + [""])
        row = ws.max_row
        if r.get("Folder"):
            cell = ws.cell(row, len(COLUMNS))
            cell.value = "open folder"
            cell.hyperlink = "file:///" + r["Folder"].replace("\\", "/")
            cell.font = Font(color="1F5FBF", underline="single")
        colour = COLOURS.get(r["Status"], FAILURE_COLOUR)
        sc = ws.cell(row, COLUMNS.index("Status") + 1)
        sc.fill = PatternFill("solid", start_color=colour, end_color=colour)
        sc.font = Font(bold=True, color="FFFFFF")
        for c in ("Started", "Last activity"):
            ws.cell(row, COLUMNS.index(c) + 1).number_format = "dd mmm hh:mm"
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = hdr
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = Border(bottom=thin)
    for i, w in enumerate(WIDTHS):
        ws.column_dimensions[chr(65 + i)].width = w
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{chr(64 + len(COLUMNS))}{ws.max_row}"

    s = wb.create_sheet("Summary")
    s.append([f"Generated {datetime.now():%d %b %Y %H:%M} from the run's own files "
              f"(bug_tracker.py)"])
    s.append([])
    for title, key in [("Status", "Status"), ("Patch layer", "Patch layer"), ("Type", "Type")]:
        s.append([title, "Bugs"])
        for c in s[s.max_row]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = hdr
        for v, n in Counter(r.get(key) or "(none)" for r in rows).most_common():
            s.append([v, n])
        s.append([])
    s.append(["Total bugs", len(rows)])
    s.column_dimensions["A"].width = 44
    s.column_dimensions["B"].width = 10
    wb.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(RUN), "bug_tracker.xlsx"))
    args = ap.parse_args()

    with open(BUG_LIST, encoding="utf-8") as f:
        bugs = [(r["instance_id"], r["repo"], r["category"]) for r in csv.DictReader(f)]
    assert len(bugs) == 244, len(bugs)
    reports = set()
    if os.path.isfile(TEST_REPORTS):
        with open(TEST_REPORTS, encoding="utf-8") as f:
            reports = {json.loads(l)["instance_id"] for l in f if l.strip()}

    rows = [row_for(b, repo, cat, reports) for b, repo, cat in bugs]
    write_xlsx(rows, args.out)
    print(f"wrote {len(rows)} bugs to {os.path.abspath(args.out)}")
    for status, n in Counter(r["Status"] for r in rows).most_common():
        print(f"  {n:4d}  {status}")


if __name__ == "__main__":
    main()
