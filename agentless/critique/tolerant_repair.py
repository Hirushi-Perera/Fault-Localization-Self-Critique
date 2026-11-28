"""
Fence-tolerant re-reading of Agentless repair output (no new model calls).

Agentless only reads an edit if the model wraps it in a ```python fence
(`extract_python_blocks`). The 7B model sometimes writes a complete, well-formed
SEARCH/REPLACE edit without that fence (no fence at all, or a bare ``` fence), and the
edit is silently dropped -> empty patch. This script re-reads the saved raw output with one
change: if the exact ```python pattern finds nothing, the edits are read from the text
directly.

  - Exact match first: only bugs whose answer has NO ```python block are re-read; every
    other bug's processed output is copied unchanged.
  - Only COMPLETE edits are recovered (### file, <<<<<<< SEARCH, =======, >>>>>>> REPLACE).
    An answer cut off mid-edit (token limit) stays empty.
  - Everything after reading is Agentless's own code: the same files and context
    windows repair was given (rebuilt as in repair.process_loc, since Agentless does not save
    them when its first read fails), then post_process_raw_output (apply the edit, syntax
    check, reject no-op edits, diff).
  - Agentless itself is not modified: the extractor is swapped in at run time.

Output, per bug and answer i: <run>/<bug>/repair/output_{i}_processed_tolerant.jsonl (same
format as output_{i}_processed.jsonl) and a "tolerant_status" field; logs in
<bug>/repair/tolerant/. The original output files are never changed.

With --samples N (runs made with --max_samples N, e.g. results/repair_samples/<run>), every
answer is re-read and each bug's patch is the first answer, in Agentless's order, that gives
one (answer 0 is the skipped greedy answer, already in the original run).

Usage (agentless env, from the Agentless folder; re-reading clones the repo, needs internet):
    python -m agentless.critique.tolerant_repair --results_dir results/pilot_full_v2
    python -m agentless.critique.tolerant_repair --results_dir results/repair_samples/multifile --samples 4
"""
import argparse
import json
import os
import re

from datasets import load_dataset

import agentless.repair.repair as repair
from agentless.util.postprocess_data import extract_python_blocks
from agentless.util.utils import setup_logger

EDIT_RE = re.compile(
    r"^###[ \t]*(?P<file>\S+\.py)[ \t]*$"                     # file header line, or
    r"|^<<<<<<< SEARCH[ \t]*\r?\n(?P<search>.*?)\r?\n=======[ \t]*\r?\n"
    r"(?P<replace>.*?)\r?\n?>>>>>>> REPLACE",                 # one complete edit
    re.M | re.S,
)
DATASETS = {}


def unfenced_edits(text):
    """Complete SEARCH/REPLACE edits written outside a ```python fence, rebuilt in the
    exact block format Agentless's parser expects (header + edit)."""
    edits, current_file = [], None
    for m in EDIT_RE.finditer(text):
        if m.group("file"):
            current_file = m.group("file")
        elif current_file:
            edits.append(f"### {current_file}\n<<<<<<< SEARCH\n{m.group('search')}\n"
                         f"=======\n{m.group('replace')}\n>>>>>>> REPLACE")
    return ["\n".join(edits)] if edits else []


def tolerant_blocks(text):
    return extract_python_blocks(text) or unfenced_edits(text)


def bench_row(dataset, instance_id):
    if dataset not in DATASETS:
        DATASETS[dataset] = {r["instance_id"]: r for r in load_dataset(dataset, split="test")}
    return DATASETS[dataset][instance_id]


def repair_inputs(ran, loc):
    """The files and context windows repair.process_loc gave the model."""
    row = bench_row(ran["dataset"], loc["instance_id"])
    structure = repair.get_repo_structure(loc["instance_id"], row["repo"], row["base_commit"],
                                          "playground")
    files, _, _ = repair.get_full_file_paths_and_classes_and_functions(structure)
    pred_files = loc["found_files"][: ran["top_n"]]
    file_contents = {f[0]: "\n".join(f[1]) for f in files if f[0] in pred_files}
    _, file_loc_intervals = repair.construct_topn_file_context(
        loc.get("found_edit_locs", {}),
        pred_files,
        file_contents,
        structure,
        context_window=ran["context_window"],
        loc_interval=ran["loc_interval"],
        fine_grain_loc_only=ran["fine_grain_loc_only"],
        add_space=ran["add_space"],
        no_line_number=ran["diff_format"] or ran["str_replace_format"],
        sticky_scroll=ran["sticky_scroll"],
    )
    return file_contents, file_loc_intervals


def reprocess(bug_dir, i=0):
    """Returns (record, status) for answer i. Re-reads only an empty patch with an unfenced
    edit."""
    rep = os.path.join(bug_dir, "repair")
    with open(os.path.join(rep, f"output_{i}_processed.jsonl"), encoding="utf-8") as f:
        record = json.loads(f.readline())
    with open(os.path.join(rep, "output.jsonl"), encoding="utf-8") as f:
        raw = json.loads(f.readline())
    gens = (raw.get("all_generations") or [[]])[0]
    text = gens[i] if len(gens) > i else ""

    if record.get("model_patch", "").strip():
        return record, "unchanged (had a patch)"
    if not text:
        return record, "still empty: no model answer"
    if extract_python_blocks(text):
        return record, "still empty: fenced edit Agentless already read"
    if not unfenced_edits(text):
        return record, ("still empty: answer cut off"
                        if text.count("<<<<<<< SEARCH") > text.count(">>>>>>> REPLACE")
                        else "still empty: no complete edit")

    with open(os.path.join(rep, "args.json"), encoding="utf-8") as f:
        ran = json.load(f)
    with open(ran["loc_file"], encoding="utf-8") as f:
        loc = json.loads(f.readline())
    file_contents, file_loc_intervals = repair_inputs(ran, loc)

    log_dir = os.path.join(rep, "tolerant")
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(os.path.join(log_dir, f"{record['instance_id']}_{i}.log"))
    args = argparse.Namespace(diff_format=ran["diff_format"],
                              str_replace_format=ran["str_replace_format"])
    repair.extract_python_blocks = tolerant_blocks
    try:
        git_diffs, raw_git_diffs, content, edited_files, new_contents = (
            repair.post_process_raw_output(text, file_contents, logger, file_loc_intervals, args))
    finally:
        repair.extract_python_blocks = extract_python_blocks

    record = {**record,
              "model_patch": git_diffs.lstrip(),
              "raw_model_patch": raw_git_diffs.lstrip(),
              "original_file_content": content,
              "edited_files": edited_files,
              "new_file_content": new_contents}
    if git_diffs.strip():
        return record, "RECOVERED"
    if raw_git_diffs.strip():
        return record, "still empty: edit read, rejected (syntax error or no real change)"
    return record, "still empty: edit read, did not apply (file/search text not found)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--samples", type=int, default=1,
                    help="answers per bug (the run's --max_samples)")
    args = ap.parse_args()

    patched = ("unchanged (had a patch)", "RECOVERED")
    before = after = n = 0
    for bug in sorted(os.listdir(args.results_dir)):
        bug_dir = os.path.join(args.results_dir, bug)
        if not os.path.isfile(os.path.join(bug_dir, "repair", "output_0_processed.jsonl")):
            continue
        n += 1
        first = None
        for i in range(args.samples):
            record, status = reprocess(bug_dir, i)
            record["tolerant_status"] = status
            with open(os.path.join(bug_dir, "repair", f"output_{i}_processed_tolerant.jsonl"),
                      "w", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if first is None and status in patched:
                first = i
            if args.samples == 1:
                before += status == patched[0]
                print(f"{bug:<36} {status:<62} {record.get('edited_files') or ''}")
            else:
                print(f"{bug:<36} [{i}] {status:<62} {record.get('edited_files') or ''}")
        after += first is not None
        if args.samples > 1:
            print(f"{'':<36} -> " + (f"patch from answer {first}" if first is not None
                                       else "no patch"))
    if args.samples == 1:
        print(f"\nPatches: {before}/{n} -> {after}/{n}")
    else:
        print(f"\nBugs with a patch from any answer: {after}/{n}")


if __name__ == "__main__":
    main()
