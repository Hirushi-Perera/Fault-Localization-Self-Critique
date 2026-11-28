"""
Write the issue text of some SWE-bench bugs to one text file, for hand-checking the
CRASH/LOGIC label (e.g. the check-run shortlist from pick_check_bugs.py).

For each bug: the issue text as SWE-bench gives it to the model, plus the files the
developer's real fix changed and its PR link.

Usage (agentless env):
    python show_issues.py pylint-dev__pylint-7228 mwaskom__seaborn-3190 ...
    python show_issues.py --out check_issues.txt <ids...>
Then open the file in Notepad / VS Code.
"""
import argparse
import re

from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", default="check_issues.txt")
    args = ap.parse_args()

    full = load_dataset("princeton-nlp/SWE-bench", split="test")
    rows = {r["instance_id"]: r for r in full if r["instance_id"] in set(args.ids)}

    with open(args.out, "w", encoding="utf-8") as f:
        for n, iid in enumerate(args.ids, 1):
            row = rows.get(iid)
            f.write("=" * 90 + f"\n[{n}] {iid}\n")
            if row is None:
                f.write("NOT FOUND in SWE-bench\n\n")
                continue
            pr = iid.rsplit("-", 1)[1]
            files = re.findall(r"^diff --git a/(\S+)", row["patch"], flags=re.M)
            f.write(f"PR:    https://github.com/{row['repo']}/pull/{pr}\n")
            f.write(f"Fix changed: {', '.join(files)}\n")
            f.write("Label (CRASH / LOGIC / skip): ____\n")
            f.write("-" * 90 + "\n" + row["problem_statement"].strip() + "\n\n")

    print(f"Wrote {len(args.ids)} issues to {args.out}")


if __name__ == "__main__":
    main()
