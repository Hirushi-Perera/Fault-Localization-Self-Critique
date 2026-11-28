"""
Self-critique stage (RQ1, ungrounded; the grounded prompt is defined here too so the two stay
identical apart from the evidence block). A NEW stage after Agentless repair - Agentless
itself is not modified.

For every bug in results/critique_input/patches.jsonl (one frozen patch per bug, from
collect_patches.py) the model is shown the bug report and ITS OWN patch, and asked where the
real defect is: up to 3 ranked (file, function, reason).

    --input issue   BUG REPORT = the SWE-bench issue text (BugsInPy has none -> skipped)
    --input test    BUG REPORT = the failing-test report (BugsInPy's own; SWE-bench's from
                    datasets/swebench_noissue - bugs without one are skipped and counted)
The same patch is critiqued with each input (supervisor, week of 9 Nov; OPEN_QUESTIONS #16).

Settings: Qwen2.5-Coder-7B via Ollama, temperature 0, JSON mode, context 8192, answer limit
512 tokens. ONE call per bug, no retries: at temperature 0 a retry gives the same answer, and
the parse-failure rate is itself a reported result. A prompt that fills the context window
(Ollama would silently trim it) is flagged.

Output: results/critique/<condition>_<input>/critique.jsonl, one row per bug. Resumable: bugs
already in the file are skipped.

Usage (agentless env, from the Agentless folder; Ollama running):
    python -m agentless.critique.self_critique --input issue
    python -m agentless.critique.self_critique --input test
    python -m agentless.critique.self_critique --input issue --limit 3     # quick try
"""
import argparse
import json
import os
import re
import time
import urllib.request

INPUT = "results/critique_input/patches.jsonl"
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen2.5-coder:7b"
NUM_CTX, NUM_PREDICT = 8192, 512
MAX_LOCATIONS = 3

# ------------------------------------------------------------------ prompts
# Short instructions, strict JSON schema, one-shot example: what helps a 7B model most.
# The example is invented (not a bug from either benchmark), so it cannot leak an answer.
OUTPUT_SPEC = """
Answer with ONE JSON object and nothing else:
{"locations": [{"file": "<path/to/file.py>", "function": "<function or Class.method name>", "reason": "<one sentence>"}]}
List 1 to 3 locations, most likely first.

Example answer:
{"locations": [{"file": "mylib/parser.py", "function": "Parser.read_header", "reason": "It stops at the first blank line, so headers after it are lost."}, {"file": "mylib/utils.py", "function": "strip_lines", "reason": "It removes blank lines the parser relies on."}]}
"""

# Baseline (RQ1): the bug report and the model's own patch.
UNGROUNDED_PROMPT = """You are reviewing a patch you wrote to fix a bug.

BUG REPORT:
{bug_report}

YOUR PATCH:
{patch}

Task: using the bug report and your patch, state where the real defect in the source code
is. Your patch may or may not be in the right place.
""" + OUTPUT_SPEC

# Our method (RQ2): identical, plus the SBFL table. The evidence is given as MEASUREMENTS,
# never as a verdict ("the bug is in X" would hand over the answer).
GROUNDED_PROMPT = """You are reviewing a patch you wrote to fix a bug.

BUG REPORT:
{bug_report}

YOUR PATCH:
{patch}

TEST EXECUTION EVIDENCE:
The failing test was run with coverage. Each function below is scored by how much the
failing test depends on it compared with the passing tests (higher = the failing test relies
on it more). This is a statistical signal, not a diagnosis.

{sbfl_table}

Task: using the bug report, your patch and the evidence, state where the real defect in the
source code is. Your patch may or may not be in the right place. You may disagree with the
ranking - if you do, say why in the reason.
""" + OUTPUT_SPEC


def fill(template, **fields):
    """str.format would trip over the JSON braces in OUTPUT_SPEC, so substitute by name, in
    one pass (a bug report that happens to contain "{patch}" is left alone)."""
    return re.sub(r"\{(" + "|".join(fields) + r")\}", lambda m: fields[m.group(1)], template)


# ------------------------------------------------------------------ model call
def ask(prompt):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:   # CPU: a long prompt takes minutes
        return json.loads(resp.read().decode("utf-8"))


# ------------------------------------------------------------------ parsing
def parse(text):
    """-> (locations, status). status: ok | partial (some entries unusable) | failed."""
    obj = None
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.S)          # JSON wrapped in prose / fences
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None
    if isinstance(obj, dict) and "locations" in obj:
        raw = obj["locations"]
    elif isinstance(obj, dict) and "function" in obj:      # a single location, no list
        raw = [obj]
    elif isinstance(obj, list):
        raw = obj
    else:
        return [], "failed"
    if not isinstance(raw, list):
        return [], "failed"

    locs = []
    for e in raw:
        if isinstance(e, dict) and isinstance(e.get("file"), str) and \
                isinstance(e.get("function"), str) and e["file"].strip() and e["function"].strip():
            locs.append({"file": e["file"].strip(), "function": e["function"].strip(),
                         "reason": str(e.get("reason", "")).strip()})
    usable = locs[:MAX_LOCATIONS]
    if not usable:
        return [], "failed"
    return usable, "ok" if len(usable) == min(len(raw), MAX_LOCATIONS) else "partial"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=["issue", "test"], required=True)
    ap.add_argument("--condition", choices=["ungrounded"], default="ungrounded",
                    help="grounded needs the SBFL tables (RQ2) - not wired yet")
    ap.add_argument("--limit", type=int, help="only the first N bugs (quick try)")
    args = ap.parse_args()

    out_dir = f"results/critique/{args.condition}_{args.input}"
    out_path = os.path.join(out_dir, "critique.jsonl")
    os.makedirs(out_dir, exist_ok=True)
    done = set()
    if os.path.isfile(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["instance_id"] for l in f if l.strip()}

    with open(INPUT, encoding="utf-8") as f:
        bugs = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        bugs = bugs[:args.limit]

    key = "issue_report" if args.input == "issue" else "test_report"
    skipped = [b["instance_id"] for b in bugs if not b.get(key)]
    todo = [b for b in bugs if b.get(key) and b["instance_id"] not in done]
    print(f"{len(bugs)} bugs; {len(done)} already done; {len(skipped)} have no {args.input} "
          f"report (skipped); {len(todo)} to run -> {out_path}")

    with open(out_path, "a", encoding="utf-8") as out:
        for n, bug in enumerate(todo, 1):
            prompt = fill(UNGROUNDED_PROMPT, bug_report=bug[key].strip(),
                          patch=bug["model_patch"].strip())
            t0 = time.time()
            print(f"[{n}/{len(todo)}] {bug['instance_id']} ({time.strftime('%H:%M')}) ...",
                  end=" ", flush=True)
            try:
                resp = ask(prompt)
                reply = resp.get("message", {}).get("content", "")
                error = None
            except Exception as exc:                 # infrastructure failure: re-run as-is
                resp, reply, error = {}, "", f"{type(exc).__name__}: {exc}"
            locs, status = parse(reply) if error is None else ([], "error")
            prompt_tokens = resp.get("prompt_eval_count")
            row = {
                "instance_id": bug["instance_id"],
                "group": bug["group"],
                "benchmark": bug["benchmark"],
                "category": bug["category"],
                "layer": bug["layer"],
                "condition": args.condition,
                "input": args.input,
                "locations": locs,
                "parse_status": status,
                "raw_reply": reply,
                "error": error,
                "prompt_tokens": prompt_tokens,
                "reply_tokens": resp.get("eval_count"),
                "context_full": bool(prompt_tokens and prompt_tokens >= NUM_CTX - NUM_PREDICT),
                "seconds": round(time.time() - t0, 1),
                "model": MODEL,
            }
            if error is None:                        # errors are not saved, so a re-run retries
                out.write(json.dumps(row) + "\n")
                out.flush()
            print(error or f"{status}, {len(locs)} location(s), {row['seconds']} s")


if __name__ == "__main__":
    main()
