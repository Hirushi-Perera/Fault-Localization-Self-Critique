# Trial (26 Oct 2026, not yet approved by the supervisor): more repair attempts for the 21
# bugs that still have no patch after the fence-tolerant reader (bugs whose stage 3 gave no
# edit locations are left out - repair never runs for them).
#
# Agentless's own option: --max_samples 4 --skip_greedy = 3 extra answers at temperature 0.8
# (Agentless's sampling temperature). The greedy answer is skipped because it already exists in
# the original run. Answer limit stays at Agentless's 1024 tokens; repair_longer is used only
# for its 1-hour request timeout (the client's 10-minute default is too short on CPU).
# Localization is reused; output goes to results/repair_samples/ (delete it to revert).
# ~21 bugs x 3 answers x ~7 min = ~7-8 hours. Keep the laptop plugged in and awake.
#
# Usage:
#   conda activate agentless
#   cd "C:\Users\USER\Documents\IIT\4thYear\FYP\Agentless"
#   .\run_repair_samples.ps1

$env:OPENAI_API_KEY = "dummy"
$started = Get-Date

$stillEmpty = @(
    "pilot_full_v2/django__django-12262",
    "pilot_full_v2/django__django-13401",
    "pilot_full_v2/django__django-15629",
    "pilot_full_v2/scikit-learn__scikit-learn-10908",
    "pilot_full_v2/scikit-learn__scikit-learn-25973",
    "multifile/django__django-10554",
    "multifile/django__django-11138",
    "multifile/django__django-11734",
    "swebench_noissue/django__django-11400",
    "swebench_noissue/django__django-11532",
    "swebench_noissue/django__django-11734",
    "swebench_noissue/django__django-12262",
    "swebench_noissue/django__django-13401",
    "swebench_noissue/django__django-15732",
    "swebench_noissue/scikit-learn__scikit-learn-10908",
    "bugsinpy_pilot/bugsinpy__black-13",
    "bugsinpy_multifile/bugsinpy__PySnooper-1",
    "bugsinpy_multifile/bugsinpy__black-23",
    "bugsinpy_multifile/bugsinpy__black-6",
    "bugsinpy_multifile/bugsinpy__tornado-10",
    "bugsinpy_multifile/bugsinpy__youtube-dl-32"
)

$i = 0
foreach ($item in $stillEmpty) {
    $i++
    $run, $bug = $item.Split("/")
    $ran = Get-Content "results/$run/$bug/repair/args.json" | ConvertFrom-Json
    $out = "results/repair_samples/$run/$bug/repair"
    if (Test-Path "$out/output_3_processed.jsonl") {
        Write-Host "[skip] $item"
        continue
    }
    if (Test-Path $out) { Remove-Item -Recurse -Force $out }   # half-finished: start this bug again
    Write-Host "[$i/$($stillEmpty.Count)] $item  ($(Get-Date -Format HH:mm))" -ForegroundColor Yellow
    python -m agentless.critique.repair_longer --max_tokens 1024 `
        --loc_file $ran.loc_file `
        --output_folder $out `
        --loc_interval --top_n 3 --context_window 25 `
        --max_samples 4 --skip_greedy `
        --cot --diff_format --gen_and_process `
        --model "qwen2.5-coder:7b" --backend ollama `
        --dataset $ran.dataset `
        --num_threads 1
}

Write-Host "=== Done in $([int]((Get-Date) - $started).TotalMinutes) min ===" -ForegroundColor Cyan
