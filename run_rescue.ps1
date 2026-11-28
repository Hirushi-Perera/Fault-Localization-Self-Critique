# Rescue pass (approved by the supervisor, week of 9 Nov 2026; tested on the check run 6 Nov,
# capstone/CHECK_RUN_BUGS.md): one extra repair attempt, with WIDER locations, for every bug in
# collect_patches.GROUPS (pilot + check run) still empty after the samples step.
#
#   - Locations: stage 3's edit locations + stage 2's related functions/classes, same top-3
#     files (make_rescue_locs.py). Bugs with no stage-3 locations get stage 2's alone.
#   - Answers: greedy + 3 at temperature 0.8 (--max_samples 4), 1024 tokens, read with the
#     fence-tolerant reader; the bug's patch is the first answer that gives one.
#   - Fixed in advance: ONE pass, 4 answers, no further retries.
# Agentless is not modified; only the loc file passed to its repair step changes.
#
# Resumable: a bug with all 4 answers done is skipped - if it stops, run it again.
# Keep the laptop plugged in and awake. Bugs with no stage-3 locations are quick; others take
# up to ~7 min per answer on CPU.
#
# Usage:
#   conda activate agentless
#   cd "C:\Users\USER\Documents\IIT\4thYear\FYP\Agentless"
#   .\run_rescue.ps1

$ErrorActionPreference = "Continue"
$env:OPENAI_API_KEY = "dummy"

$ctx = [Environment]::GetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "User")
if ($ctx -ne "8192") {
    Write-Host "OLLAMA_CONTEXT_LENGTH is '$ctx', not 8192. Set it, then QUIT and restart Ollama:" -ForegroundColor Red
    Write-Host '  [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")'
    exit 1
}

$started = Get-Date
python make_rescue_locs.py
$todo = @(python make_rescue_locs.py --list)
Write-Host "`n--- rescue repair for $($todo.Count) bug(s) ---" -ForegroundColor Cyan

$rescueDirs = @()
foreach ($line in $todo) {
    $run, $rescue, $bug = $line -split " "
    if ($rescueDirs -notcontains $rescue) { $rescueDirs += $rescue }
    $ran = Get-Content "$run/$bug/repair/args.json" | ConvertFrom-Json
    $rout = "$rescue/$bug/repair"
    if (Test-Path "$rout/output_3_processed.jsonl") { Write-Host "[skip] $bug"; continue }
    if (Test-Path $rout) { Remove-Item -Recurse -Force $rout }   # half-finished: redo this bug
    Write-Host "[run ] $run $bug  ($(Get-Date -Format HH:mm))" -ForegroundColor Yellow
    python -m agentless.critique.repair_longer --max_tokens 1024 `
        --loc_file "$rescue/$bug/loc_rescue.jsonl" `
        --output_folder $rout `
        --loc_interval --top_n 3 --context_window 25 `
        --max_samples 4 `
        --cot --diff_format --gen_and_process `
        --model "qwen2.5-coder:7b" --backend ollama `
        --dataset $ran.dataset `
        --num_threads 1
}

foreach ($rescue in $rescueDirs) {
    Write-Host "`n--- tolerant reader ($rescue) ---" -ForegroundColor Cyan
    python -m agentless.critique.tolerant_repair --results_dir $rescue --samples 4 |
        Tee-Object -FilePath "$rescue/tolerant_summary.txt"
}

Write-Host "`n=== Done in $([int]((Get-Date) - $started).TotalMinutes) min ===" -ForegroundColor Cyan
python collect_patches.py
