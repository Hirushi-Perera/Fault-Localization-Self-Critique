# Check run (capstone/CHECK_RUN_BUGS.md): the frozen settings on 20 fresh bugs, to see whether
# the patch-rate fixes hold before the main run. Runs SWE-bench WITH issue (12) + BugsInPy (8);
# SWE-bench no-issue waits for the supervisor (OPEN_QUESTIONS.md #16).
#
# Frozen settings (RQ1_CRITIQUE_PLAN.md, "Raising the patch rate"):
#   - Agentless chain exactly as run_full_chain.ps1 (greedy answer, 1024 tokens)
#   - Ollama context window 8192 (OLLAMA_CONTEXT_LENGTH, set for the Ollama app - checked below)
#   - fence-tolerant reader on every answer (no new model calls)
#   - ONLY for bugs still empty: 3 extra answers at temperature 0.8; first that gives a patch
# Each layer is kept separately, so count_check_patches.py reports plain -> +tolerant ->
# +samples on the same bugs.
#
# Resumable: every step skips what is already done - if it stops, run it again.
# Keep the laptop plugged in and awake (it froze in standby on 26 Oct).
#
# Usage:
#   conda activate agentless
#   cd "C:\Users\USER\Documents\IIT\4thYear\FYP\Agentless"
#   .\run_check.ps1
#   (BugsInPy only: .\run_check.ps1 -Only bugsinpy   SWE only: -Only swe_issue)

param([string]$Only = "")

$ErrorActionPreference = "Continue"
$env:OPENAI_API_KEY = "dummy"

$ctx = [Environment]::GetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "User")
if ($ctx -ne "8192") {
    Write-Host "OLLAMA_CONTEXT_LENGTH is '$ctx', not 8192. Set it, then QUIT and restart Ollama:" -ForegroundColor Red
    Write-Host '  [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")'
    exit 1
}

$conds = [ordered]@{
    "swe_issue" = @{ Dataset = "princeton-nlp/SWE-bench"; Bugs = @(
        "mwaskom__seaborn-3190", "matplotlib__matplotlib-25442", "pytest-dev__pytest-7168",
        "django__django-14997", "sympy__sympy-12454", "scikit-learn__scikit-learn-15084",
        "django__django-10097", "django__django-12308", "django__django-15098",
        "django__django-15503", "sympy__sympy-21596", "sympy__sympy-22080") }
    "bugsinpy" = @{ Dataset = "datasets/bugsinpy_check"; Bugs = @(
        "bugsinpy__youtube-dl-22", "bugsinpy__tornado-13", "bugsinpy__httpie-3",
        "bugsinpy__youtube-dl-37", "bugsinpy__youtube-dl-43", "bugsinpy__black-4",
        "bugsinpy__black-14", "bugsinpy__youtube-dl-31") }
}

$started = Get-Date
foreach ($cond in $conds.Keys) {
    if ($Only -and $Only -ne $cond) { continue }
    $c = $conds[$cond]
    $out = "results/check/$cond"
    Write-Host "`n################ $cond ################" -ForegroundColor Cyan

    # 1. plain Agentless chain (stage 1 -> repair, greedy answer)
    .\run_full_chain.ps1 -Bugs $c.Bugs -OutDir $out -Dataset $c.Dataset

    # 2. fence-tolerant re-read of the greedy answer
    Write-Host "`n--- tolerant reader ($cond) ---" -ForegroundColor Cyan
    python -m agentless.critique.tolerant_repair --results_dir $out |
        Tee-Object -FilePath "$out/tolerant_summary.txt"

    # 3. extra samples, only for bugs still empty (and whose repair ran)
    $empty = @(python count_check_patches.py --empty $cond)
    Write-Host "`n--- extra samples for $($empty.Count) still-empty bug(s) ($cond) ---" -ForegroundColor Cyan
    foreach ($bug in $empty) {
        $ran = Get-Content "$out/$bug/repair/args.json" | ConvertFrom-Json
        $sout = "results/check_samples/$cond/$bug/repair"
        if (Test-Path "$sout/output_3_processed.jsonl") { Write-Host "[skip] $bug"; continue }
        if (Test-Path $sout) { Remove-Item -Recurse -Force $sout }   # half-finished: redo this bug
        Write-Host "[run ] $bug  ($(Get-Date -Format HH:mm))" -ForegroundColor Yellow
        python -m agentless.critique.repair_longer --max_tokens 1024 `
            --loc_file $ran.loc_file `
            --output_folder $sout `
            --loc_interval --top_n 3 --context_window 25 `
            --max_samples 4 --skip_greedy `
            --cot --diff_format --gen_and_process `
            --model "qwen2.5-coder:7b" --backend ollama `
            --dataset $ran.dataset `
            --num_threads 1
    }
    if ($empty.Count -gt 0) {
        python -m agentless.critique.tolerant_repair --results_dir "results/check_samples/$cond" --samples 4 |
            Tee-Object -FilePath "results/check_samples/$cond/tolerant_summary.txt"
    }
}

Write-Host "`n=== Done in $([int]((Get-Date) - $started).TotalMinutes) min ===" -ForegroundColor Cyan
python count_check_patches.py
