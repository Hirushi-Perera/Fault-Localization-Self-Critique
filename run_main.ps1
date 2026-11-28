# Main run for RQ1: patches for the 244-bug SWE-bench Verified CRASH/LOGIC set
# (capstone/swebench_faithfulness_2way.csv), with the patch layers the supervisor approved
# (week of 9 Nov 2026), in this order - each later layer runs only for bugs still empty:
#
#   1. plain     Agentless chain, greedy answer (run_full_chain.ps1, same config as the pilot)
#   2. tolerant  the same answer re-read with the fence-tolerant reader (no model call)
#   3. samples   3 extra answers at temperature 0.8 (--max_samples 4 --skip_greedy)
#   4. rescue    stage 2's related locations added; greedy + 3 samples (make_rescue_locs.py)
# Fixed in advance, as in the check run: one pass per layer, no further retries.
# A patch = applies and changes real code; NOT necessarily a correct fix.
#
# The 13 pilot/check bugs that are also in the 244 are run again here, so every bug in the main
# set comes from the same run and the same folder.
#
# Resumable: every step skips what is already done - if it stops, just run it again.
# Time: ~14 min per bug for layer 1 (check run) = ~57 h for 244 bugs, plus layers 3-4 for the
# bugs still empty. Keep the laptop plugged in and awake (it froze in standby on 26 Oct).
#
# Usage:
#   conda activate agentless
#   cd "C:\Users\USER\Documents\IIT\4thYear\FYP\Agentless"
#   .\run_main.ps1                 # all layers
#   .\run_main.ps1 -From samples   # skip to a later layer (e.g. after layer 1 finished)
#   then:  python collect_patches.py --set main

param([ValidateSet("plain", "samples", "rescue")][string]$From = "plain")

$ErrorActionPreference = "Continue"
$env:OPENAI_API_KEY = "dummy"

$ctx = [Environment]::GetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "User")
if ($ctx -ne "8192") {
    Write-Host "OLLAMA_CONTEXT_LENGTH is '$ctx', not 8192. Set it, then QUIT and restart Ollama:" -ForegroundColor Red
    Write-Host '  [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")'
    exit 1
}

$Group   = "main_swe"
$Out     = "results/main/swe"
$Samples = "results/main_samples/swe"
$Rescue  = "results/main_rescue/swe"
$Dataset = "princeton-nlp/SWE-bench_Verified"
$bugs = @(python -c "import csv; [print(r['instance_id']) for r in csv.DictReader(open('../capstone/swebench_faithfulness_2way.csv', encoding='utf-8'))]")
if ($bugs.Count -ne 244) { Write-Host "Expected 244 bugs, got $($bugs.Count)" -ForegroundColor Red; exit 1 }

$started = Get-Date

function Repair-Answers($locFile, $outDir, $extra) {
    python -m agentless.critique.repair_longer --max_tokens 1024 `
        --loc_file $locFile --output_folder $outDir `
        --loc_interval --top_n 3 --context_window 25 `
        --max_samples 4 @extra `
        --cot --diff_format --gen_and_process `
        --model "qwen2.5-coder:7b" --backend ollama `
        --dataset $Dataset --num_threads 1
}

# ---- layers 1 + 2: plain chain, then the tolerant reader ----
if ($From -eq "plain") {
    Write-Host "`n######## layer 1: plain Agentless chain, $($bugs.Count) bugs ########" -ForegroundColor Cyan
    .\run_full_chain.ps1 -Bugs $bugs -OutDir $Out -Dataset $Dataset
    Write-Host "`n######## layer 2: tolerant reader ########" -ForegroundColor Cyan
    python -m agentless.critique.tolerant_repair --results_dir $Out |
        Tee-Object -FilePath "$Out/tolerant_summary.txt"
}

# ---- layer 3: 3 extra answers at temperature 0.8, bugs still empty ----
if ($From -in @("plain", "samples")) {
    $empty = @(python collect_patches.py --empty $Group)
    Write-Host "`n######## layer 3: extra samples for $($empty.Count) still-empty bug(s) ########" -ForegroundColor Cyan
    $i = 0
    foreach ($bug in $empty) {
        $i++
        $ran = Get-Content "$Out/$bug/repair/args.json" | ConvertFrom-Json
        $sout = "$Samples/$bug/repair"
        if (Test-Path "$sout/output_3_processed.jsonl") { Write-Host "[skip] $bug"; continue }
        if (Test-Path $sout) { Remove-Item -Recurse -Force $sout }   # half-finished: redo this bug
        Write-Host "[$i/$($empty.Count)] $bug  ($(Get-Date -Format HH:mm))" -ForegroundColor Yellow
        Repair-Answers $ran.loc_file $sout @("--skip_greedy")
    }
    if ($empty.Count -gt 0) {
        python -m agentless.critique.tolerant_repair --results_dir $Samples --samples 4 |
            Tee-Object -FilePath "$Samples/tolerant_summary.txt"
    }
}

# ---- layer 4: rescue (wider locations), bugs still empty ----
python make_rescue_locs.py --group $Group
$todo = @(python make_rescue_locs.py --group $Group --list)
Write-Host "`n######## layer 4: rescue for $($todo.Count) bug(s) ########" -ForegroundColor Cyan
$i = 0
foreach ($line in $todo) {
    $i++
    $run, $rescue, $bug = $line -split " "
    $rout = "$rescue/$bug/repair"
    if (Test-Path "$rout/output_3_processed.jsonl") { Write-Host "[skip] $bug"; continue }
    if (Test-Path $rout) { Remove-Item -Recurse -Force $rout }   # half-finished: redo this bug
    Write-Host "[$i/$($todo.Count)] $bug  ($(Get-Date -Format HH:mm))" -ForegroundColor Yellow
    Repair-Answers "$rescue/$bug/loc_rescue.jsonl" $rout @()
}
if ($todo.Count -gt 0) {
    python -m agentless.critique.tolerant_repair --results_dir $Rescue --samples 4 |
        Tee-Object -FilePath "$Rescue/tolerant_summary.txt"
}

Write-Host "`n=== Done in $([int]((Get-Date) - $started).TotalMinutes) min ===" -ForegroundColor Cyan
python collect_patches.py --set main
