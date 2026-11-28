# Trial (26 Oct 2026, not yet approved by the supervisor): re-run ONLY the repair step for
# the 6 bugs whose answer was cut off at Agentless's 1024-token limit, allowing 2048 tokens.
# Localization is reused from the original runs; output goes to results/repair_2048/ so the
# original results are untouched. To revert: delete results/repair_2048.
#
# Needs Ollama's context window raised first (default 4096 is too small for a ~3.5k-token
# prompt plus a 2k-token answer) - see the instructions given with this script.
#
# Usage:
#   conda activate agentless
#   cd "C:\Users\USER\Documents\IIT\4thYear\FYP\Agentless"
#   .\run_repair_longer.ps1
#   python -m agentless.critique.tolerant_repair --results_dir results/repair_2048/<run>

$env:OPENAI_API_KEY = "dummy"
$started = Get-Date

$cutOff = @(
    "pilot_full_v2/django__django-12262",
    "pilot_full_v2/scikit-learn__scikit-learn-10908",
    "pilot_full_v2/scikit-learn__scikit-learn-25973",
    "multifile/django__django-10554",
    "swebench_noissue/django__django-11734",
    "swebench_noissue/django__django-12262"
)

foreach ($item in $cutOff) {
    $run, $bug = $item.Split("/")
    $ran = Get-Content "results/$run/$bug/repair/args.json" | ConvertFrom-Json
    $out = "results/repair_2048/$run/$bug/repair"
    if (Test-Path "$out/output_0_processed.jsonl") {
        Write-Host "[skip] $item"
        continue
    }
    Write-Host "[run ] $item" -ForegroundColor Yellow
    python -m agentless.critique.repair_longer --max_tokens 2048 `
        --loc_file $ran.loc_file `
        --output_folder $out `
        --loc_interval --top_n 3 --context_window 25 --max_samples 1 `
        --cot --diff_format --gen_and_process `
        --model "qwen2.5-coder:7b" --backend ollama `
        --dataset $ran.dataset `
        --num_threads 1
}

Write-Host "=== Done in $([int]((Get-Date) - $started).TotalMinutes) min ===" -ForegroundColor Cyan
