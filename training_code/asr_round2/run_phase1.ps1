# ASR round 2, Phase 1 (diagnostics, no training). You run this; every stage can go to the background with a log.
# From the repo root, in this order:
#   .\training_code\asr_round2\run_phase1.ps1 -Stage tests                    # CPU, seconds
#   .\training_code\asr_round2\run_phase1.ps1 -Stage guard                    # CPU: split guard on the round-1 train manifest
#   .\training_code\asr_round2\run_phase1.ps1 -Stage decode-holdout -Background   # GPU, about 8 min (1-best + 5-best)
#   .\training_code\asr_round2\run_phase1.ps1 -Stage score-holdout            # CPU: stops (exit 2) if raw WER is not 11.91%
#   .\training_code\asr_round2\run_phase1.ps1 -Stage decode-validation -Background  # GPU, about 15 min
#   .\training_code\asr_round2\run_phase1.ps1 -Stage score-validation         # CPU: stops if raw WER is not 13.20%
#   .\training_code\asr_round2\run_phase1.ps1 -Stage shift                    # CPU: renders the shifted holdout audio
#   .\training_code\asr_round2\run_phase1.ps1 -Stage decode-shift -Background # GPU, about 25 min
#   .\training_code\asr_round2\run_phase1.ps1 -Stage score-shift              # CPU
#   .\training_code\asr_round2\run_phase1.ps1 -Stage coverage                 # CPU
#   .\training_code\asr_round2\run_phase1.ps1 -Stage report                   # CPU: reports\asr\phase1_tables.md
# Check a background job:  Get-Content reports\asr\logs\<stage>.log -Tail 5   (the stage prints this command too)
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("tests", "guard", "decode-holdout", "score-holdout", "decode-validation", "score-validation",
                 "shift", "decode-shift", "score-shift", "coverage", "report")]
    [string]$Stage,
    [string]$Model = ".runtime\asr-finetune\small-run1\merged",
    [int]$Beams = 5,
    [int]$Nbest = 5,
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root ".runtime\huggingface" }
$env:HF_HUB_OFFLINE = "1"

$r2 = ".runtime\asr-finetune\round2"
$data = ".runtime\asr-finetune\data"
$work = "$r2\phase1"
$out = "reports\asr\phase1_data"
$shifted = "$r2\shifted"
$conditions = @("noise15", "noise10", "reverb", "speed090", "speed110", "codec", "mixed")
New-Item -ItemType Directory -Force $work, $out, "reports\asr\logs" | Out-Null

if ($Background) {
    $log = "reports\asr\logs\phase1-$Stage.log"
    $args2 = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $PSCommandPath, "-Stage", $Stage, "-Model", $Model,
               "-Beams", $Beams, "-Nbest", $Nbest)
    Start-Process powershell -ArgumentList $args2 -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden
    Write-Host "Started '$Stage' in the background. This message is normal, not an error."
    Write-Host "Progress:  Get-Content $log -Tail 3        (done when it ends with: Stage '$Stage' finished.)"
    Write-Host "The .err file only holds Hugging Face warnings; a real failure shows 'Traceback' or 'Error' there:"
    Write-Host "           Get-Content $log.err -Tail 20"
    return
}

function Run-Py { & $py -B @args; if ($LASTEXITCODE -ne 0) { throw "failed (exit $LASTEXITCODE): python $args" } }
function Decode($name, $manifest, $nbest) {
    $extra = @(); if ($nbest -gt 0) { $extra = @("--nbest", $nbest) }
    Run-Py -m training_code.asr_round2.decode_manifest --model $Model --manifest $manifest --output "$work\hyp_$name.jsonl" --beams $Beams @extra
}
function Score($name, $expect) {
    $extra = @(); if ($expect) { $extra = @("--expect-raw-wer", $expect) }
    Run-Py -m training_code.asr_round2.score_hyp --hyp "$work\hyp_$name.jsonl" --name $name --output-json "$out\score_$name.json" --output-md "$out\score_$name.md" @extra
}

switch ($Stage) {
    "tests" {
        Run-Py -m unittest tests.test_asr_metrics tests.test_asr_round2_guard tests.test_asr_round2_tools -v
    }
    "guard" {
        Run-Py -m training_code.asr_round2.split_guard --manifest "$data\train.jsonl"
    }
    "decode-holdout"    { Decode "holdout" "$data\holdout.jsonl" $Nbest }
    "score-holdout"     { Score "holdout" "11.91" }
    "decode-validation" { Decode "validation" "$data\validation.jsonl" $Nbest }
    "score-validation"  { Score "validation" "13.20" }
    "shift" {
        Run-Py -m training_code.asr_round2.shift_audio --manifest "$data\holdout.jsonl" --name holdout --out-root $shifted
    }
    "decode-shift" {
        foreach ($c in $conditions) { Decode "holdout_shift_$c" "$shifted\holdout__$c.jsonl" 0 }
    }
    "score-shift" {
        foreach ($c in $conditions) { Score "holdout_shift_$c" $null }
    }
    "coverage" {
        foreach ($s in "validation", "holdout") {
            Run-Py -m training_code.asr_round2.prompt_coverage --manifest "$data\$s.jsonl" --name $s --output-json "$out\coverage_$s.json"
        }
    }
    "report" {
        Run-Py -m training_code.asr_round2.compare phase1 --data-dir $out --output reports\asr\phase1_tables.md
    }
}
Write-Host "Stage '$Stage' finished."
