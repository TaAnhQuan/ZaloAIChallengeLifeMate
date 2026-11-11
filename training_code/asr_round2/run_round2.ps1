# ASR round 2 (release path, ceiling, cross-fit, numbers/names, final retrain): stage launcher.
# From the repo root:  .\training_code\asr_round2\run_round2.ps1 -Stage <name> [-Background]
#   status | preflight | tests                      housekeeping
#   A3        parity: tuned ASR through the public runner on the 200 validation ids (validation look 1)
#   A4a       public test, Ollama qwen3.5:4b, --dev-submission (quick leaderboard file)
#   A4b       public test, pinned Qwen3.5-4B production backend (release candidate)
# -Background runs the stage in a hidden PowerShell with a log under reports\asr\round2\logs\.
# GPU stages run gpu_preflight first (one GPU job at a time; Ollama models are unloaded).
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("status", "preflight", "tests", "A3", "A4a", "A4b", "B0", "B1", "B2", "B3", "QUEUE1", "D", "Dsmoke", "C",
                 "G1", "G2", "G3", "G4", "QUEUE2", "QUEUE3", "Ehint")]
    [string]$Stage,
    [string]$Variant = "P0",
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$agentPy = Join-Path $root ".runtime\agent-venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root ".runtime\huggingface" }
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$logs = "reports\asr\round2\logs"
$runs = "reports\round2-runs"
New-Item -ItemType Directory -Force $logs, $runs | Out-Null

$model = ".runtime\asr-finetune\small-run1\merged"
$manifest = ".runtime\asr-finetune\round2\model_manifests\small-run1.json"
$asrFlags = @("--asr-model-dir", $model, "--asr-beams", "5", "--asr-model-manifest", $manifest)
$agentFlags = @("--guard-mode", "enforce", "--demonstrations", "configs\agent_demonstrations_v1.json")
$ollamaFlags = @("--backend", "ollama", "--ollama-model", "qwen3.5:4b")

if ($Background) {
    $log = "$logs\$Stage.log"
    Start-Process powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $PSCommandPath, "-Stage", $Stage, "-Variant", $Variant) `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden
    Write-Host "Started '$Stage' in the background. This message is normal, not an error."
    Write-Host "Progress:  Get-Content $log -Tail 3   (done when it ends with: Stage '$Stage' finished.)"
    Write-Host "A real failure shows 'Traceback' or 'Error' in:  Get-Content $log.err -Tail 20"
    return
}

# Native stderr (Hugging Face warnings, progress bars) must not become PowerShell errors: merge it as plain text.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $Exe @Arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE; $ErrorActionPreference = $old
    if ($code -ne 0) { throw "failed (exit $code): $Exe $Arguments" }
}
function Run-Py { Invoke-Native $py (@("-B") + $args) }
function Run-Agent { Invoke-Native $agentPy (@("-u", "-B") + $args) }

# The run behind the 28.51 score (reports\validation-asr-small-ft-beam5) became unverifiable when hand-off sources changed
# (prepare_asr.py, audio_inputs.py); a fresh verified run with the same model is created by stage BASR (validation look 2).
$asrRun = "$runs\B-validation-asr"
$patchDir = ".runtime\asr-finetune\round2\patched"

# One agent benchmark on the frozen 200 validation cases (same settings as the 28.51 run) plus its score report.
function Bench([string]$Name, [string[]]$ModeArgs, [string]$Recognition) {
    & "$PSScriptRoot\gpu_preflight.ps1"
    $out = "$runs\$Name"
    Run-Py -u -m codes.agent.benchmark --model qwen3.5 @ollamaFlags --suite splits\val_ids.json --protocol grounded `
        --constrain-json --guard-mode enforce --demonstrations configs\agent_demonstrations_v1.json --seconds 28 `
        @ModeArgs --output-dir "$out\qwen35-asr"
    $report = @("--run-dir", "$out\qwen35-asr", "--ids-file", "splits\val_ids.json", "--output-dir", "$out\report", "--allow-non-production")
    if ($Recognition) { $report += @("--recognition-run", $Recognition) }
    Run-Py -m codes.evaluation.benchmark_report @report
    Run-Py -m training_code.asr_round2.paired_bootstrap --new "$out\report" --base reports\validation-agent-small-ft-beam5\report
}
function Run-Stage([string]$Name, [string]$Var) {
    switch ($Name) {
        "BASR" {
            if (-not (Test-Path "$asrRun\manifest.json")) {
                & "$PSScriptRoot\gpu_preflight.ps1"
                Run-Py -m training_code.asr_round2.validation_looks --consume "B fresh verified recognition run (hand-off sources changed after the 28.51 run)" --key $asrRun
                Run-Py -m codes.agent.prepare_asr --split train --ids-file splits\val_ids.json --asr-python $py @asrFlags --output-dir $asrRun
            }
            Run-Py -m training_code.asr_round2.compare_recognition --new "$asrRun\asr\recognized.jsonl" `
                --ref reports\validation-asr-small-ft-beam5\asr\recognized.jsonl --output reports\asr\round2\B_asr_vs_28.51.md --expect-raw-wer 13.20
        }
        "B0" {
            if (-not (Test-Path "$patchDir\patch_stats.json")) {
                Run-Py -m training_code.asr_round2.gold_patch --recognition "$asrRun\asr\recognized.jsonl" --out-dir $patchDir
            }
        }
        "B1" { Bench "B1-noise-floor" @("--text-mode", "verified_asr", "--recognition-run", $asrRun) $asrRun }
        "B2" { Bench "B2-gold-ceiling" @("--text-mode", "gold") $null }
        "B3" {
            Bench "B3-patched-$Var" @("--text-mode", "patched", "--recognition-run", $asrRun, "--patched-transcripts",
                "$patchDir\patched_$Var.jsonl", "--allow-experimental") $null
        }
        "A4a" {
            & "$PSScriptRoot\gpu_preflight.ps1"
            Run-Py -u -m codes.agent.infer --split public_test --asr-python $py @asrFlags @ollamaFlags @agentFlags --dev-submission --output-dir "$runs\A4a-public-ollama-dev"
        }
    }
}

$cf = ".runtime\asr-finetune\round2\crossfit"
function Train-Decode-Fold([int]$k) {
    & "$PSScriptRoot\gpu_preflight.ps1"
    $dir = "$cf\model_fold$k"
    if (-not (Test-Path "$dir\merged\model_manifest.json")) {
        $resume = @(); if (Test-Path "$dir\checkpoints") { $resume = @("--resume") }
        Run-Py -u -m training_code.asr_round2.train_fixed --train-manifest "$cf\fold${k}_train.jsonl" `
            --check-heldout "$cf\fold${k}_heldout.jsonl" --dev-fold $k --output-dir $dir @resume
    }
    Run-Py -u -m training_code.asr_round2.decode_manifest --model "$dir\merged" --manifest "$cf\fold${k}_heldout.jsonl" `
        --output "$cf\hyp_fold$k.jsonl" --beams 5
}

$finalDir = ".runtime\asr-finetune\round2\final-run1"
$finalAsr = "$runs\G-validation-asr"

switch ($Stage) {
    "Ehint" {
        # Phase E end-to-end check: the same validation run as the 28.51 one, with the number/time readings hint switched on.
        Bench "E-number-hints" @("--text-mode", "verified_asr", "--recognition-run", $asrRun, "--number-hints") $asrRun
    }
    "QUEUE3" {
        # After the final retraining (G1): validation decode (look 3), end-to-end run, determinism check, number-hint run.
        foreach ($s in "G2", "G3", "G4", "Ehint") {
            Write-Host "=== $s $(Get-Date)"
            & powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath -Stage $s
            if ($LASTEXITCODE -ne 0) { throw "stage $s failed (exit $LASTEXITCODE)" }
        }
    }
    "QUEUE2" {
        foreach ($s in "BASR", "B0", "B1", "B2") { Write-Host "=== $s $(Get-Date)"; Run-Stage $s "" }
        foreach ($v in "P0", "P1", "P2", "P3", "P1P2", "ALL") { Write-Host "=== B3 $v $(Get-Date)"; Run-Stage "B3" $v }
    }
    "G1" {
        # Final retrain: training pool + the 100 hold-out samples (validation and the 35 reserved ids stay out; guard first).
        & "$PSScriptRoot\gpu_preflight.ps1"
        $resume = @(); if (Test-Path "$finalDir\checkpoints") { $resume = @("--resume") }
        Run-Py -u -m training_code.asr_round2.train_fixed --train-manifest .runtime\asr-finetune\data\train.jsonl `
            .runtime\asr-finetune\data\holdout.jsonl --allow-holdout --deterministic --output-dir $finalDir @resume
    }
    "G2" {
        # One decode of the validation clips (look 2 of 3) serves both the ASR metrics and the end-to-end run.
        & "$PSScriptRoot\gpu_preflight.ps1"
        Run-Py -m training_code.asr_round2.validation_looks --consume "G final model: validation decode (prepare_asr)" --key $finalAsr
        Run-Py -m codes.agent.prepare_asr --split train --ids-file splits\val_ids.json --asr-python $py `
            --asr-model-dir "$finalDir\merged" --asr-beams 5 --asr-model-manifest "$finalDir\merged\model_manifest.json" --output-dir $finalAsr
        Run-Py -m training_code.asr_round2.recognition_to_hyp --recognition-run $finalAsr --output "$finalAsr\hyp_validation.jsonl"
        Run-Py -m training_code.asr_round2.score_hyp --hyp "$finalAsr\hyp_validation.jsonl" --name final-validation --bootstrap `
            --output-json reports\asr\round2\G_validation_score.json --output-md reports\asr\round2\G_validation_score.md
    }
    "G3" { Bench "G-final-e2e" @("--text-mode", "verified_asr", "--recognition-run", $finalAsr) $finalAsr }
    "G4" {
        # Determinism: the same 30 hold-out samples decoded twice by the final model.
        & "$PSScriptRoot\gpu_preflight.ps1"
        foreach ($n in 1, 2) {
            Run-Py -u -m training_code.asr_round2.decode_manifest --model "$finalDir\merged" --manifest .runtime\asr-finetune\data\holdout.jsonl `
                --output "$finalDir\determinism_$n.jsonl" --beams 5 --limit-samples 30
        }
        Run-Py -m training_code.asr_round2.determinism_check --a "$finalDir\determinism_1.jsonl" --b "$finalDir\determinism_2.jsonl" --output reports\asr\round2\G_determinism.md
    }
    "C" {
        # Phase C: the two augmented round-1 models on the clean hold-out and its 7 shifted copies (beam 5), then the report.
        $sets = [ordered]@{ clean = ".runtime\asr-finetune\data\holdout.jsonl" }
        foreach ($c in "noise15", "noise10", "reverb", "speed090", "speed110", "codec", "mixed") { $sets[$c] = ".runtime\asr-finetune\round2\shifted\holdout__$c.jsonl" }
        New-Item -ItemType Directory -Force ".runtime\asr-finetune\round2\phaseC", "reports\asr\round2\phaseC_data" | Out-Null
        foreach ($m in "small-aug", "small-full-aug") {
            & "$PSScriptRoot\gpu_preflight.ps1"
            foreach ($name in $sets.Keys) {
                $hyp = ".runtime\asr-finetune\round2\phaseC\hyp_${m}_$name.jsonl"
                Run-Py -u -m training_code.asr_round2.decode_manifest --model ".runtime\asr-finetune\$m\merged" --manifest $sets[$name] --output $hyp --beams 5
                Run-Py -m training_code.asr_round2.score_hyp --hyp $hyp --name "${m}_$name" --output-json "reports\asr\round2\phaseC_data\score_${m}_$name.json"
            }
        }
        Run-Py -m training_code.asr_round2.phase_c_report --output reports\asr\round2\phase-C.md
    }
    "D" {
        if (-not (Test-Path "$cf\folds.json")) { Run-Py -m training_code.asr_round2.crossfit_folds }
        foreach ($k in 0, 1, 2) { Write-Host "=== fold $k $(Get-Date)"; Train-Decode-Fold $k }
        Run-Py -m training_code.asr_round2.crossfit_collect
    }
    "Dsmoke" {
        # 4 optimizer steps on fold 0 to prove the trainer, guard, merge and manifest work (output is thrown away afterwards)
        & "$PSScriptRoot\gpu_preflight.ps1"
        Run-Py -u -m training_code.asr_round2.train_fixed --train-manifest "$cf\fold0_train.jsonl" --check-heldout "$cf\fold0_heldout.jsonl" `
            --dev-fold 0 --output-dir ".runtime\asr-finetune\round2\smoke_train_fixed" --max-steps 4 --workers 0
    }
    "QUEUE1" {
        foreach ($s in "A4a", "B0", "B1", "B2") { Write-Host "=== $s $(Get-Date)"; Run-Stage $s "" }
        foreach ($v in "P0", "P1", "P2", "P3", "P1P2", "ALL") { Write-Host "=== B3 $v $(Get-Date)"; Run-Stage "B3" $v }
    }
    "B0" { Run-Stage "B0" "" }
    "B1" { Run-Stage "B1" "" }
    "B2" { Run-Stage "B2" "" }
    "B3" { Run-Stage "B3" $Variant }
    "status" {
        Run-Py -m training_code.asr_round2.validation_looks --status
        & "$PSScriptRoot\gpu_preflight.ps1" -Force
    }
    "preflight" { & "$PSScriptRoot\gpu_preflight.ps1" }
    "tests" {
        Run-Py -m unittest tests.test_asr_metrics tests.test_asr_round2_guard tests.test_asr_round2_tools tests.test_asr_round2_setup tests.test_asr_model_manifest -v
    }
    "A3" {
        & "$PSScriptRoot\gpu_preflight.ps1"
        $out = "$runs\A3-parity-val"
        $ids = (Get-Content splits\val_ids.json -Raw | ConvertFrom-Json).ids
        Run-Py -m training_code.asr_round2.validation_looks --consume "A3 parity: infer on the validation ids" --key $out
        Run-Py -u -m codes.agent.infer --split train --ids @ids --asr-python $py @asrFlags @ollamaFlags @agentFlags --output-dir $out
        Run-Py -m training_code.asr_round2.compare_recognition --new "$out\asr\recognized.jsonl" `
            --ref reports\validation-asr-small-ft-beam5\asr\recognized.jsonl --output reports\asr\round2\A3_parity.md --expect-raw-wer 13.20
    }
    "A4a" {
        & "$PSScriptRoot\gpu_preflight.ps1"
        Run-Py -u -m codes.agent.infer --split public_test --asr-python $py @asrFlags @ollamaFlags @agentFlags --dev-submission --output-dir "$runs\A4a-public-ollama-dev"
    }
    "A4b" {
        & "$PSScriptRoot\gpu_preflight.ps1"
        Run-Agent -m codes.agent.infer --split public_test --asr-python $py @asrFlags --backend transformers --model qwen3.5 @agentFlags --output-dir "$runs\A4b-public-pinned"
    }
}
Write-Host "Stage '$Stage' finished."
