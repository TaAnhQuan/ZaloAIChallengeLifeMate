# PhoWhisper-small LoRA fine-tuning, one stage at a time, using the project's .venv (no .runtime venvs).
# Run from the repository root:
#   .\training_code\asr_finetune\run_small.ps1 -Stage install
#   .\training_code\asr_finetune\run_small.ps1 -Stage download
#   .\training_code\asr_finetune\run_small.ps1 -Stage data
#   .\training_code\asr_finetune\run_small.ps1 -Stage baseline
#   .\training_code\asr_finetune\run_small.ps1 -Stage train   [-Run small-run1]
#   .\training_code\asr_finetune\run_small.ps1 -Stage eval    [-Run small-run1]      # hold-out
#   .\training_code\asr_finetune\run_small.ps1 -Stage validate [-Run small-run1]     # once, at the very end
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("install", "download", "data", "baseline", "train", "eval", "validate")]
    [string]$Stage,
    [string]$Run = "small-run1",
    [int]$BatchSize = 8,
    [int]$GradAccum = 2,
    [double]$Lr = 0,            # 0 = script default for the mode (5e-4 LoRA here, 1e-5 with -Full)
    [double]$Epochs = 3,
    [switch]$Full,              # train all weights instead of LoRA (try -BatchSize 4 -GradAccum 4 first)
    [switch]$Augment,           # speed + noise augmentation of the training audio
    [switch]$SpecAugment,       # SpecAugment masks inside the model
    [switch]$AddHoldout,        # final model: also train on the hold-out clips
    [int]$Beams = 1,            # eval/validate/baseline only: beam search width (1 = greedy)
    [int]$NoRepeatNgram = 0     # eval/validate/baseline only: forbid repeated n-grams of this size
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Missing $py. Create the venv first (python -m venv .venv)." }

$env:PYTHONUTF8 = "1"
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $root ".runtime\huggingface" }
$env:HF_HUB_OFFLINE = "1"          # everything except 'download' runs offline
$modelId = "vinai/PhoWhisper-small"
$revision = "a86b604c346caf7148c37512eafe783a16420adb"
$data = ".runtime\asr-finetune\data"
$outDir = ".runtime\asr-finetune\$Run"

function Invoke-Py {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): python $args" }
}
$decode = @()
if ($Beams -gt 1) { $decode += @("--beams", $Beams) }
if ($NoRepeatNgram -gt 0) { $decode += @("--no-repeat-ngram", $NoRepeatNgram) }
function Get-SmallSnapshot {
    $dir = Join-Path $env:HF_HOME "hub\models--vinai--PhoWhisper-small\snapshots\$revision"
    if (-not (Test-Path $dir)) { throw "PhoWhisper-small not downloaded. Run: -Stage download" }
    return $dir
}

switch ($Stage) {
    "install" {
        # peft + accelerate only. transformers stays at 4.57.1 (the ASR library's pinned version).
        Invoke-Py -m pip install peft accelerate
        Invoke-Py -m pip install "transformers==4.57.1" "huggingface_hub==0.36.2"
        Invoke-Py -m pip freeze | Out-File -Encoding utf8 .runtime\venv-freeze.txt
        Invoke-Py -c "import torch, transformers, peft, accelerate; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('transformers', transformers.__version__); print('peft', peft.__version__, 'accelerate', accelerate.__version__)"
    }
    "download" {
        $env:HF_HUB_OFFLINE = "0"
        Invoke-Py training_code\asr_finetune\download_model.py --model-id $modelId --revision $revision
    }
    "data" {
        Invoke-Py training_code\asr_finetune\prepare_data.py
    }
    "baseline" {
        New-Item -ItemType Directory -Force reports | Out-Null
        Invoke-Py training_code\asr_finetune\eval_wer.py --model (Get-SmallSnapshot) `
            --manifest "$data\holdout.jsonl" --output reports\asr-ft-small-baseline-holdout.md @decode
    }
    "train" {
        Get-SmallSnapshot | Out-Null
        $train = @("--batch-size", $BatchSize, "--grad-accum", $GradAccum, "--epochs", $Epochs, "--output-dir", $outDir)
        if ($Lr -gt 0) { $train += @("--lr", $Lr) } elseif (-not $Full) { $train += @("--lr", "5e-4") }
        if ($Full) { $train += "--full" }
        if ($Augment) { $train += "--augment" }
        if ($SpecAugment) { $train += "--spec-augment" }
        if ($AddHoldout) { $train += "--add-holdout" }
        Invoke-Py training_code\asr_finetune\train_lora.py --model-id $modelId --revision $revision @train
    }
    "eval" {
        Invoke-Py training_code\asr_finetune\eval_wer.py --model "$outDir\merged" `
            --manifest "$data\holdout.jsonl" --output "reports\asr-ft-$Run-holdout$($decode -join '' -replace '--','-' -replace ' ','').md" @decode
    }
    "validate" {
        Invoke-Py training_code\asr_finetune\eval_wer.py --model "$outDir\merged" `
            --manifest "$data\validation.jsonl" --output "reports\asr-ft-$Run-validation$($decode -join '' -replace '--','-' -replace ' ','').md" @decode
    }
}
Write-Host "Stage '$Stage' finished."
