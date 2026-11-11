# GPU preflight for round-2 jobs: show the GPU, unload any Ollama model, refuse to start if something else holds the GPU.
# Usage:  .\training_code\asr_round2\gpu_preflight.ps1 [-MaxUsedMiB 3000] [-Force]
# Ollama jobs and training must never overlap on the 12 GB card. Uses the Ollama HTTP API (it does not start the app).
param([int]$MaxUsedMiB = 3000, [switch]$Force)

$ErrorActionPreference = "Stop"
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader

try {
    $loaded = (Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/ps" -TimeoutSec 3).models
} catch { $loaded = @() }
foreach ($m in $loaded) {
    Write-Host "Unloading Ollama model $($m.name)"
    # keep_alive = 0 unloads the model; the HTTP API avoids `ollama stop`, whose spinner on stderr breaks $ErrorActionPreference=Stop
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:11434/api/generate" -ContentType "application/json" `
        -Body (@{ model = $m.name; keep_alive = 0 } | ConvertTo-Json) -TimeoutSec 30 | Out-Null
}
if ($loaded.Count) { Start-Sleep -Seconds 3 }

$used = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
Write-Host "GPU memory in use: $used MiB (limit $MaxUsedMiB)"
if ($used -gt $MaxUsedMiB -and -not $Force) {
    throw "GPU preflight failed: $used MiB are in use by another process. Close it or pass -Force."
}
Write-Host "GPU preflight OK"
