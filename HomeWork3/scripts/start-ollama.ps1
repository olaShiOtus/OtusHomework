$ErrorActionPreference = "Stop"

$composeFile = Join-Path $PSScriptRoot "..\docker-compose.yml"
$model = "qwen2.5-coder:3b"

docker compose -f $composeFile up -d
if ($LASTEXITCODE -ne 0) {
    throw "Failed to start Ollama with Docker Compose."
}

$deadline = (Get-Date).AddMinutes(5)
$ready = $false
$lastError = "Ollama did not become ready before the timeout."
while ((Get-Date) -lt $deadline) {
    try {
        $null = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 3
        $ready = $true
        break
    }
    catch {
        $lastError = $_.Exception.Message
        Start-Sleep -Seconds 2
    }
}

if (-not $ready) {
    throw "Ollama did not become ready: $lastError"
}

docker compose -f $composeFile exec -T ollama ollama pull $model
if ($LASTEXITCODE -ne 0) {
    throw "Failed to download the Ollama model '$model'."
}

Write-Host "Ollama is ready at http://localhost:11434 with model $model."
