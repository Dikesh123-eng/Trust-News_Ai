$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Url = "http://127.0.0.1:8000"

if (-not (Test-Path $VenvPython)) { exit 1 }

# Check if API is already running
$Running = $false
try {
    if ((Invoke-WebRequest -Uri "$Url/health" -UseBasicParsing -TimeoutSec 1).StatusCode -eq 200) {
        $Running = $true
    }
} catch {}

# Start Uvicorn silently in background (no PowerShell window)
if (-not $Running) {
    Start-Process -FilePath $VenvPython `
        -ArgumentList "-m uvicorn backend.main:app --reload --port 8000" `
        -WorkingDirectory $Root `
        -WindowStyle Hidden

    for ($i = 0; $i -lt 30; $i++) {
        try {
            if ((Invoke-WebRequest -Uri "$Url/health" -UseBasicParsing -TimeoutSec 1).StatusCode -eq 200) { break }
        } catch {
            Start-Sleep -Milliseconds 400
        }
    }
}

# Seedha default browser open karo
Start-Process $Url
