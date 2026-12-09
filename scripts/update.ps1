<#
.SYNOPSIS
  Pull the latest code, refresh Python packages and scheduled tasks, and restart the services.
#>
. "$PSScriptRoot\_lib.ps1"
Set-Location $BaseDir
$P = Get-K13Paths
Write-Log 'Pulling latest code...'
& git pull --ff-only
if ($LASTEXITCODE -ne 0) { Stop-WithError 'git pull failed (local changes?). Fix it, then run this again.' }
Write-Log 'Updating Python packages...'
& $P.VenvPy -m pip install -q -U -r web\requirements.txt
& $P.AiPy -m pip install -q -U -r ai\requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Warn 'AI server packages not updated' }
& "$PSScriptRoot\install.ps1" -TasksOnly
if (-not (Test-Path $P.LlamaBin)) {
    Write-Log 'llama-server not found: installing llama.cpp (chat engine)...'
    & "$PSScriptRoot\install-llama.ps1" -NoRestart
} else {
    $build = Get-Content -LiteralPath (Join-Path $P.LlamaDir 'K13_BUILD') -ErrorAction SilentlyContinue
    Write-Log "llama.cpp already installed ($(if ($build) { $build } else { $P.LlamaBin })). Upgrade with: scripts\install-llama.cmd"
}
Invoke-K13Ctl restart ai
Invoke-K13Ctl restart web
Write-Ok 'Updated. Check with: scripts\k13ctl status'
