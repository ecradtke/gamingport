<#
.SYNOPSIS
  K13 Chat (NVIDIA edition) - installer for a Windows 11 / 10 gaming PC with an NVIDIA GPU.

.DESCRIPTION
  Installs the chat side of the K13 AI Hub: the AI server (llama.cpp CUDA build, chat on the NVIDIA GPU) and the
  Streamlit portal. Search uses the K13 over the LAN: its Qdrant database and its embedding model. Nothing from the
  K13's RSS sync, Qdrant, backups or reports is installed here.
  Safe to run repeatedly. Run it as your normal user (no admin needed, except for -OpenFirewall).
  From a Command Prompt:   scripts\install.cmd [options]
  From PowerShell:         powershell -ExecutionPolicy Bypass -File scripts\install.ps1 [options]

.PARAMETER TasksOnly       Only (re)register the Task Scheduler task.
.PARAMETER SkipLlama       Do not install llama.cpp (run scripts\install-llama.ps1 yourself).
.PARAMETER Cuda            llama.cpp CUDA build to download: 12 (default, any driver from 2024 on) or 13 (newest drivers).
.PARAMETER WithLauncher    Also add a "K13 Chat" Start menu + desktop shortcut that opens the portal.
.PARAMETER OpenFirewall    Allow the portal (8501) through Windows Firewall from your LAN (asks for admin rights).
.PARAMETER Python          Python to build the environments with (default: py -3.12, then 3.13, 3.11, then python).
#>
[CmdletBinding()]
param(
    [switch]$TasksOnly, [switch]$SkipLlama, [ValidateSet('12', '13')][string]$Cuda = '12',
    [switch]$WithLauncher, [switch]$OpenFirewall, [string]$Python = ''
)
. "$PSScriptRoot\_lib.ps1"

if ($env:OS -ne 'Windows_NT') { Stop-WithError 'This installer is for Windows.' }

# ---- 1. .env ------------------------------------------------------------------
if (-not (Test-Path -LiteralPath $EnvFile)) {
    Copy-Item (Join-Path $BaseDir '.env.example') $EnvFile
    Write-Ok "Created $EnvFile from .env.example"
    Write-Host "    Edit it now (notepad `"$EnvFile`"): set K13_HOST to the K13's LAN address (and HF_TOKEN if you have one)."
    Write-Host '    Then run scripts\install.cmd again.'
    exit 0
}
# Only you can read .env (it may hold a Hugging Face token): the Windows version of chmod 600
& icacls.exe $EnvFile /inheritance:r /grant:r "$($env:USERNAME):F" /grant:r 'SYSTEM:F' | Out-Null

function Register-K13Tasks {
    Write-Log 'Registering the Task Scheduler task...'
    $ctl = '"' + (Join-Path $PSScriptRoot 'k13ctl.py') + '"'
    $logon = New-ScheduledTaskTrigger -AtLogOn -User ([Security.Principal.WindowsIdentity]::GetCurrent().Name)
    Register-K13Task -Name 'K13 Chat' -Description 'Starts the K13 Chat services (AI server on the NVIDIA GPU, web portal) when you log on.' `
        -Trigger $logon -Arguments "$ctl start all" -TimeLimit (New-TimeSpan -Minutes 10)
    Write-Ok "Task registered: 'K13 Chat' (at logon). See it in Task Scheduler (taskschd.msc)."
}

if ($TasksOnly) { Register-K13Tasks; exit 0 }
$P = Get-K13Paths
if (-not $P.QdrantUrl -or -not $P.EmbedUrl) {
    Stop-WithError "K13_HOST is not set in $EnvFile. Put the K13's LAN address there (e.g. K13_HOST=192.168.4.50), then run this again."
}

# ---- 2. NVIDIA driver -----------------------------------------------------------
$smi = Get-NvidiaSmi
if ($smi) {
    $ErrorActionPreference = 'Continue'
    $gpus = & $smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
    $ErrorActionPreference = 'Stop'
    if ($gpus) { $gpus | ForEach-Object { Write-Ok "NVIDIA GPU: $_" } }
    else { Write-Warn 'nvidia-smi is installed but lists no GPU. Reinstall the NVIDIA driver (nvidia.com/drivers) and reboot.' }
} else {
    Write-Warn 'nvidia-smi not found: install the NVIDIA Game Ready or Studio driver (nvidia.com/drivers), reboot, then rerun.'
}

# ---- 3. Python ----------------------------------------------------------------
function Find-Python {
    $ErrorActionPreference = 'Continue'   # a missing version writes to stderr, which 5.1 would turn into an error
    if ($Python) { return ,@($Python) }
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        foreach ($v in '3.12', '3.13', '3.11') {
            & py.exe "-$v" -c 'import sys' 2>$null
            if ($LASTEXITCODE -eq 0) { return ,@('py.exe', "-$v") }
        }
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { return ,@($cmd.Source) }
    return $null
}
$pyCmd = Find-Python
if (-not $pyCmd) {
    Stop-WithError 'Python 3.11-3.13 not found. Install it with:  winget install Python.Python.3.12   (then open a new terminal and run this again)'
}
$pyExe = $pyCmd[0]; $pyArgs = @($pyCmd | Select-Object -Skip 1)
# (no double quotes inside -c code: Windows PowerShell 5.1 strips them from native-command arguments)
$ver = & $pyExe @pyArgs -c 'import sys; print(sys.version_info[0], sys.version_info[1], sep=chr(46))'
Write-Ok "Using Python $ver ($($pyCmd -join ' '))"

# ---- 3b. Microsoft Visual C++ runtime (llama.cpp's Windows build needs it)
$vc = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue
if ($vc -and $vc.Installed -eq 1) { Write-Ok "Visual C++ runtime $($vc.Version) present." }
elseif (Get-Command winget.exe -ErrorAction SilentlyContinue) {
    Write-Log 'Installing the Microsoft Visual C++ Redistributable (needed by llama.cpp; may show an admin prompt)...'
    & winget.exe install --id Microsoft.VCRedist.2015+.x64 -e --silent --accept-package-agreements --accept-source-agreements | Out-Host
} else {
    Write-Warn 'Microsoft Visual C++ Redistributable missing: install it from https://aka.ms/vs/17/release/vc_redist.x64.exe, then rerun.'
}

# ---- 4. Folders ---------------------------------------------------------------
Write-Log 'Creating folders...'
foreach ($d in $P.Home, $P.Data, $P.Gguf, (Join-Path $P.Data 'run'), (Join-Path $BaseDir 'logs')) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

# ---- 5. Python environments -----------------------------------------------------
Write-Log 'Creating the portal Python environment (.venv)...'
if (-not (Test-Path $P.VenvPy)) { & $pyExe @pyArgs -m venv (Join-Path $BaseDir '.venv') }
& $P.VenvPy -m pip install -q --upgrade pip
& $P.VenvPy -m pip install -q -r (Join-Path $BaseDir 'web\requirements.txt')
if ($LASTEXITCODE -ne 0) { Stop-WithError 'pip could not install web\requirements.txt (see the error above).' }

if (Get-EnvValue 'AI_PYTHON') {
    Write-Log "Using your AI server Python: $($P.AiPy)"
} else {
    if (-not (Test-Path $P.AiPy)) {
        Write-Log 'Creating .venv-ai (FastAPI, small: llama.cpp does the GPU work)...'
        & $pyExe @pyArgs -m venv (Join-Path $BaseDir '.venv-ai')
    }
    & $P.AiPy -m pip install -q --upgrade pip
    & $P.AiPy -m pip install -q -r (Join-Path $BaseDir 'ai\requirements.txt')
    if ($LASTEXITCODE -ne 0) { Write-Warn 'pip could not install every AI server package (see the error above).' }
}
$missing = & $P.AiPy -c "import importlib.util as u; print(' '.join(m for m in ('fastapi','uvicorn','huggingface_hub','requests','psutil') if u.find_spec(m) is None))"
if (-not $missing) { Write-Ok 'The AI server Python has everything it needs.' }
else { Write-Warn "The AI server Python is missing: $missing  ->  `"$($P.AiPy)`" -m pip install -r ai\requirements.txt" }

# ---- 6. llama.cpp (chat engine on the NVIDIA GPU) ------------------------------------
if ($SkipLlama) { Write-Log 'Skipping llama.cpp.' }
elseif (Test-Path $P.LlamaBin) { Write-Ok "llama.cpp already installed ($($P.LlamaBin)). Upgrade with: scripts\install-llama.cmd" }
else {
    try { & "$PSScriptRoot\install-llama.ps1" -Cuda $Cuda -NoRestart } catch { Write-Host $_ -ForegroundColor Red; $global:LASTEXITCODE = 1 }
    if ($LASTEXITCODE -ne 0) { Write-Warn 'llama.cpp install failed; chat will not work until scripts\install-llama.cmd succeeds.' }
}
if (-not (Get-EnvValue 'CHAT_MODEL')) { Set-EnvValue 'CHAT_MODEL' 'Qwen/Qwen3-8B-GGUF:Q4_K_M' 'Chat model for llama.cpp (GGUF, <hf-repo>:<quant>)' }

# ---- 7. Task Scheduler + start ------------------------------------------------------
Register-K13Tasks
Write-Log 'Starting services...'
foreach ($s in 'ai', 'web') { Invoke-K13Ctl restart $s }

if ($OpenFirewall) {
    Write-Log "Opening TCP $($P.WebPort) in Windows Firewall for private networks (admin prompt)..."
    $cmd = "New-NetFirewallRule -DisplayName 'K13 Chat (portal)' -Direction Inbound -Protocol TCP -LocalPort $($P.WebPort) -Profile Private -Action Allow | Out-Null"
    Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList '-NoProfile', '-Command', "Remove-NetFirewallRule -DisplayName 'K13 Chat (portal)' -ErrorAction SilentlyContinue; $cmd"
}

# ---- 8. Verify -------------------------------------------------------------------------
Write-Log 'Checking the link to the K13 (Qdrant + embeddings)...'
Invoke-K13Ctl k13
if ($LASTEXITCODE -ne 0) {
    Write-Warn "The K13 is not fully reachable yet. Chat works without it; search needs it. Fix the K13 side as printed above, then: scripts\k13ctl k13"
}
Write-Log 'Waiting for the AI server (the first start downloads the ~5 GB chat model; this check only waits ~2 min)...'
function Test-Url ([string]$u) { try { Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 3 | Out-Null; 'up' } catch { 'down' } }
for ($i = 1; $i -le 30; $i++) {
    $a = Test-Url "http://127.0.0.1:$($P.AiPort)/healthz"
    $w = Test-Url "http://127.0.0.1:$($P.WebPort)/"
    if ($a -eq 'up' -and $w -eq 'up') { break }
    Write-Host "    ai: $a  web: $w  ($i/30)"; Start-Sleep -Seconds 4
}
if ($WithLauncher) { & "$PSScriptRoot\desktop-launcher.ps1"; if (-not $?) { Write-Warn 'Launcher setup failed; run scripts\desktop-launcher.ps1 again.' } }

$lan = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.PrefixOrigin -in 'Dhcp', 'Manual' -and $_.IPAddress -notlike '169.254*' } | Select-Object -First 1).IPAddress
Write-Host ''
Write-Ok 'Install finished. Next steps:'
Write-Host '  - Status:        scripts\k13ctl status'
Write-Host '  - Watch model:   scripts\k13ctl logs ai   (first start downloads the chat model)'
Write-Host '  - GPU:           scripts\k13ctl gpu       (VRAM, load, temperature)'
Write-Host '  - K13 link:      scripts\k13ctl k13       (Qdrant + embeddings on the K13)'
Write-Host "  - Web portal:    http://localhost:$($P.WebPort)$(if ($lan) { "   (from your LAN: http://${lan}:$($P.WebPort), needs -OpenFirewall)" })"
if (-not $WithLauncher) { Write-Host '  - Shortcut:      scripts\desktop-launcher.ps1   (Start menu + desktop icon that opens the portal)' }
Write-Host '  Services start by themselves each time you log on (Task Scheduler: K13 Chat).'
