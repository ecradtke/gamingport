<#
.SYNOPSIS
  Diagnose why the chat model runs on the CPU instead of the NVIDIA GPU, and whether the K13 is reachable.
  Read-only: it changes nothing. Paste the whole output when asking for help.
  Usage: scripts\diagnose-gpu.cmd
#>
. "$PSScriptRoot\_lib.ps1"
$ErrorActionPreference = 'Continue'
$P = Get-K13Paths
function Hdr ([string]$t) { Write-Host "`n===== $t =====" }

Hdr 'System'
$os = Get-CimInstance Win32_OperatingSystem
Write-Host "OS: $($os.Caption) $($os.Version) (build $($os.BuildNumber))"
Write-Host "CPU: $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
Write-Host "RAM: $([math]::Round($os.TotalVisibleMemorySize / 1MB, 1)) GB total, $([math]::Round($os.FreePhysicalMemory / 1MB, 1)) GB free"

$vc = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64' -ErrorAction SilentlyContinue
Write-Host "Visual C++ runtime: $(if ($vc -and $vc.Installed -eq 1) { $vc.Version } else { 'MISSING (winget install Microsoft.VCRedist.2015+.x64)' })"

Hdr 'Display adapters (Windows)'
Get-CimInstance Win32_VideoController | ForEach-Object { Write-Host "GPU: $($_.Name)   driver $($_.DriverVersion) ($($_.DriverDate))   status $($_.Status)" }

Hdr 'NVIDIA driver (nvidia-smi)'
$smi = Get-NvidiaSmi
if ($smi) {
    & $smi --query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,pstate --format=csv 2>&1 | ForEach-Object { "    $_" }
    Write-Host 'Processes using the GPU:'
    & $smi 2>&1 | Select-String -Pattern 'MiB|Processes|PID' | Select-Object -Last 15 | ForEach-Object { "    $_" }
    Write-Host '(A game or browser holding several GB of VRAM leaves less for the chat model: a switch can then fail and roll back.)'
} else {
    Write-Host '[!] nvidia-smi not found: the NVIDIA driver is not installed. Get it from https://www.nvidia.com/drivers and reboot.'
}

Hdr 'llama.cpp (chat engine)'
if (Test-Path $P.LlamaBin) {
    $build = Get-Content -LiteralPath (Join-Path (Split-Path $P.LlamaBin) 'K13_BUILD') -ErrorAction SilentlyContinue
    Write-Host "binary: $($P.LlamaBin)   build: $(if ($build) { $build } else { '?' })"
    $dlls = Get-ChildItem -Path (Split-Path $P.LlamaBin) -Filter 'cudart64_*.dll' -ErrorAction SilentlyContinue
    Write-Host "CUDA runtime DLLs: $(if ($dlls) { ($dlls | ForEach-Object Name) -join ', ' } else { 'NONE (rerun scripts\install-llama.cmd: the cudart zip was not installed)' })"
    Write-Host 'version:'
    & $P.LlamaBin --version 2>&1 | Select-Object -Last 3 | ForEach-Object { "    $_" }
    Write-Host "    (exit code $LASTEXITCODE)"
    Write-Host 'devices llama.cpp sees:'
    & $P.LlamaBin --list-devices 2>&1 | Select-Object -Last 8 | ForEach-Object { "    $_" }
    $rc = $LASTEXITCODE
    $hint = switch ($rc) {
        -1073741515 { ' = 0xC0000135 a DLL is missing: rerun scripts\install-llama.cmd (CUDA runtime DLLs) and install the VC++ runtime' }
        -1073741819 { ' = 0xC0000005 crash: update the NVIDIA driver, or try scripts\install-llama.cmd -Cuda 12' }
        default { '' }
    }
    Write-Host ("    (exit code {0}{1})" -f $rc, $hint)
    $llog = Join-Path $BaseDir 'logs\llama-server.log'
    if (Test-Path $llog) { Write-Host "last lines of $($llog):"; Get-Content $llog -Tail 15 | ForEach-Object { "    $_" } }
} else {
    Write-Host "[!] llama-server not found at $($P.LlamaBin): run scripts\install-llama.cmd"
}

Hdr 'What the running AI server reports (/healthz)'
try {
    $d = Invoke-RestMethod -Uri "http://127.0.0.1:$($P.AiPort)/healthz" -TimeoutSec 20
    foreach ($k in 'status', 'current_model', 'llm_pipeline', 'llm_device_name', 'llm_gpu_layers', 'llm_gpu_buffers_mib', 'llm_max_context',
                   'llm_hardware', 'available_devices', 'llm_fallback_reason', 'llm_error', 'embed_url', 'embed_model', 'embed_hardware', 'embed_error') {
        Write-Host ("{0,-22} {1}" -f $k, ($d.$k | ConvertTo-Json -Compress -Depth 3))
    }
    Write-Host 'llama-server device lines:'
    $d.llm_device_log | ForEach-Object { "    $_" }
} catch { Write-Host 'server not responding (still loading? scripts\k13ctl logs ai)' }

Hdr "The K13 ($($P.K13Host))"
foreach ($u in "$($P.QdrantUrl)/healthz", "$($P.EmbedUrl)/healthz") {
    try { Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 5 | Out-Null; Write-Host "OK      $u" }
    catch { Write-Host "FAILED  $u   ($($_.Exception.Message))" }
}
Write-Host 'If one fails: on the K13 set QDRANT_BIND=0.0.0.0 and OV_HOST=0.0.0.0 in its .env, allow TCP 6333 and 11434 in its'
Write-Host 'firewall, restart its services (scripts\k13ctl restart all), then run scripts\k13ctl k13 here.'

Hdr 'Recent AI server log lines about devices (logs\ai.log)'
$log = Join-Path $BaseDir 'logs\ai.log'
if (Test-Path $log) {
    Get-Content $log -Tail 4000 | Select-String -Pattern 'CUDA|failed|fallback|error|offloaded|using device|out of memory|\[llama\] Ready|\[embed\]' |
        Select-Object -Last 25 | ForEach-Object { "$_" }
} else { Write-Host "  no log yet: $log" }
