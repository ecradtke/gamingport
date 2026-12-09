<#
.SYNOPSIS
  Install (or upgrade) llama.cpp's llama-server for the NVIDIA GPU: the chat engine of the K13 AI server.

.DESCRIPTION
  Downloads an official prebuilt Windows CUDA release of llama.cpp from github.com/ggml-org/llama.cpp (no compiler
  and no CUDA toolkit needed) into %LOCALAPPDATA%\K13\llama.cpp (K13_HOME\llama.cpp). Each CUDA release comes as two
  zips: llama-<tag>-bin-win-cuda-<ver>-x64.zip (the programs) and cudart-llama-bin-win-cuda-<ver>-x64.zip (the CUDA
  runtime DLLs). Both are unpacked into the same folder. Sets LLAMA_SERVER_BIN in .env and restarts the AI server.
  Safe to run again to upgrade.

.PARAMETER Cuda      12 (default: CUDA 12.x build, works with NVIDIA drivers from 2024 on, GTX 900 series and newer)
                     or 13 (CUDA 13.x build: needs a recent driver and an RTX 20 series or newer card).
.PARAMETER Backend   cuda (default), vulkan (any GPU, slower on NVIDIA) or cpu: for troubleshooting.
.PARAMETER Ref       llama.cpp release tag to install, e.g. b6500 (default: the newest release that has the build).
.PARAMETER NoRestart Do not restart the AI server afterwards.
#>
[CmdletBinding()]
param([ValidateSet('12', '13')][string]$Cuda = '12', [ValidateSet('cuda', 'vulkan', 'cpu')][string]$Backend = 'cuda',
      [string]$Ref = 'latest', [switch]$NoRestart)
. "$PSScriptRoot\_lib.ps1"
$P = Get-K13Paths

$pattern = if ($Backend -eq 'cuda') { "^llama-.*-bin-win-cuda-$Cuda\.[\d.]+-x64\.zip$" } else { "^llama-.*-bin-win-$Backend-x64\.zip$" }
$rtPattern = "^cudart-llama-bin-win-cuda-$Cuda\.[\d.]+-x64\.zip$"
function Find-Asset ($assets, [string]$pat) {
    $assets | Where-Object { $_.name -match $pat } | Select-Object -First 1
}

[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$hdr = @{ 'User-Agent' = 'k13-installer' }
if ($Ref -eq 'latest') {
    # llama.cpp publishes its b#### builds (the ones with the Windows zips) as GitHub *pre-releases*, which GitHub's
    # "latest release" skips, so look through the newest releases and take the first that has the zip we need.
    Write-Log "Finding the newest llama.cpp release with a win-$Backend$(if ($Backend -eq 'cuda') { "-$Cuda" }) build..."
    $rels = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30' -UseBasicParsing -Headers $hdr
} else {
    Write-Log "Finding llama.cpp release '$Ref'..."
    $rels = @(Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$Ref" -UseBasicParsing -Headers $hdr)
}
$rel = $null; $main = $null; $rt = $null
foreach ($r in $rels) {
    if ($r.draft) { continue }
    $main = Find-Asset $r.assets $pattern
    if (-not $main) { continue }
    if ($Backend -eq 'cuda') {
        $rt = Find-Asset $r.assets $rtPattern
        if (-not $rt) { continue }
    }
    $rel = $r; break
}
if (-not $rel) {
    Stop-WithError "No llama.cpp release found with a win-$Backend$(if ($Backend -eq 'cuda') { " CUDA $Cuda" }) x64 build. Try -Cuda $(if ($Cuda -eq '12') { '13' } else { '12' }), or pick one with -Ref b#### from github.com/ggml-org/llama.cpp/releases."
}
Write-Ok "Using llama.cpp $($rel.tag_name): $($main.name)$(if ($rt) { " + $($rt.name)" })"

$tmp = Join-Path $env:TEMP ("k13-llama-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    Write-Log "Downloading $($main.browser_download_url) ($([math]::Round($main.size / 1MB)) MB)"
    Get-Download $main.browser_download_url "$tmp\llama.zip"
    Expand-Archive -LiteralPath "$tmp\llama.zip" -DestinationPath "$tmp\x" -Force
    $exe = Get-ChildItem -Path "$tmp\x" -Recurse -Filter 'llama-server.exe' | Select-Object -First 1
    if (-not $exe) { Stop-WithError 'llama-server.exe was not in the downloaded archive.' }
    if ($rt) {
        Write-Log "Downloading $($rt.browser_download_url) ($([math]::Round($rt.size / 1MB)) MB, CUDA runtime DLLs)"
        Get-Download $rt.browser_download_url "$tmp\cudart.zip"
        Expand-Archive -LiteralPath "$tmp\cudart.zip" -DestinationPath "$tmp\rt" -Force
    }

    # The running server holds the DLLs open: stop the AI server first
    if (Test-Path $P.VenvPy) { Invoke-K13Ctl stop ai | Out-Null }
    if (Test-Path $P.LlamaDir) { Remove-Item -Recurse -Force $P.LlamaDir }
    New-Item -ItemType Directory -Force -Path $P.LlamaDir | Out-Null
    Copy-Item -Path (Join-Path $exe.DirectoryName '*') -Destination $P.LlamaDir -Recurse -Force
    if ($rt) {
        Get-ChildItem -Path "$tmp\rt" -Recurse -Filter '*.dll' | ForEach-Object { Copy-Item $_.FullName -Destination $P.LlamaDir -Force }
    }
    $label = if ($Backend -eq 'cuda') { "cuda-$Cuda" } else { $Backend }
    Set-Content -LiteralPath (Join-Path $P.LlamaDir 'K13_BUILD') -Value "$label $($rel.tag_name)" -Encoding ASCII
} finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }

$bin = Join-Path $P.LlamaDir 'llama-server.exe'
Write-Ok "Installed llama-server $($rel.tag_name) ($Backend$(if ($Backend -eq 'cuda') { " $Cuda" })) -> $bin"
if (Test-Path -LiteralPath $EnvFile) {
    Set-EnvValue 'LLAMA_SERVER_BIN' $bin 'llama.cpp chat engine (scripts\install-llama.ps1)'
    Write-Ok "LLAMA_SERVER_BIN=$bin in .env"
}

Write-Log 'Devices llama.cpp can use:'
$ErrorActionPreference = 'Continue'
$devs = & $bin --list-devices 2>&1 | Out-String
$devs.Trim().Split("`n") | Select-Object -Last 8 | ForEach-Object { "    $($_.TrimEnd())" }
if ($Backend -eq 'cuda' -and -not ($devs -match 'CUDA\d+:')) {
    Write-Warn 'llama.cpp sees no CUDA GPU. Update the NVIDIA driver (nvidia.com/drivers) and reboot; with an older driver try: scripts\install-llama.cmd -Cuda 12. scripts\diagnose-gpu.cmd shows more.'
}
if (-not $NoRestart -and (Test-Path $P.VenvPy)) {
    Write-Log 'Starting the AI server (it starts llama-server)...'
    Invoke-K13Ctl start ai
}
Write-Ok 'llama.cpp is ready. The first start downloads the chat model (Qwen3 8B Q4_K_M, ~5 GB): scripts\k13ctl logs ai'
exit 0
