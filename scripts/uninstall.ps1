<#
.SYNOPSIS
  Stop the K13 Chat services and remove the scheduled task and shortcuts. Your data (models, .env) is kept.
#>
. "$PSScriptRoot\_lib.ps1"
$a = Read-Host 'Stop the K13 Chat services and remove the K13 Chat scheduled task? Data stays. [y/N]'
if ($a -notmatch '^[yY]') { exit 0 }
if (Test-Path (Join-Path $BaseDir '.venv\Scripts\python.exe')) { Invoke-K13Ctl stop all }
foreach ($n in 'K13 Chat') {
    Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue
}
& "$PSScriptRoot\desktop-launcher.ps1" -Remove | Out-Null
$P = Get-K13Paths
Write-Ok "Removed. Data is still in $($P.Data) and programs in $($P.Home) (delete them by hand if you want them gone)."
Write-Host '    The firewall rule, if you made it: Remove-NetFirewallRule -DisplayName "K13 Chat (portal)"'
