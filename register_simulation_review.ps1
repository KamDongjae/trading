$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'run_simulation_review.ps1'
$action = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "' + $runner + '"'
$first = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId(
    [DateTimeOffset]::UtcNow, 'Korea Standard Time').Date
$kst = [TimeZoneInfo]::FindSystemTimeZoneById('Korea Standard Time')
$localStart = [TimeZoneInfo]::ConvertTime($first, $kst, [TimeZoneInfo]::Local)
& schtasks.exe /Create /TN 'TradingSimulationReview' /SC HOURLY /MO 6 /ST $localStart.ToString('HH:mm') /TR $action /IT /F
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Set-ScheduledTask -TaskName 'TradingSimulationReview' -Settings $settings | Out-Null
