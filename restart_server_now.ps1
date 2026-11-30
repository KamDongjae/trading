# [2026-11-23] Pyramide server restart (old server has no 'restart' command yet).
# Kills only the python process running trading_server.py -> run_server.bat sees a crash and restarts it in 30s with the new code.
# simulation_data_usd.csv is backed up first and restored if the kill hit a write.
$ErrorActionPreference = 'Continue'
$data = 'C:\storage\emulated\0\Documents\simulation_data_usd.csv'
$bkdir = 'C:\Users\K\Desktop\trading\backups\20261123_binance_tab'
New-Item -ItemType Directory -Force -Path $bkdir | Out-Null
$bk = Join-Path $bkdir 'simulation_data_usd_before_restart.csv'
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] restart start"
$procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'trading_server\.py' })
if ($procs.Count -eq 0) { "server python not found - nothing to do"; exit 0 }
foreach ($p in $procs) { "found server pid $($p.ProcessId): $($p.CommandLine)" }
# wait until the data file has not been written for at least 2 seconds (max 30s)
for ($i = 0; $i -lt 30; $i++) {
  $age = ((Get-Date) - (Get-Item $data).LastWriteTime).TotalSeconds
  if ($age -ge 2) { break }
  Start-Sleep -Seconds 1
}
Copy-Item $data $bk -Force
$before = @(Get-Content $bk).Count
"backup $bk ($before lines)"
foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force; "killed pid $($p.ProcessId)" }
Start-Sleep -Seconds 2
$after = @(Get-Content $data).Count
$ok = (Select-String -Path $data -Pattern '^positions' -Quiet) -and ($after -ge $before)
if (-not $ok) { Copy-Item $bk $data -Force; "data file looked broken ($after lines) - restored backup" } else { "data file ok ($after lines)" }
"run_server.bat will restart the server in about 30s"
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] restart done"
