$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
foreach ($name in 'SIM_REVIEW_CLAUDE', 'SIM_REVIEW_CODEX') {
    $value = [Environment]::GetEnvironmentVariable($name, 'User')
    if ($value) {
        [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    }
}
if (!$env:SIM_REVIEW_CLAUDE -and !(Get-Command claude.exe -ErrorAction SilentlyContinue)) {
    $claude = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\claude.exe'
    if (!(Test-Path -LiteralPath $claude)) {
        $claude = Join-Path $PSScriptRoot 'results\.tools\claude.exe'
    }
    if (Test-Path -LiteralPath $claude) {
        $env:SIM_REVIEW_CLAUDE = $claude
    }
}
if (!$env:SIM_REVIEW_CODEX -and !(Get-Command codex.exe -ErrorAction SilentlyContinue)) {
    $app = Get-AppxPackage -Name 'OpenAI.Codex' -ErrorAction SilentlyContinue
    if ($app) {
        $env:SIM_REVIEW_CODEX = Join-Path $app.InstallLocation 'app\resources\codex.exe'
    }
}
New-Item -ItemType Directory -Path results -Force | Out-Null
$log = Join-Path $PSScriptRoot "results\review-$(Get-Date -Format yyyy-MM-dd).log"
$python = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
$launcher = @'
from pathlib import Path
import sys
import time

script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
for attempt in range(5):
    try:
        # Compile the bytes this invocation will run. A concurrent source update can briefly expose a partial file.
        source = compile(script.read_bytes(), str(script), "exec")
    except (OSError, SyntaxError):
        if attempt == 4:
            raise
        time.sleep(.5)
    else:
        break
globals()["__file__"] = str(script)
exec(source, globals())
'@
# Windows PowerShell may turn a native stderr message into a terminating error.
$ErrorActionPreference = 'Continue'
$launcher | & $python - simulation_review.py @args *>> $log
exit $LASTEXITCODE
