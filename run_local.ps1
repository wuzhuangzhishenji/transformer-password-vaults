$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    throw 'Please run setup_local.ps1 first.'
}
& '.\.venv\Scripts\python.exe' -u '.\scripts\launch.py' @args
if ($LASTEXITCODE -ne 0) { throw "Experiment stopped with exit code $LASTEXITCODE. See the run log." }
