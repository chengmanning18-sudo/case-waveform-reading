[CmdletBinding()]
param(
    [switch]$Minimal
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    $candidates = @()
    $pythonCommand = Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike "*\Microsoft\WindowsApps\*" } |
        Select-Object -First 1
    if ($pythonCommand) {
        $candidates += $pythonCommand.Source
    }
    $candidates += Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
    $basePython = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $basePython) {
        throw "Python 3.13 x64 was not found for the current Windows user."
    }
    & $basePython -m venv (Join-Path $PSScriptRoot ".venv")
}

$requirements = if ($Minimal) { "requirements-minimal.txt" } else { "requirements-full.txt" }
& $venvPython -m pip install --disable-pip-version-check -r $requirements
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed with exit code $LASTEXITCODE."
}
& $venvPython check_env.py
