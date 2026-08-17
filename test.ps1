$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "The project virtual environment is missing. Run setup.cmd first."
}

& $python -m unittest discover -s tests -v
exit $LASTEXITCODE
