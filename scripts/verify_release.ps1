param([switch]$Finalize)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = if ($env:EG_MZF_PYTHON) { $env:EG_MZF_PYTHON } else { "python" }
$Arguments = @((Join-Path $PSScriptRoot "verify_release.py"))
if ($Finalize) { $Arguments += "--finalize" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
