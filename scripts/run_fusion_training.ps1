param(
    [Parameter(Mandatory=$true)][string]$Config,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = if ($env:EG_MZF_PYTHON) { $env:EG_MZF_PYTHON } else { "python" }
& $Python (Join-Path $RepoRoot "run_all.py") --config $Config --from-stage fusion_training --to-stage fusion_training @ExtraArgs
exit $LASTEXITCODE
