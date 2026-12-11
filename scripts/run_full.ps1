param([ValidateSet('full_reward','no_energy','no_variation')][string]$Variant = 'full_reward')

$project = Split-Path -Parent $PSScriptRoot
Push-Location $project
try {
    & '.venv/Scripts/python.exe' -u -m scripts.train --mode full --variant $Variant --resume
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

