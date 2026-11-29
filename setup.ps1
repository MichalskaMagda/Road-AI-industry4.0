$ErrorActionPreference = "Stop"

$pythonLauncher = Get-Command py -ErrorAction Stop
$pythonVersion = & $pythonLauncher.Source -0p | ForEach-Object {
    if ($_ -match "^\s*-(\d+)\.(\d+)") {
        [version]::new([int]$Matches[1], [int]$Matches[2])
    }
} | Where-Object { $_ -ge [version]"3.10" } | Sort-Object -Descending | Select-Object -First 1

if ($null -eq $pythonVersion) {
    throw "Python 3.10 or newer is required. Install it first, then rerun this script."
}

$pythonSelector = "-{0}.{1}" -f $pythonVersion.Major, $pythonVersion.Minor
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    & $pythonLauncher.Source $pythonSelector -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the virtual environment."
    }
}

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip."
}

& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install project dependencies."
}

Write-Host "Environment ready. Run tests with .\.venv\Scripts\python.exe -m unittest discover -s tests -v"
