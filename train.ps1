[CmdletBinding()]
param(
    [ValidateRange(1, 100000)][int]$Epochs = 100,
    [ValidateRange(1, 1024)][int]$Batch = 8,
    [ValidateRange(1, 8192)][int]$ImgSz = 640,
    [string]$Device = 'auto',
    [string]$Resume = '',
    [string]$Data = '',
    [string]$Python = '',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
if (-not $Python) {
    $venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $venvPython) { $Python = $venvPython }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
if (-not $Data) { $Data = Join-Path $projectRoot 'datasets\cherry_tomato\data.yaml' }
if (-not (Test-Path -LiteralPath $Data -PathType Leaf)) {
    throw "Dataset missing: $Data. Run python scripts/prepare_dataset.py first."
}
& $Python -c "import struct, torch, ultralytics, PIL, yaml; assert struct.calcsize('P') * 8 == 64, 'Use 64-bit Python'; print('Python dependencies OK; CUDA:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed. Install requirements.txt with 64-bit Python.' }
$trainArguments = @((Join-Path $projectRoot 'scripts\train.py'), '--data', $Data,
    '--epochs', "$Epochs", '--device', $Device)
if (-not $Resume -or $PSBoundParameters.ContainsKey('Batch')) { $trainArguments += @('--batch', "$Batch") }
if (-not $Resume -or $PSBoundParameters.ContainsKey('ImgSz')) { $trainArguments += @('--imgsz', "$ImgSz") }
if ($Resume) { $trainArguments += @('--resume', $Resume) }
if ($CheckOnly) { $trainArguments += '--dry-run' }
& $Python @trainArguments
if ($LASTEXITCODE -ne 0) { throw "Training command failed with exit code $LASTEXITCODE; see runs\logs." }
