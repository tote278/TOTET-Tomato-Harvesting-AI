# Parameter-forwarding regression only. The Python executable is replaced by a
# temporary PowerShell argument recorder; this test cannot invoke training.
$ErrorActionPreference = 'Stop'
$launcher = Join-Path (Split-Path -Parent $PSScriptRoot) 'run_wur_full.ps1'
$fixtureRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('wur-launcher-test-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path $fixtureRoot)
$stub = Join-Path $fixtureRoot 'record-arguments.ps1'
$record = Join-Path $fixtureRoot 'arguments.json'
$env:WUR_LAUNCHER_TEST_RECORD = $record
try {
    Set-Content -LiteralPath $stub -Encoding UTF8 -Value '$received = @(); foreach ($argument in $args) { $received += [string]$argument }; ConvertTo-Json -InputObject $received | Set-Content -LiteralPath $env:WUR_LAUNCHER_TEST_RECORD -Encoding UTF8; $global:LASTEXITCODE = 0'
    $cases = @(
        @{ Task = 'all'; DevOnly = $true; CheckOnly = $true },
        @{ Task = 'all'; Epochs = 100; Batch = 4; ImgSz = 640; Device = '0'; DevOnly = $true },
        @{ Task = 'detect'; Epochs = 100; Batch = 4; Device = '0'; DevOnly = $true },
        @{ Task = 'peduncle_pose'; Epochs = 100; Batch = 4; Device = '0'; DevOnly = $true },
        @{ Task = 'petiole_pose'; Epochs = 100; Batch = 2; Device = '0'; DevOnly = $true },
        @{ Task = 'detect'; DevOnly = $true; Resume = $true },
        @{ Task = 'peduncle_pose'; DevOnly = $true; Resume = $true; Checkpoint = 'D:\path with spaces\weights\last.pt' }
    )
    foreach ($case in $cases) {
        & $launcher @case -Python $stub
        $actual = Get-Content -LiteralPath $record -Raw -Encoding UTF8 | ConvertFrom-Json
        $expected = @((Join-Path (Split-Path -Parent $PSScriptRoot) 'scripts\wur_training.py'), '--task', $case.Task,
            '--epochs', '100', '--batch', $(if ($case.Batch) { [string]$case.Batch } else { '4' }), '--imgsz', '640', '--device', '0', '--dev-only')
        if ($case.CheckOnly) { $expected += '--check-only' }
        if ($case.Resume) { $expected += '--resume' }
        if ($case.Checkpoint) { $expected += @('--checkpoint', $case.Checkpoint) }
        if (($actual | ConvertTo-Json -Compress) -ne ($expected | ConvertTo-Json -Compress)) {
            throw "Argument mismatch: $($case.Task); actual=$($actual | ConvertTo-Json -Compress); expected=$($expected | ConvertTo-Json -Compress)"
        }
    }
    $blocked = $false
    try { & $launcher -Task all -Resume -Python $stub } catch { $blocked = $true }
    if (-not $blocked) { throw 'all + Resume must be rejected' }
    Set-Content -LiteralPath $stub -Encoding UTF8 -Value '$global:LASTEXITCODE = 17'
    $blocked = $false
    try { & $launcher -Task all -DevOnly -Python $stub } catch { $blocked = $true }
    if (-not $blocked) { throw 'nonzero Python exit must stop launcher' }
    'PASS: 7 PowerShell argument sets, resume guard and failure propagation; no Python/model executed'
} finally {
    Remove-Item Env:\WUR_LAUNCHER_TEST_RECORD -ErrorAction SilentlyContinue
    # Delete only the two known fixture files, then the verified empty directory.
    foreach ($path in @($stub, $record)) { if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path } }
    Remove-Item -LiteralPath $fixtureRoot
}
