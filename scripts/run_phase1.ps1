[CmdletBinding()]
param(
    [ValidateRange(1, 4)][int] $Jobs = 2,
    [string] $Python = 'python',
    [string] $BuildDir,
    [string] $Dataset,
    [string] $Archives,
    [string] $OutputDir,
    [string] $ReportDir,
    [string] $AssetDir,
    [switch] $IncludeUserSite
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) { $BuildDir = Join-Path $project 'build\phase1-release' }
if (-not $Dataset) { $Dataset = Join-Path $project 'datasets\raw\tless_phase1' }
if (-not $OutputDir) { $OutputDir = Join-Path $project 'datasets\generated' }
if (-not $ReportDir) { $ReportDir = Join-Path $BuildDir 'evaluation\reports' }
if (-not $AssetDir) { $AssetDir = Join-Path $BuildDir 'evaluation\assets' }
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$Dataset = [IO.Path]::GetFullPath($Dataset)
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
$ReportDir = [IO.Path]::GetFullPath($ReportDir)
$AssetDir = [IO.Path]::GetFullPath($AssetDir)
$tools = Join-Path $project 'python_lab\dataset_tools'
$pyFlags = @('-B')
if (-not $IncludeUserSite) { $pyFlags += '-s' }
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null

function Invoke-Phase1([string] $Label, [string] $Program, [string[]] $Arguments) {
    $log = Join-Path $ReportDir "$Label.log"
    $writer = [IO.StreamWriter]::new($log, $false, [Text.UTF8Encoding]::new($false))
    try {
        $ErrorActionPreference = 'Continue'
        & $Program @Arguments 2>&1 | ForEach-Object {
            $writer.WriteLine($_.ToString())
            Write-Host $_.ToString()
        }
        if ($LASTEXITCODE -ne 0) { throw "$Label exited with code $LASTEXITCODE. See $log" }
    } finally { $writer.Dispose() }
}

$fetch = $pyFlags + @((Join-Path $tools 'fetch_phase1.py'), '--out', $Dataset)
if ($Archives) { $fetch += @('--archives', [IO.Path]::GetFullPath($Archives)) }
Invoke-Phase1 'dataset' $Python $fetch
& (Join-Path $PSScriptRoot 'build.ps1') -Jobs $Jobs -BuildDir $BuildDir -LogDir (Join-Path $ReportDir 'build')
$engine = Join-Path $BuildDir 'run_vision_pipeline.exe'
$common = @('--dataset', $Dataset, '--config', (Join-Path $project 'config'))
$replay = Join-Path $OutputDir 'phase1'
Invoke-Phase1 'replay' $engine ($common + @('--output', $replay))
Copy-Item -LiteralPath (Join-Path $replay 'summary.json') -Destination (Join-Path $ReportDir 'replay.json')
Invoke-Phase1 'verification' $Python ($pyFlags + @((Join-Path $tools 'verify_phase1.py'), '--dataset', $Dataset,
            '--replay', $replay, '--report', (Join-Path $ReportDir 'verification.json')))
Invoke-Phase1 'replay-modes' $Python ($pyFlags + @((Join-Path $tools 'verify_replay_modes.py'), '--engine', $engine,
            '--dataset', $Dataset, '--replay', $replay))
Invoke-Phase1 'render' $Python ($pyFlags + @((Join-Path $tools 'render_phase1.py'), '--dataset', $Dataset,
            '--replay', $replay, '--output', $AssetDir))

foreach ($seed in 1729, 37, 2027) {
    $caseDir = Join-Path $OutputDir "phase1-synthetic-$seed"
    $scene = Join-Path $caseDir 'scene'
    $caseReplay = Join-Path $caseDir 'replay'
    $synthArgs = $pyFlags + @((Join-Path $tools 'synthetic_scene.py'), '--output', $scene, '--dataset', $Dataset)
    Invoke-Phase1 "generate-$seed" $Python ($synthArgs + @('--seed', "$seed"))
    Invoke-Phase1 "replay-$seed" $engine ($common + @('--scene', $scene, '--output', $caseReplay))
    Invoke-Phase1 "verify-$seed" $Python ($synthArgs + @('--check-run', $caseReplay, '--report',
                (Join-Path $ReportDir "synthetic-$seed.json")))
}
Write-Host "Reports: $ReportDir"
Write-Host "Image and PLY: $AssetDir"
