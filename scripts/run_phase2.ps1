[CmdletBinding()]
param(
    [ValidateRange(1,4)][int] $Jobs = 2,
    [string] $Python = 'python',
    [string] $OpenCVDir,
    [string] $Dataset,
    [string] $Archive,
    [string] $BuildDir,
    [string] $OutputDir,
    [string] $ReportDir,
    [string] $AssetDir,
    [string] $ConfigOut,
    [switch] $IncludeUserSite
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'opencv_toolchain.ps1')
$sdk = Enter-VisionOpenCV $OpenCVDir
if (-not $Dataset) { $Dataset = Join-Path $project 'datasets\raw\phase2_ds1' }
if (-not $BuildDir) { $BuildDir = Join-Path $project 'build\phase2-release' }
if (-not $OutputDir) { $OutputDir = Join-Path $project 'datasets\generated\phase2' }
if (-not $ReportDir) { $ReportDir = Join-Path $BuildDir 'evaluation\reports' }
if (-not $AssetDir) { $AssetDir = Join-Path $BuildDir 'evaluation\assets' }
if (-not $ConfigOut) { $ConfigOut = Join-Path $BuildDir 'evaluation\camera_handeye.yaml' }
$Dataset = [IO.Path]::GetFullPath($Dataset)
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
$ReportDir = [IO.Path]::GetFullPath($ReportDir)
$AssetDir = [IO.Path]::GetFullPath($AssetDir)
$ConfigOut = [IO.Path]::GetFullPath($ConfigOut)
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
$pyFlags = @('-B')
if (-not $IncludeUserSite) { $pyFlags += '-s' }

function Invoke-Phase2Python([string] $Name,[string[]] $Arguments) {
    $log = Join-Path $ReportDir "$Name.log"
    $writer = [IO.StreamWriter]::new($log,$false,[Text.UTF8Encoding]::new($false))
    try {
        $ErrorActionPreference = 'Continue'
        & $Python @pyFlags @Arguments 2>&1 | ForEach-Object {
            $writer.WriteLine($_.ToString())
            Write-Host $_.ToString()
        }
        if ($LASTEXITCODE -ne 0) { throw "$Name exited with code $LASTEXITCODE. See $log" }
    } finally { $writer.Dispose() }
}
$fetch = @((Join-Path $project 'python_lab\dataset_tools\fetch_phase2.py'),'--out',$Dataset)
if ($Archive) { $fetch += @('--archive',[IO.Path]::GetFullPath($Archive)) }
Invoke-Phase2Python 'dataset' $fetch
& (Join-Path $PSScriptRoot 'build.ps1') -Calibration -OpenCVDir $sdk -Jobs $Jobs -BuildDir $BuildDir -LogDir (Join-Path $ReportDir 'build')
$engine = Join-Path $BuildDir 'run_handeye_calib.exe'
$lab = Join-Path $project 'python_lab\calibration'
Invoke-Phase2Python 'evaluation' @((Join-Path $lab 'evaluate_phase2.py'),'--engine',$engine,
    '--dataset',$Dataset,'--work',$OutputDir,'--reports',$ReportDir,'--config',$ConfigOut)
Invoke-Phase2Python 'render' @((Join-Path $lab 'render_phase2.py'),'--reports',$ReportDir,'--assets',$AssetDir)
Write-Host "Reports: $ReportDir"
Write-Host "Images: $AssetDir"
Write-Host "DS1 calibration: $ConfigOut"
