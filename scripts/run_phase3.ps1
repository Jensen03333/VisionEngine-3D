[CmdletBinding()]
param(
    [ValidateRange(1,4)][int] $Jobs = 2,
    [string] $Python,
    [string] $OpenCVDir,
    [string] $Archives,
    [string] $BuildDir,
    [string] $ReportDir,
    [string] $AssetDir,
    [string] $ModelDir
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $projectPython = Join-Path $projectRoot '.cache\phase3-env\Scripts\python.exe'
    $Python = if (Test-Path -LiteralPath $projectPython) { $projectPython } else { 'python' }
}
$Python = (Get-Command $Python -CommandType Application).Source
if (-not $BuildDir) { $BuildDir = Join-Path $projectRoot 'build\phase3-release' }
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
if (-not $ReportDir) { $ReportDir = Join-Path $BuildDir 'evaluation\reports' }
if (-not $AssetDir) { $AssetDir = Join-Path $BuildDir 'evaluation\assets' }
if (-not $ModelDir) { $ModelDir = Join-Path $BuildDir 'evaluation\models' }
$ReportDir = [IO.Path]::GetFullPath($ReportDir)
$AssetDir = [IO.Path]::GetFullPath($AssetDir)
$ModelDir = [IO.Path]::GetFullPath($ModelDir)
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:YOLO_CONFIG_DIR = Join-Path $projectRoot '.cache\phase3-ultralytics'
$yoloLocal = Join-Path $env:YOLO_CONFIG_DIR 'Ultralytics'
New-Item -ItemType Directory -Force -Path $yoloLocal | Out-Null
$windowsFont = Join-Path ([Environment]::GetFolderPath('Fonts')) 'arial.ttf'
$cachedFont = Join-Path $yoloLocal 'Arial.ttf'
if ((Test-Path -LiteralPath $windowsFont) -and -not (Test-Path -LiteralPath $cachedFont)) {
    Copy-Item -LiteralPath $windowsFont -Destination $cachedFont
}
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'

function Invoke-Phase3Python([string] $Name, [string[]] $Arguments) {
    $log = Join-Path $ReportDir "$Name.log"
    $writer = [IO.StreamWriter]::new($log,$false,[Text.UTF8Encoding]::new($false))
    $writer.AutoFlush = $true
    try {
        $writer.WriteLine("start=$([DateTimeOffset]::Now.ToString('o')) exe=$Python args=$Arguments")
        $ErrorActionPreference = 'Continue'
        & $Python -s -u @Arguments 2>&1 | ForEach-Object {
            $line = if ($_ -is [Management.Automation.ErrorRecord]) { $_.Exception.Message } else { $_.ToString() }
            $writer.WriteLine($line)
            Write-Host $line
        }
        $exitCode = $LASTEXITCODE
        $writer.WriteLine("exit=$exitCode end=$([DateTimeOffset]::Now.ToString('o'))")
        if ($exitCode -ne 0) { throw "$Name exited with code $exitCode. See $log" }
    } finally { $writer.Dispose() }
}

Push-Location -LiteralPath $projectRoot
try {
    $lab = 'python_lab'
    $source = @("$lab/dataset_tools/fetch_phase3.py")
    if ($Archives) { $source += @('--archives', [IO.Path]::GetFullPath($Archives)) }
    Invoke-Phase3Python 'source-verification' $source
    Invoke-Phase3Python 'python-compile' @('-m','py_compile',"$lab/dataset_tools/fetch_phase3.py",
        "$lab/dataset_tools/prepare_phase3.py","$lab/train_seg/train.py","$lab/train_seg/evaluate.py",
        "$lab/export_onnx/export_phase3.py","$lab/train_seg/verify_phase3.py",'tests/test_phase3.py')
    Invoke-Phase3Python 'python-tests' @('-m','unittest','discover','-s','tests','-p','test_phase3.py','-v')
    & (Join-Path $PSScriptRoot 'build.ps1') -Calibration -Jobs $Jobs -BuildDir $BuildDir -OpenCVDir $OpenCVDir -LogDir (Join-Path $ReportDir 'build')
    Invoke-Phase3Python 'prepare' @("$lab/dataset_tools/prepare_phase3.py",'--report',(Join-Path $ReportDir 'split.json'))
    Invoke-Phase3Python 'train' @("$lab/train_seg/train.py",'--reports',$ReportDir,'--runs',(Join-Path $BuildDir 'training'))
    Invoke-Phase3Python 'evaluation' @("$lab/train_seg/evaluate.py",'--reports',$ReportDir,'--assets',$AssetDir)
    Invoke-Phase3Python 'export' @("$lab/export_onnx/export_phase3.py",'--reports',$ReportDir,'--out',$ModelDir)
    Invoke-Phase3Python 'verification' @("$lab/train_seg/verify_phase3.py",'--reports',$ReportDir,'--models',$ModelDir)
} finally { Pop-Location }
