[CmdletBinding()]
param(
    [ValidateRange(1,4)][int] $Jobs = 2,
    [string] $BuildDir,
    [string] $ReportDir,
    [string] $AssetDir,
    [string] $Python,
    [string] $OpenCVDir,
    [string] $OrtDir,
    [string] $CudaBin
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = Join-Path $projectRoot '.cache/phase3-env/Scripts/python.exe' }
if (-not $BuildDir) { $BuildDir = Join-Path $projectRoot 'build/phase4-release' }
if (-not $ReportDir) { $ReportDir = Join-Path $projectRoot 'reports/phase4' }
if (-not $AssetDir) { $AssetDir = Join-Path $projectRoot 'assets/phase4' }
if (-not $OrtDir) { $OrtDir = Join-Path $projectRoot '.cache/phase4-ort' }
$Python = (Get-Command $Python -CommandType Application).Source
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$ReportDir = [IO.Path]::GetFullPath($ReportDir)
$AssetDir = [IO.Path]::GetFullPath($AssetDir)
$OrtDir = [IO.Path]::GetFullPath($OrtDir)
New-Item -ItemType Directory -Force -Path $ReportDir,$AssetDir | Out-Null
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath (Join-Path $OrtDir 'python/onnxruntime/capi/onnxruntime_providers_cuda.dll'))) {
        & $Python -s -u scripts/prepare_phase4_ort.py --sdk $OrtDir
        if ($LASTEXITCODE) { throw 'Failed to prepare the pinned x64 CUDA runtime' }
    }
    if (-not $CudaBin) {
        $CudaBin = & $Python -s -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('torch').origin).parent/'lib')"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $CudaBin 'cudnn64_9.dll'))) {
        throw 'Pass -CudaBin containing the CUDA 12.x and cuDNN 9.x runtime DLLs'
    }
    $env:Path = "$CudaBin;$env:Path"
    $env:PYTHONPATH = "$(Join-Path $OrtDir 'python');$env:PYTHONPATH"
    $env:CUDA_MODULE_LOADING = 'LAZY'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:OPENBLAS_NUM_THREADS = '2'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $projectRoot '.cache/phase3-ultralytics'
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $PSScriptRoot 'build.ps1') -Calibration -Inference -InferenceReleaseTests -Jobs $Jobs -BuildDir $BuildDir -LogDir (Join-Path $ReportDir 'build') -OpenCVDir $OpenCVDir -OrtDir $OrtDir
    & $Python -s -m unittest discover -s tests -p 'test_*.py' -v
    if ($LASTEXITCODE) { throw 'Phase 3/4 Python unit tests failed' }
    & $Python -s -u python_lab/export_onnx/verify_phase4.py --build $BuildDir --reports $ReportDir --assets $AssetDir
    if ($LASTEXITCODE) { throw 'Phase 4 verification failed' }
} finally { Pop-Location }
