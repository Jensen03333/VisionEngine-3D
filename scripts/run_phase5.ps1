[CmdletBinding()]
param(
    [ValidateRange(1,4)][int] $Jobs = 2,
    [string] $BuildDir,
    [string] $ReportDir,
    [string] $OpenCVDir,
    [string] $OrtDir,
    [string] $Python,
    [string] $CudaBin
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) { $BuildDir = Join-Path $projectRoot 'build/phase5-release' }
if (-not $ReportDir) { $ReportDir = Join-Path $projectRoot 'reports/phase5' }
if (-not $OrtDir) { $OrtDir = Join-Path $projectRoot '.cache/phase4-ort' }
if (-not $Python) { $Python = Join-Path $projectRoot '.cache/phase3-env/Scripts/python.exe' }
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$ReportDir = [IO.Path]::GetFullPath($ReportDir)
$OrtDir = [IO.Path]::GetFullPath($OrtDir)
$Python = (Get-Command $Python -CommandType Application).Source
Push-Location -LiteralPath $projectRoot
try {
    New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
    & $Python -s python_lab/dataset_tools/fetch_phase1.py | Tee-Object -FilePath (Join-Path $ReportDir 'dataset.log')
    if ($LASTEXITCODE) { throw 'T-LESS input verification failed' }
    if (-not (Test-Path -LiteralPath (Join-Path $OrtDir 'python/onnxruntime/capi/onnxruntime_providers_cuda.dll'))) {
        & $Python -s -u scripts/prepare_phase4_ort.py --sdk $OrtDir
        if ($LASTEXITCODE) { throw 'Unable to prepare ORT for the Phase 4 regression tests' }
    }
    if (-not $CudaBin) {
        $CudaBin = & $Python -s -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('torch').origin).parent/'lib')"
    }
    $env:Path = "$CudaBin;$env:Path"
    $env:CUDA_MODULE_LOADING = 'LAZY'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:OPENBLAS_NUM_THREADS = '2'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $projectRoot '.cache/phase3-ultralytics'
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $PSScriptRoot 'build.ps1') -Pose -Calibration -Inference -InferenceReleaseTests -Jobs $Jobs -BuildDir $BuildDir -LogDir (Join-Path $ReportDir 'build') -OpenCVDir $OpenCVDir -OrtDir $OrtDir
    & $Python -s -u python_lab/pose/evaluate_phase5.py --build $BuildDir --reports $ReportDir
    if ($LASTEXITCODE) { throw 'Phase 5 measurement or verification failed' }
} finally { Pop-Location }
