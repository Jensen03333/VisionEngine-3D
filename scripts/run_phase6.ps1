[CmdletBinding()]
param(
    [ValidateRange(1,4)][int] $Jobs = 2,
    [string] $BuildDir,
    [string] $ReportDir,
    [string] $PclRoot,
    [string] $OpenCVDir,
    [string] $OrtDir,
    [string] $Python
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not $BuildDir) { $BuildDir = 'build/phase6-release' }
    if (-not $ReportDir) { $ReportDir = 'reports/phase6' }
    if (-not $OrtDir) { $OrtDir = '.cache/phase4-ort' }
    if (-not $Python) { $Python = '.cache/phase3-env/Scripts/python.exe' }
    $Python = (Get-Command $Python -CommandType Application).Source
    $BuildDir = [IO.Path]::GetFullPath($BuildDir)
    $ReportDir = [IO.Path]::GetFullPath($ReportDir)
    New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
    if (-not $PclRoot) {
        & $Python -s -u scripts/prepare_phase6_pcl.py --sdk .cache/phase6-pcl
        if ($LASTEXITCODE) { throw 'Unable to prepare the pinned PCL registration SDK' }
        $PclRoot = '.cache/phase6-pcl/Library'
    }
    & $Python -s python_lab/dataset_tools/fetch_phase1.py | Tee-Object -FilePath (Join-Path $ReportDir 'dataset.log')
    if ($LASTEXITCODE) { throw 'T-LESS input verification failed' }
    if (-not (Test-Path -LiteralPath (Join-Path $OrtDir 'python/onnxruntime/capi/onnxruntime_providers_cuda.dll'))) {
        & $Python -s -u scripts/prepare_phase4_ort.py --sdk $OrtDir
        if ($LASTEXITCODE) { throw 'Unable to prepare the ONNX Runtime regression environment' }
    }
    $cudaBin = & $Python -s -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('torch').origin).parent/'lib')"
    if ($LASTEXITCODE) { throw 'CUDA runtime location unavailable' }
    $env:Path = "$cudaBin;$env:Path"
    $env:CUDA_MODULE_LOADING = 'LAZY'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:OPENBLAS_NUM_THREADS = '2'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $projectRoot '.cache/phase3-ultralytics'
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $PSScriptRoot 'build.ps1') -Pose -PclRoot $PclRoot -Calibration -Inference -InferenceReleaseTests -Jobs $Jobs -BuildDir $BuildDir -LogDir (Join-Path $ReportDir 'build') -OpenCVDir $OpenCVDir -OrtDir $OrtDir
    & $Python -s -u python_lab/pose/evaluate_phase6.py --build $BuildDir --reports $ReportDir
    if ($LASTEXITCODE) { throw 'Phase 6 measurements or independent validation failed' }
} finally { Pop-Location }

