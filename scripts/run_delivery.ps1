[CmdletBinding()]
param(
    [ValidateRange(1,4)][int] $Jobs = 2,
    [string] $BuildDir = 'build/delivery',
    [string] $Python,
    [string] $OpenCVDir,
    [string] $Open3DDir
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $build = [IO.Path]::GetFullPath($BuildDir)
    $referenceBuild = Join-Path $build 'reference'
    $releaseBuild = Join-Path $build 'release'
    $evidence = Join-Path $build 'evidence'
    $reports = Join-Path $evidence 'reports'
    $assets = Join-Path $evidence 'assets'
    New-Item -ItemType Directory -Force -Path $reports | Out-Null

    function Invoke-Checked([string] $Exe, [string[]] $Arguments) {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { throw "$Exe exited with $LASTEXITCODE" }
    }
    function Invoke-Lab([string[]] $Arguments) { Invoke-Checked $Python (@('-s','-u') + $Arguments) }

    if (-not $Python) {
        $cached = '.cache/phase3-env/Scripts/python.exe'
        if (Test-Path -LiteralPath $cached) { $Python = $cached }
        else {
            $prefix = Join-Path $root '.cache/delivery-env'
            $Python = Join-Path $prefix 'python.exe'
            if (-not (Test-Path -LiteralPath $Python)) {
                Invoke-Checked 'conda.exe' @('create','-y','-p',$prefix,'--override-channels','-c','conda-forge','python=3.10','pip')
            }
            Invoke-Checked $Python @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cu121',
                                     'torch==2.5.1+cu121','torchvision==0.20.1+cu121')
            Invoke-Checked $Python @('-m','pip','install','-r','python_lab/train_seg/requirements.txt')
        }
    }
    $Python = (Get-Command $Python -CommandType Application).Source
    . (Join-Path $PSScriptRoot 'opencv_toolchain.ps1')
    if (-not $OpenCVDir) {
        try { $OpenCVDir = Enter-VisionOpenCV }
        catch {
            $prefix = Join-Path $root '.cache/delivery-opencv'
            Invoke-Checked 'conda.exe' @('create','-y','-p',$prefix,'--override-channels','-c','conda-forge','libopencv=4.10.0=qt*')
            $OpenCVDir = Enter-VisionOpenCV $prefix
        }
    } else { $OpenCVDir = Enter-VisionOpenCV $OpenCVDir }
    if (-not $Open3DDir) {
        Invoke-Lab @('scripts/prepare_phase8_open3d.py')
        $Open3DDir = Join-Path $root '.cache/phase8-open3d/open3d-devel-windows-amd64-0.19.0/CMake'
    }
    $env:CUDA_MODULE_LOADING = 'LAZY'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:YOLO_OFFLINE = 'true'
    $env:YOLO_AUTOINSTALL = 'false'
    $env:YOLO_CONFIG_DIR = Join-Path $root '.cache/phase3-ultralytics'
    $env:PYTHONIOENCODING = 'utf-8'
    $torchBin = & $Python -s -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('torch').origin).parent/'lib')"
    if ($LASTEXITCODE -or -not (Test-Path -LiteralPath (Join-Path $torchBin 'cudnn64_9.dll'))) {
        throw 'The full CUDA regression requires the pinned CPython 3.10 / CUDA 12 / cuDNN 9 environment.'
    }
    $env:Path = "$torchBin;$env:Path"
    Invoke-Lab @('scripts/prepare_phase6_pcl.py','--sdk','.cache/phase6-pcl')
    if (-not (Test-Path -LiteralPath '.cache/phase4-ort/python/onnxruntime/capi/onnxruntime_providers_cuda.dll')) {
        Invoke-Lab @('scripts/prepare_phase4_ort.py','--sdk','.cache/phase4-ort')
    }
    Invoke-Lab @('python_lab/dataset_tools/fetch_phase1.py')
    Invoke-Lab @('python_lab/dataset_tools/fetch_phase3.py')
    if (-not (Test-Path -LiteralPath 'datasets/generated/phase3/test.txt')) {
        Invoke-Lab @('python_lab/dataset_tools/prepare_phase3.py','--report',(Join-Path $reports 'split.json'))
    }
    $buildScript = Join-Path $PSScriptRoot 'build.ps1'
    & $buildScript -Jobs $Jobs -BuildDir $referenceBuild -LogDir (Join-Path $reports 'reference-build') -Inference -Pose -BaselineKernels
    Invoke-Checked (Join-Path $referenceBuild 'run_optimization_benchmark.exe') @('cuda-fp32','6',(Join-Path $reports 'before.jsonl'))

    & $buildScript -Jobs $Jobs -BuildDir $releaseBuild -LogDir (Join-Path $reports 'release-build') -Calibration -OpenCVDir $OpenCVDir -Inference -InferenceReleaseTests -Pose -PclRoot '.cache/phase6-pcl/Library' -Viz -Open3DDir $Open3DDir
    Invoke-Lab @('-m','unittest','discover','-s','tests','-p','test_*.py','-v')
    Invoke-Checked (Join-Path $releaseBuild 'run_optimization_benchmark.exe') @('cuda-fp32','6',(Join-Path $reports 'after.jsonl'))
    Invoke-Lab @('python_lab/pose/measure_backends.py','--build',$releaseBuild,'--reports',(Join-Path $reports 'inference'))
    Invoke-Lab @('python_lab/pose/verify_guidance.py','--build',$releaseBuild,'--reports',(Join-Path $reports 'grasp'))
    Invoke-Lab @('python_lab/pose/stress_rgbd.py','--build',$releaseBuild,'--output',(Join-Path $reports 'stress'))
    Invoke-Checked (Join-Path $releaseBuild 'run_vision_pipeline.exe') @('--backend','cuda-fp32','--frame','2','--diagnostics',$assets,'--output',(Join-Path $reports 'render'))
    Invoke-Lab @('python_lab/pose/evaluate_phase6.py','--build',$releaseBuild,'--reports',(Join-Path $reports 'pose'),'--image',(Join-Path $assets 'registration-audit.png'))
    Invoke-Lab @('python_lab/pose/optimization_report.py','--reports',$reports,'--assets',$assets,'--out',(Join-Path $evidence 'benchmark_optimization.md'))
    Write-Output "Delivery verification passed. Reports and diagnostic images: $evidence"
} finally {
    Pop-Location
}
