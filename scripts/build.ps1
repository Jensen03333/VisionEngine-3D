[CmdletBinding()]
param(
    [ValidateRange(1, 4)][int] $Jobs = 2,
    [string] $BuildDir,
    [string] $LogDir,
    [string] $ArchiveDir,
    [switch] $UseVcpkg,
    [switch] $Calibration,
    [string] $OpenCVDir,
    [switch] $Inference,
    [switch] $InferenceReleaseTests,
    [switch] $Pose,
    [switch] $BaselineKernels,
    [switch] $Viz,
    [string] $Open3DDir,
    [string] $PclRoot,
    [string] $OrtDir
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows_toolchain.ps1')
$projectRoot = Split-Path -Parent $PSScriptRoot
if ($UseVcpkg -and $ArchiveDir) { throw 'Choose one dependency source per build directory.' }
if (-not $BuildDir) {
    $subdir = if ($Pose) { 'build\phase5-release' } elseif ($Inference) { 'build\phase4-release' } elseif ($Calibration) { 'build\phase2-release' } elseif ($UseVcpkg) { 'build\release-vcpkg' } else { 'build\release' }
    $BuildDir = Join-Path $projectRoot $subdir
}
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
if (-not $LogDir) { $LogDir = Join-Path $BuildDir 'logs' }
$LogDir = [IO.Path]::GetFullPath($LogDir)
if ($ArchiveDir) { $ArchiveDir = (Resolve-Path -LiteralPath $ArchiveDir).Path }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Invoke-Logged([string] $Name, [string] $Exe, [string[]] $Arguments, [bool] $Quiet = $false) {
    $writer = [IO.StreamWriter]::new((Join-Path $LogDir "$Name.log"), $false, [Text.UTF8Encoding]::new($false))
    $writer.AutoFlush = $true
    try {
        $writer.WriteLine("start=$([DateTimeOffset]::Now.ToString('o')) jobs=$Jobs host=$env:VSCMD_ARG_HOST_ARCH target=$env:VSCMD_ARG_TGT_ARCH")
        $printArgs = $Arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
        $writer.WriteLine('executable=' + $Exe)
        $writer.WriteLine('args=' + ($printArgs -join ' '))
        $timer = [Diagnostics.Stopwatch]::StartNew()
        # Windows PowerShell maps native stderr to ErrorRecord when it is redirected.
        $ErrorActionPreference = 'Continue'
        & $Exe @Arguments 2>&1 | ForEach-Object {
            $line = $_.ToString()
            $writer.WriteLine($line)
            if (-not $Quiet) { Write-Host $line }
        }
        $code = $LASTEXITCODE
        $timer.Stop()
        $writer.WriteLine("exit=$code wall_ms=$($timer.ElapsedMilliseconds)")
        if ($code -ne 0) { throw "$Name failed with exit $code. See $LogDir\$Name.log" }
    } finally {
        $writer.Dispose()
    }
}

Enter-VisionToolchain
$env:CMAKE_BUILD_PARALLEL_LEVEL = "$Jobs"
$env:VCPKG_MAX_CONCURRENCY = "$Jobs"
$cmake = (Get-Command cmake.exe -CommandType Application).Source
$ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
$configure = @('-S', $projectRoot, '-B', $BuildDir, '-G', 'Ninja', '-DCMAKE_CXX_COMPILER=cl',
               '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DBUILD_TESTING=ON')
$configure += "-DVE_BUILD_POSE=$($Pose.IsPresent)"
$configure += "-DVE_PARALLEL_KERNELS=$($Pose.IsPresent -and -not $BaselineKernels.IsPresent)"
$configure += "-DVE_BUILD_VIZ=$($Viz.IsPresent)"
if ($Viz) {
    if (-not $Open3DDir) { $Open3DDir = Join-Path $projectRoot '.cache/phase8-open3d/open3d-devel-windows-amd64-0.19.0/CMake' }
    $configure += "-DOpen3D_DIR=$((Resolve-Path -LiteralPath $Open3DDir).Path)"
}
if ($PclRoot) {
    $pclPrefix = (Resolve-Path -LiteralPath $PclRoot).Path
    $env:Path = "$(Join-Path $pclPrefix 'bin');$env:Path"
    $configure += @('-DVE_BUILD_PCL_BASELINE=ON', "-DVE_PCL_ROOT=$pclPrefix")
} else { $configure += '-DVE_BUILD_PCL_BASELINE=OFF' }
if ($Calibration -or $Viz) {
    . (Join-Path $PSScriptRoot 'opencv_toolchain.ps1')
    $calibPackage = Enter-VisionOpenCV $OpenCVDir
    $configure += @("-DVE_BUILD_CALIBRATION=$($Calibration.IsPresent)", "-DOpenCV_DIR=$calibPackage")
} else { $configure += '-DVE_BUILD_CALIBRATION=OFF' }
if ($Inference) {
    if (-not $OrtDir) { $OrtDir = Join-Path $projectRoot '.cache\phase4-ort' }
    $configure += @('-DVE_BUILD_INFERENCE=ON', "-DVE_ORT_ROOT=$([IO.Path]::GetFullPath($OrtDir))")
    $configure += "-DVE_TEST_INFERENCE_RELEASE=$($InferenceReleaseTests.IsPresent)"
} else { $configure += '-DVE_BUILD_INFERENCE=OFF' }
if ($UseVcpkg) {
    $toolchain = Join-Path $env:VCPKG_ROOT 'scripts\buildsystems\vcpkg.cmake'
    if (-not (Test-Path -LiteralPath $toolchain)) { throw "Missing vcpkg toolchain: $toolchain" }
    $configure += @("-DCMAKE_TOOLCHAIN_FILE=$toolchain", '-DVCPKG_TARGET_TRIPLET=x64-windows',
                    "-DVCPKG_INSTALLED_DIR=$BuildDir/deps", '-DVE_USE_SYSTEM_DEPS=ON')
} else {
    $configure += @('-DVE_USE_SYSTEM_DEPS=OFF', "-DVE_ARCHIVE_DIR=$ArchiveDir")
}
# CMake and Ninja must see the same bytes in localized MSVC /showIncludes output.
$previousPage = [regex]::Match((& chcp.com | Out-String), '\d+').Value
$previousEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    chcp.com 65001 | Out-Null
    Invoke-Logged 'configure' $cmake $configure
    Invoke-Logged 'build' $cmake @('--build', $BuildDir, '--parallel', "$Jobs")
    $ninja = (Get-Command ninja.exe -CommandType Application).Source
    $coreObject = 'CMakeFiles/vision_core.dir/src/core/frame_context.cpp.obj'
    Invoke-Logged 'ninja-deps' $ninja @('-C', $BuildDir, '-t', 'deps', $coreObject) $true
    $depLog = Join-Path $LogDir 'ninja-deps.log'
    if (-not (Select-String -LiteralPath $depLog -Pattern 'vision_engine[/\\]core[/\\]frame_context\.hpp' -Quiet)) {
        throw "Ninja did not track frame_context.hpp. Reconfigure in a fresh build folder with this script. See $depLog"
    }
    Invoke-Logged 'ctest' $ctest @('--test-dir', $BuildDir, '--output-on-failure', '--no-tests=error', '-j', '1')
    Invoke-Logged 'smoke' (Join-Path $BuildDir 'vision_core_smoke.exe') @()
} finally {
    [Console]::OutputEncoding = $previousEncoding
    if ($previousPage) { chcp.com $previousPage | Out-Null }
}
