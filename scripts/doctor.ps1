[CmdletBinding()]
param([string] $LogPath, [string] $GpuPython, [string[]] $SdkPrefix = @(), [string] $ProbeDir)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows_toolchain.ps1')
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $LogPath) { $LogPath = Join-Path $projectRoot 'build\doctor.log' }
$LogPath = [IO.Path]::GetFullPath($LogPath)
if (-not $ProbeDir) { $ProbeDir = Join-Path $projectRoot 'build\doctor-native' }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $LogPath) | Out-Null
$writer = [IO.StreamWriter]::new($LogPath, $false, [Text.UTF8Encoding]::new($false))
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'

function Show-Commands([string[]] $Names) {
    foreach ($tool in $Names) {
        $found = Get-Command $tool -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { "$tool = $($found.Source)" } else { "$tool = NOT FOUND on PATH" }
    }
}

try {
    & {
        "timestamp=$([DateTimeOffset]::Now.ToString('o'))"
        $os = Get-CimInstance Win32_OperatingSystem
        $cpu = Get-CimInstance Win32_Processor
        $dimms = @(Get-CimInstance Win32_PhysicalMemory)
        $installed = ($dimms | Measure-Object -Property Capacity -Sum).Sum
        "$($os.Caption) build=$($os.BuildNumber) arch=$($os.OSArchitecture)"
        "$($cpu.Name.Trim()) cores=$($cpu.NumberOfCores) logical=$($cpu.NumberOfLogicalProcessors)"
        "RAM installed_GiB=$($installed / 1GB) visible_GiB=$([Math]::Round($os.TotalVisibleMemorySize / 1MB, 2)) free_GiB=$([Math]::Round($os.FreePhysicalMemory / 1MB, 2))"
        "PowerShell=$($PSVersionTable.PSVersion)"
        '[Original shell, before VS activation]'
        Show-Commands @('cl','gcc','g++','clang','clang++','clang-cl','cmake','ctest','ninja','vcpkg','conda','python','nvcc','nvidia-smi','git')
        if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
            nvidia-smi.exe --query-gpu=name,driver_version,memory.total,memory.used --format=csv
            nvidia-smi.exe | Select-String -Pattern 'CUDA.*Version' | ForEach-Object { $_.Line.Trim() }
        }
        $cudaRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
        $nvccPaths = @(Get-Item -Path (Join-Path $cudaRoot '*\bin\nvcc.exe') -ErrorAction SilentlyContinue)
        if ($env:CUDA_PATH) { $nvccPaths += @(Get-Item -Path "$env:CUDA_PATH\bin\nvcc.exe" -ErrorAction SilentlyContinue) }
        "CUDA_PATH=$env:CUDA_PATH standard_toolkit_nvcc_count=$($nvccPaths.Count)"
        foreach ($compiler in $nvccPaths) { & $compiler.FullName --version }
        if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {
            '[Registered WSL distros]'
            wsl.exe -l -v | ForEach-Object { ($_ -replace ([char]0).ToString(), '').TrimEnd() } | Where-Object { $_ }
        }
        '[MSVC workload and Windows SDK]'
        $vs = Find-VisionVisualStudio
        if ($vs) {
            "VS=$vs"
            $devenv = Join-Path $vs 'Common7\IDE\devenv.exe'
            if (Test-Path -LiteralPath $devenv) { "VS product version=$((Get-Item $devenv).VersionInfo.ProductVersion)" }
            try {
                Enter-VisionToolchain
                Show-Commands @('cl','link','rc','cmake','ctest','ninja','vcpkg','clang','clang-cl')
                "cl=$((Get-Item (Get-Command cl.exe).Source).VersionInfo.FileVersion) VCTools=$env:VCToolsVersion WindowsSDK=$env:WindowsSDKVersion"
                cmake.exe --version
                ctest.exe --version
                ninja.exe --version
                if (Get-Command vcpkg.exe -ErrorAction SilentlyContinue) { vcpkg.exe version }
            } catch { "VS activation ERROR: $_" }
        } else { 'VS x64 C++ workload NOT FOUND by vswhere' }
        if (Get-Command git.exe -ErrorAction SilentlyContinue) { git.exe --version }
        if (Get-Command conda.exe -ErrorAction SilentlyContinue) { conda.exe --version }
        '[Python packages, native SDK evidence and isolated runtime probes]'
        $py = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($py -and $py.Source -notmatch '\\WindowsApps\\') {
            $probeArgs = @('-B', (Join-Path $PSScriptRoot 'probe_env.py'))
            if ($GpuPython) { $probeArgs += @('--gpu-python', $GpuPython) }
            foreach ($prefix in $SdkPrefix) { $probeArgs += @('--sdk-prefix', $prefix) }
            & $py.Source @probeArgs
            if ($LASTEXITCODE -ne 0) { throw "Python inventory exited with $LASTEXITCODE" }
        } else { 'Python probes UNTESTED (no interpreter on PATH)' }
        foreach ($prefix in $SdkPrefix) {
            $importLib = Join-Path $prefix 'lib\onnxruntime.lib'
            $runtime = Join-Path $prefix 'lib\onnxruntime.dll'
            if ((Test-Path -LiteralPath $importLib) -and (Test-Path -LiteralPath $runtime) -and $vs) {
                '[Native ORT header, import library and app-local DLL]'
                $artifacts = Join-Path ([IO.Path]::GetFullPath($ProbeDir)) 'ort-check'
                New-Item -ItemType Directory -Force -Path $artifacts | Out-Null
                $exe = Join-Path $artifacts 'probe.exe'
                $obj = Join-Path $artifacts 'probe.obj'
                $source = Join-Path $PSScriptRoot 'probe_ort_sdk.cpp'
                & cl.exe /nologo /std:c++17 /EHsc /W4 /utf-8 "/I$prefix\include" "/Fo$obj" "/Fe$exe" $source /link $importLib
                if ($LASTEXITCODE -ne 0) { throw 'Native ORT SDK probe failed to compile.' }
                Copy-Item -LiteralPath $runtime -Destination (Join-Path $artifacts 'onnxruntime.dll') -Force
                & $exe
                if ($LASTEXITCODE -ne 0) { throw "Native ORT probe exited with $LASTEXITCODE" }
            }
        }
    } | ForEach-Object {
        $line = $_.ToString()
        $writer.WriteLine($line)
        Write-Output $line
    }
} finally {
    $writer.Dispose()
}
