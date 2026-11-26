# Returns the CMake package directory and exposes this SDK's runtime within the calling process.
function Enter-VisionOpenCV([string] $Requested) {
    $roots = @()
    if ($Requested) { $roots = @($Requested) }
    else {
        $roots += @($env:OpenCV_DIR, $env:OpenCV_ROOT, $env:CONDA_PREFIX)
        $roots += Join-Path (Split-Path -Parent $PSScriptRoot) '.cache/delivery-opencv'
        $list = Join-Path $env:USERPROFILE '.conda\environments.txt'
        if (Test-Path -LiteralPath $list) { $roots += Get-Content -LiteralPath $list }
    }
    foreach ($root in $roots) {
        if (-not $root -or -not (Test-Path -LiteralPath $root -PathType Container)) { continue }
        $prefix = (Resolve-Path -LiteralPath $root).Path
        $candidates = @($prefix)
        foreach ($relative in 'Library\cmake','cmake','build','share\opencv4','lib\cmake\opencv4') {
            $candidates += Join-Path $prefix $relative
        }
        foreach ($config in $candidates) {
            if (-not (Test-Path -LiteralPath (Join-Path $config 'OpenCVConfig.cmake'))) { continue }
            $probe = $config
            $bins = @()
            for ($level=0; $level -lt 5 -and $probe; $level++) {
                foreach ($rel in 'bin','x64\vc17\bin','x64\vc16\bin','x64\vc15\bin') {
                    $bin = Join-Path $probe $rel
                    if ((Test-Path -LiteralPath $bin) -and
                        (Get-ChildItem -Path (Join-Path $bin 'opencv_*.dll') -ErrorAction SilentlyContinue | Select-Object -First 1)) {
                        $bins += $bin
                    }
                }
                $probe = Split-Path -Parent $probe
            }
            if ($bins) { $env:Path = (($bins | Select-Object -Unique) -join ';') + ';' + $env:Path }
            foreach ($bin in $bins) {
                $sdk = Split-Path -Parent $bin
                foreach ($rel in 'lib/qt6/plugins/platforms','plugins/platforms','lib/qt5/plugins/platforms') {
                    $platforms = Join-Path $sdk $rel
                    if (Test-Path -LiteralPath (Join-Path $platforms 'qwindows.dll')) {
                        $env:QT_QPA_PLATFORM_PLUGIN_PATH = $platforms
                        break
                    }
                }
                if ($env:QT_QPA_PLATFORM_PLUGIN_PATH -and
                    (Test-Path -LiteralPath (Join-Path $env:QT_QPA_PLATFORM_PLUGIN_PATH 'qwindows.dll'))) { break }
            }
            return $config
        }
    }
    throw 'OpenCV 4 C++ SDK not located. Pass -OpenCVDir pointing to the folder containing OpenCVConfig.cmake.'
}
