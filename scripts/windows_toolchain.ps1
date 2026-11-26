function Find-VisionVisualStudio {
    $locator = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $locator) {
        & $locator -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
}

function Enter-VisionToolchain {
    $vsRoot = Find-VisionVisualStudio
    if (-not $vsRoot) {
        throw 'Missing MSVC x64 tools. Install Visual Studio Desktop development with C++, Windows SDK, and C++ CMake tools.'
    }
    $launcher = Join-Path $vsRoot 'Common7\Tools\Launch-VsDevShell.ps1'
    if (-not (Test-Path -LiteralPath $launcher)) { throw "Missing developer shell: $launcher" }
    & $launcher -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Host
    foreach ($required in @('cl.exe', 'link.exe', 'rc.exe', 'cmake.exe', 'ctest.exe', 'ninja.exe')) {
        if (-not (Get-Command $required -CommandType Application -ErrorAction SilentlyContinue)) {
            throw "Developer shell is missing $required. Check the VS C++ and Windows SDK components."
        }
    }
    if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') { throw 'The MSVC target architecture must be x64.' }
}
