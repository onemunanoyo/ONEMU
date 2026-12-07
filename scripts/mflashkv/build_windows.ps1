<#
.SYNOPSIS
  One-command Windows build script for Jimoto-no-MFlashKV (Strata + 3-tier NVMe KV cache).

.DESCRIPTION
  Auto-detects Visual Studio 2022 (BuildTools / Community / Professional / Enterprise) and CUDA Toolkit,
  configures CMake with Ninja (STRATA_GEOMETRY=q4_lite by default), builds strata.exe, and optionally
  builds & runs the standalone CPU + DirectFile NVMe unit test (kv_ssd_tier_test.exe).

.EXAMPLE
  .\scripts\mflashkv\build_windows.ps1
  .\scripts\mflashkv\build_windows.ps1 -RunUnitTest
  .\scripts\mflashkv\build_windows.ps1 -UnitTestOnly
  .\scripts\mflashkv\build_windows.ps1 -CudaArch 89 -BuildDir build-cuda
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build-cuda",
    [string]$Geometry = "q4_lite",
    [string]$CudaArch = "",
    [switch]$RunUnitTest,
    [switch]$UnitTestOnly,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Find-VsDevBat {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        # Prefer VS 2022 (17.x) for best CUDA nvcc compatibility, then fall back to latest installed VS.
        $installPath = & $vswhere -version "[17.0,18.0)" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if (-not $installPath) {
            $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        }
        if ($installPath) {
            $bat = Join-Path $installPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $bat) { return $bat }
        }
    }
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    throw "Visual Studio 2022 C++ Build Tools (vcvars64.bat) not found. Please install VS 2022 with 'Desktop development with C++'."
}

function Find-CMake([string]$VsVarsBat) {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $vsRoot = Split-Path (Split-Path (Split-Path (Split-Path $VsVarsBat)))
    $vsCmake = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (Test-Path $vsCmake) { return $vsCmake }
    throw "cmake.exe not found in PATH or Visual Studio installation."
}

function Find-CudaRoot {
    if ($env:CUDA_PATH -and (Test-Path $env:CUDA_PATH)) { return $env:CUDA_PATH }
    $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $base) {
        $latest = Get-ChildItem -Directory $base | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest) { return $latest.FullName }
    }
    return ""
}

$vcvars = Find-VsDevBat
$cmake = Find-CMake $vcvars
$cudaRoot = Find-CudaRoot
Write-Host "[MFlashKV] Repo     : $RepoRoot" -ForegroundColor Cyan
Write-Host "[MFlashKV] VS2022   : $vcvars" -ForegroundColor Cyan
Write-Host "[MFlashKV] CMake    : $cmake" -ForegroundColor Cyan
if ($cudaRoot) { Write-Host "[MFlashKV] CUDA     : $cudaRoot" -ForegroundColor Cyan }

if ($RunUnitTest -or $UnitTestOnly) {
    $testDir = Join-Path $RepoRoot "build-kv-ssd-test"
    New-Item -ItemType Directory -Force -Path $testDir | Out-Null
    $testExe = Join-Path $testDir "kv_ssd_tier_test.exe"
    $srcTest = Join-Path $RepoRoot "engine\tests\core\kv_ssd_tier_test.cpp"
    $srcTier = Join-Path $RepoRoot "engine\src\core\kv_ssd_tier.cpp"
    $srcFile = Join-Path $RepoRoot "engine\src\platform\direct_file.cpp"
    $incDir  = Join-Path $RepoRoot "engine\include"

    Write-Host "`n[MFlashKV] Building standalone kv_ssd_tier_test.exe ..." -ForegroundColor Yellow
    $clCmd = "call `"$vcvars`" >nul && cd /d `"$testDir`" && cl /nologo /O2 /EHsc /std:c++20 /I`"$incDir`" `"$srcTest`" `"$srcTier`" `"$srcFile`" /Fe:`"$testExe`""
    cmd /c $clCmd
    if ($LASTEXITCODE -ne 0) { throw "kv_ssd_tier_test build failed (exit $LASTEXITCODE)." }

    Write-Host "[MFlashKV] Running kv_ssd_tier_test.exe ..." -ForegroundColor Yellow
    & $testExe
    if ($LASTEXITCODE -ne 0) { throw "kv_ssd_tier_test failed (exit $LASTEXITCODE)." }
    Write-Host "[MFlashKV] Unit tests PASSED!" -ForegroundColor Green

    if ($UnitTestOnly) { exit 0 }
}

if (-not $cudaRoot) {
    throw "CUDA Toolkit not found. Set CUDA_PATH or install NVIDIA CUDA Toolkit."
}

$fullBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }
if ($Clean -and (Test-Path $fullBuildDir)) {
    Write-Host "[MFlashKV] Cleaning $fullBuildDir ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $fullBuildDir
}

$engineSrc = Join-Path $RepoRoot "engine"
$cacheFile = Join-Path $fullBuildDir "CMakeCache.txt"

if (-not (Test-Path $cacheFile)) {
    Write-Host "`n[MFlashKV] Configuring CMake ($Geometry) in $fullBuildDir ..." -ForegroundColor Yellow
    $archArg = if ($CudaArch) { "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch" } else { "" }
    $cfgCmd = "call `"$vcvars`" >nul && `"$cmake`" -S `"$engineSrc`" -B `"$fullBuildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=$Geometry $archArg"
    cmd /c $cfgCmd
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit $LASTEXITCODE)." }
}

Write-Host "`n[MFlashKV] Building strata.exe ..." -ForegroundColor Yellow
$bldCmd = "call `"$vcvars`" >nul && `"$cmake`" --build `"$fullBuildDir`" --target strata --parallel"
cmd /c $bldCmd
if ($LASTEXITCODE -ne 0) { throw "Build failed (exit $LASTEXITCODE)." }

$exePath = Join-Path $fullBuildDir "strata.exe"
Write-Host "`n[MFlashKV] Build succeeded: $exePath" -ForegroundColor Green
