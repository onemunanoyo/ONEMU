<#
.SYNOPSIS
  Launch Strata with MFlashKV 3-tier NVMe KV cache (1M context, K8V4, MTP).

.EXAMPLE
  .\scripts\mflashkv\run_1m_k8v4.ps1 `
    -Pack   "path\to\pack-dir" `
    -Native "path\to\trunk40.gguf" `
    -Ple    "path\to\model-00002-of-00002.gguf" `
    -Profile "path\to\expert-profile-40x256.bin" `
    -Mtp    "path\to\mtp-rt-dec7-iq4nl" `
    -KvCacheMb 2048
#>
[CmdletBinding()]
param(
    [string]$Exe = "",
    [Parameter(Mandatory=$true)][string]$Pack,
    [Parameter(Mandatory=$true)][string]$Native,
    [Parameter(Mandatory=$true)][string]$Ple,
    [Parameter(Mandatory=$true)][string]$Profile,
    [string]$Mtp = "",
    [ValidateSet("k8v4", "q4_0", "int8", "fp16")][string]$Kv = "k8v4",
    [int]$MaxContext = 1048576,
    [int]$KvResident = 4096,
    [int]$KvCacheMb = 2048,
    [string]$SsdPath = "",
    [string]$Prefill = "512",
    [int]$VramReserveMib = 1536,
    [int]$Spec = 3,
    [string]$SpecMinP = "0.5",
    [string]$RopeScaling = "yarn",
    [string]$RopeScale = "4",
    [int]$ResidentHeadroomGib = 4,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

if (-not $Exe) {
    $Exe = Join-Path $RepoRoot "build-cuda\strata.exe"
}
if (-not (Test-Path $Exe)) {
    throw "strata.exe not found at '$Exe'. Run .\scripts\mflashkv\build_windows.ps1 first."
}

if (-not $SsdPath) {
    $SsdPath = Join-Path ([System.IO.Path]::GetTempPath()) "strata_1m_$Kv.kv"
}

# Prepend CUDA bin\x64 and bin so cublas64_*.dll resolves cleanly on Windows
$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot) {
    $cudaBase = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaBase) {
        $latest = Get-ChildItem -Directory $cudaBase | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest) { $cudaRoot = $latest.FullName }
    }
}
if ($cudaRoot) {
    $cudaX64 = Join-Path $cudaRoot "bin\x64"
    $cudaBin = Join-Path $cudaRoot "bin"
    $prefix = @()
    if (Test-Path $cudaX64) { $prefix += $cudaX64 }
    if (Test-Path $cudaBin) { $prefix += $cudaBin }
    if ($prefix.Count -gt 0) {
        $env:PATH = ($prefix -join ";") + ";" + $env:PATH
    }
}
$env:STRATA_RESIDENT_HEADROOM_GIB = "$ResidentHeadroomGib"

$cliArgs = @(
    "--serve",
    "--pack", $Pack,
    "--native", $Native,
    "--native-dense-gguf", $Native,
    "--ple-gguf", $Ple,
    "--expert-profile", $Profile,
    "--expert-cache", "auto",
    "--prefill", $Prefill,
    "--vram-reserve-mib", "$VramReserveMib",
    "--kv", $Kv,
    "--spec", "$Spec",
    "--spec-min-p", $SpecMinP,
    "--max-context", "$MaxContext",
    "--kv-resident", "$KvResident",
    "--kv-tier", "ssd",
    "--kv-cache-mb", "$KvCacheMb",
    "--kv-ssd-path", $SsdPath,
    "--host-core", "sibling",
    "--prompt-cache", "0",
    "--conversation-cache-mib", "0",
    "--rope-scaling", $RopeScaling,
    "--rope-scale", $RopeScale
)
if ($Mtp) {
    $cliArgs += @("--mtp", $Mtp)
}
if ($ExtraArgs.Count -gt 0) {
    $cliArgs += $ExtraArgs
}

Write-Host "[MFlashKV] Launching $Exe" -ForegroundColor Cyan
Write-Host "[MFlashKV] ctx=$MaxContext kv=$Kv L1=$KvResident L2=${KvCacheMb}MiB prefill=$Prefill ssd=$SsdPath" -ForegroundColor Cyan
& $Exe @cliArgs
exit $LASTEXITCODE
