<#
.SYNOPSIS
    Build and package a Windows RDNA2+3+4 HIP release of Valinor (portable zip + Inno Setup .exe installer).
.DESCRIPTION
    Builds llama-server.exe, valinor-launcher.exe, and valinor-updater.exe targeting RDNA2+3+4
    (gfx10-3-generic;gfx11-generic;gfx12-generic) with --offload-compress, stages all required DLLs
    and draft-vocab files, creates dist\valinor-win-x64-hip.zip + .sha256, and runs Inno Setup (ISCC.exe)
    if installed to build dist\Valinor-Setup-win-x64.exe + .sha256.
#>
param(
    [string]$RocmPath = "",
    [string]$GpuTargets = "gfx10-3-generic;gfx11-generic;gfx12-generic",
    [string]$BuildDir = "build-release-win",
    [string]$OutDir = "dist",
    [switch]$SkipBuild,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Find-Tool([string[]]$Candidates, [string]$CmdName) {
    $c = Get-Command $CmdName -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in $Candidates) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

$GitExe = Find-Tool @(
    'C:\Program Files\Git\cmd\git.exe',
    'C:\Users\Chris\AppData\Local\GitHubDesktop\app-4.0.1\resources\app\git\cmd\git.exe',
    'C:\Users\Chris\AppData\Local\GitHubDesktop\app-4.0.0\resources\app\git\cmd\git.exe'
) 'git'

$CmakeExe = Find-Tool @(
    'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe',
    'C:\Program Files\CMake\bin\cmake.exe'
) 'cmake'

$NinjaExe = Find-Tool @(
    'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
) 'ninja'

$IsccExe = Find-Tool @(
    'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
    'C:\Program Files\Inno Setup 6\ISCC.exe',
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) 'iscc'

if (-not $RocmPath) {
    if ($env:ROCM_PATH -and (Test-Path $env:ROCM_PATH)) {
        $RocmPath = $env:ROCM_PATH
    } else {
        $hint = 'C:\Users\Chris\StrataBuild\q4lite\saatvik-viniak-Strata-8edd104\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
        if (Test-Path $hint) { $RocmPath = $hint }
    }
}

$CommitSha = "unknown"
if ($GitExe) {
    $CommitSha = (& $GitExe -C $RepoRoot rev-parse HEAD).Trim()
}
$ShortSha = if ($CommitSha.Length -gt 9) { $CommitSha.Substring(0, 9) } else { $CommitSha }
Write-Host "=== Packaging Valinor Windows Release ($ShortSha) ==="
Write-Host "  Repo:       $RepoRoot"
Write-Host "  Targets:    $GpuTargets"
Write-Host "  ROCm SDK:   $RocmPath"

$FullBuildDir = Join-Path $RepoRoot $BuildDir
$FullOutDir   = Join-Path $RepoRoot $OutDir
$StageDir     = Join-Path $FullOutDir "stage-win"

if (-not $SkipBuild) {
    if (-not $CmakeExe -or -not $NinjaExe) { throw "CMake and Ninja are required." }
    if (-not $RocmPath -or -not (Test-Path $RocmPath)) { throw "ROCm SDK not found; pass -RocmPath <dir>." }

    # Locate vcvars64.bat to initialize MSVC CRT/SDK headers cleanly
    $VsWhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
    $VsPath = (& $VsWhere -latest -products * -property installationPath).Trim()
    $VcVars = Join-Path $VsPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $VcVars)) { throw "Could not locate vcvars64.bat under $VsPath" }

    $RocmCmake = $RocmPath -replace '\\', '/'
    $ClangC    = "$RocmCmake/lib/llvm/bin/clang.exe"
    $ClangCXX  = "$RocmCmake/lib/llvm/bin/clang++.exe"
    $HipFlags  = "--rocm-path=$RocmCmake --rocm-device-lib-path=$RocmCmake/lib/llvm/amdgcn/bitcode"

    $BatchScript = @"
@echo off
call "$VcVars" >nul
set "PATH=$RocmPath\bin;$RocmPath\lib\llvm\bin;$(Split-Path $NinjaExe);%PATH%"
"$CmakeExe" -S "$RepoRoot" -B "$FullBuildDir" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_HIP=ON ^
  -DGGML_HIP_OFFLOAD_COMPRESS=ON ^
  -DGPU_TARGETS="$GpuTargets" ^
  -DAMDGPU_TARGETS="$GpuTargets" ^
  -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DVALINOR_GIT_SHA_OVERRIDE="$CommitSha" ^
  -DCMAKE_PREFIX_PATH="$RocmCmake" ^
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$RocmCmake" ^
  -DCMAKE_C_COMPILER="$ClangC" ^
  -DCMAKE_CXX_COMPILER="$ClangCXX" ^
  -DCMAKE_HIP_COMPILER="$ClangCXX" ^
  -DCMAKE_HIP_FLAGS="$HipFlags"
if errorlevel 1 exit /b 1
"$CmakeExe" --build "$FullBuildDir" --target llama-server valinor-launcher valinor-updater
"@
    $TmpBat = Join-Path $env:TEMP "valinor-build-win.bat"
    Set-Content -Path $TmpBat -Value $BatchScript -Encoding ASCII
    & cmd.exe /c $TmpBat
    if ($LASTEXITCODE -ne 0) { throw "Windows build failed (exit $LASTEXITCODE)" }
    Remove-Item $TmpBat -ErrorAction SilentlyContinue
}

# Stage release payload
New-Item -ItemType Directory -Force -Path $FullOutDir | Out-Null
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$BinDir = Join-Path $FullBuildDir "bin"
$RequiredFiles = @(
    "valinor-launcher.exe",
    "valinor-updater.exe",
    "llama-server.exe",
    "llama-common.dll",
    "llama-server-impl.dll",
    "llama.dll",
    "mtmd.dll",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml-hip.dll"
)
foreach ($f in $RequiredFiles) {
    $src = Join-Path $BinDir $f
    if (-not (Test-Path $src)) { throw "Missing built artifact: $src" }
    Copy-Item $src (Join-Path $StageDir $f)
}

# Bundle draft-vocab files if present
$VocabSrc = Join-Path $RepoRoot "data\draft-vocab"
if (Test-Path $VocabSrc) {
    $VocabDst = Join-Path $StageDir "data\draft-vocab"
    New-Item -ItemType Directory -Force -Path $VocabDst | Out-Null
    Copy-Item "$VocabSrc\*" $VocabDst -Recurse -Force
}

Set-Content -Path (Join-Path $StageDir "VERSION.txt") -Value $ShortSha -Encoding ASCII

# Create portable / self-updater zip
$ZipPath = Join-Path $FullOutDir "valinor-win-x64-hip.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath }
Write-Host "==> Creating $ZipPath ..."
Push-Location $StageDir
& tar.exe -a -c -f $ZipPath *
Pop-Location
if (-not (Test-Path $ZipPath)) { throw "Failed to create $ZipPath" }

$ZipSha = (Get-FileHash $ZipPath -Algorithm SHA256).Hash.ToLower()
Set-Content -Path "$ZipPath.sha256" -Value "$ZipSha  valinor-win-x64-hip.zip" -Encoding ASCII
Write-Host "  ZIP: $([math]::Round((Get-Item $ZipPath).Length/1MB, 1)) MiB  SHA256=$ZipSha"

# Build Inno Setup installer if ISCC.exe is installed
if (-not $SkipInstaller) {
    if ($IsccExe) {
        Write-Host "==> Building Windows Inno Setup installer with $IsccExe ..."
        $IssPath = Join-Path $RepoRoot "packaging\windows\valinor-setup.iss"
        & $IsccExe "/DAppCommit=$ShortSha" "/DStageDir=$StageDir" "/DOutputDir=$FullOutDir" $IssPath
        if ($LASTEXITCODE -ne 0) { throw "ISCC failed (exit $LASTEXITCODE)" }
        $SetupExe = Join-Path $FullOutDir "Valinor-Setup-win-x64.exe"
        $ExeSha = (Get-FileHash $SetupExe -Algorithm SHA256).Hash.ToLower()
        Set-Content -Path "$SetupExe.sha256" -Value "$ExeSha  Valinor-Setup-win-x64.exe" -Encoding ASCII
        Write-Host "  SETUP: $([math]::Round((Get-Item $SetupExe).Length/1MB, 1)) MiB  SHA256=$ExeSha"
    } else {
        Write-Warning "Inno Setup (ISCC.exe) not installed. Portable zip built; install Inno Setup 6 (winget install JRSoftware.InnoSetup) to build Valinor-Setup-win-x64.exe."
    }
}
Write-Host "=== Done! Artifacts in $FullOutDir ==="
