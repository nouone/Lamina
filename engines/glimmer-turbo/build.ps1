#requires -Version 5.1
<#
  Builds the engine glimmer-turbo for Lamina: engines\glimmer-turbo\lamina-glimmer-turbo.dll beside lamina.exe.

    .\engines\glimmer-turbo\build.ps1 -Into build            fetch turbo, patch it, build, copy beside build\lamina.exe
    .\engines\glimmer-turbo\build.ps1 -Turbo https://github.com/ApatheticMioz/glimmer-turbo-win -Version v0.7.0 -PrepareOnly
                                                             a newer turbo: does our patch still go on it?

  Turbo is https://github.com/ApatheticMioz/glimmer-turbo-win. It is fetched from a
  copy of that repository (nouone/glimmer-turbo-win), so that a build does not depend on the original, at the version
  TURBO_VERSION pins: llama.cpp's source at the commit its own scripts\build.ps1 names, with its patches in that script's
  order, each checked against the SHA-256 given there. Nothing of it is kept in Lamina. lamina-hooks.patch, a few lines, goes on last.
  Requires what turbo requires: Visual Studio's C++ tools, the CUDA Toolkit, Git.
#>
param(
    [string]$Into = '',        # the folder(s) of lamina.exe, comma-separated: the DLLs go to engines\glimmer-turbo there
    [string]$Version = '',     # turbo's tag or commit (default: TURBO_VERSION's)
    [string]$Turbo = 'https://github.com/nouone/glimmer-turbo-win',   # or the original, or a local clone
    [string]$Work = '',        # the sources and the build (default: build-glimmer-turbo in Lamina's folder)
    [string]$Arch = '86',      # the GPUs' CUDA architectures: 86 is the RTX 30 series
    [int]$Jobs = [Math]::Max(1, [Math]::Min(12, [Environment]::ProcessorCount)),
    [switch]$PrepareOnly       # the patched sources only
)
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Repo = Split-Path -Parent (Split-Path -Parent $Here)
$pinned = @(Get-Content -LiteralPath (Join-Path $Here 'TURBO_VERSION'))
if (-not $Version) { $Version = $pinned[1] }
if (-not $Work) { $Work = Join-Path $Repo 'build-glimmer-turbo' }
$Work = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Work)
$clone = Join-Path $Work 'turbo'
$source = Join-Path $Work ('llama.cpp-' + ($Version -replace '[^\w.\-]', '_'))
$done = Join-Path $source '.lamina-prepared'

function Invoke-Checked([string]$What, [scriptblock]$Run) {
    & $Run
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}
function Assert-Sha256([string]$File, [string]$Want) {
    $got = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $Want) { throw "${File}: its SHA-256 is $got, and turbo's build.ps1 says $Want" }
}

New-Item -ItemType Directory -Force $Work | Out-Null
$hooks = Join-Path $Here 'lamina-hooks.patch'
$hooksHash = (Get-FileHash -LiteralPath $hooks -Algorithm SHA256).Hash
if (-not ((Test-Path -LiteralPath $done) -and (Get-Content -LiteralPath $done -Raw).Trim() -eq $hooksHash)) {
    # (its patches' checksums are of LF files)
    if (-not (Test-Path -LiteralPath $clone)) {
        Invoke-Checked 'git clone' { git clone -q -c core.autocrlf=false $Turbo $clone }
    } else {
        Invoke-Checked 'git fetch' { git -C $clone fetch -q --tags $Turbo }
    }
    Invoke-Checked "turbo's version $Version" { git -C $clone -c advice.detachedHead=false checkout -q $Version }

    # what turbo's own build script pins
    $script = Get-Content -LiteralPath (Join-Path $clone 'scripts\build.ps1') -Raw
    $value = @{}
    foreach ($m in [regex]::Matches($script, "(?m)^\`$(\w+)\s*=\s*'([^']+)'")) { $value[$m.Groups[1].Value] = $m.Groups[2].Value }
    $file = @{}
    foreach ($m in [regex]::Matches($script, "(?m)^\`$(\w+)\s*=\s*Join-Path \`$Root '(patches\\[^']+)'")) { $file[$m.Groups[1].Value] = $m.Groups[2].Value }
    $order = @([regex]::Matches($script, 'git -C \$Source apply [^\r\n]*\$(\w+)') | ForEach-Object { $_.Groups[1].Value })
    if (-not $value.LlamaCommit -or -not $value.TarballSha -or $order.Count -eq 0 -or $order.Count -ne $file.Count) {
        throw "turbo's scripts\build.ps1 has another form than this script reads ($($order.Count) patches applied, $($file.Count) named)"
    }

    $tarball = Join-Path $Work "llama.cpp-$($value.LlamaCommit).tar.gz"
    if (-not (Test-Path -LiteralPath $tarball)) {
        $url = "https://github.com/ggml-org/llama.cpp/archive/$($value.LlamaCommit).tar.gz"
        Write-Host "[glimmer-turbo] downloading $url"
        Invoke-Checked 'the download' { curl.exe -fsSL --retry 5 --retry-delay 2 -o $tarball $url }
    }
    Assert-Sha256 $tarball $value.TarballSha
    if (Test-Path -LiteralPath $source) { Remove-Item -LiteralPath $source -Recurse -Force }   # this script's own folder
    New-Item -ItemType Directory $source | Out-Null
    Invoke-Checked 'tar' { & "$env:SystemRoot\System32\tar.exe" -xzf $tarball -C $source --strip-components=1 }
    Invoke-Checked 'git init' { git -C $source init -q }   # (git apply ignores a folder inside another repository)
    git -C $source config core.autocrlf false
    foreach ($name in $order) {
        $patch = Join-Path $clone $file[$name]
        Assert-Sha256 $patch $value["${name}Sha"]
        Write-Host "[glimmer-turbo] $($file[$name])"
        Invoke-Checked $file[$name] { git -C $source apply --whitespace=nowarn $patch }
    }
    # with LF whatever this checkout's line ends are
    $lf = Join-Path $Work 'lamina-hooks.patch'
    [IO.File]::WriteAllText($lf, [IO.File]::ReadAllText($hooks).Replace("`r`n", "`n"))
    Write-Host '[glimmer-turbo] lamina-hooks.patch'
    Invoke-Checked "lamina-hooks.patch does not go on turbo $Version (its few lines need a new place): it" { git -C $source apply --whitespace=nowarn $lf }
    Set-Content -LiteralPath $done -Value $hooksHash -Encoding ASCII
}
Write-Host "[glimmer-turbo] turbo $Version is ready: $source"
if ($PrepareOnly) { return }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with the C++ build tools was not found' }
$cuda = $env:CUDA_PATH
if (-not $cuda -or -not (Test-Path -LiteralPath (Join-Path $cuda 'bin\nvcc.exe'))) { throw 'CUDA_PATH names no CUDA Toolkit' }
$build = Join-Path $Work 'build'
$tools = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake'
$off = 'NATIVE', 'AVX512', 'AVX512_VBMI', 'AVX512_VNNI', 'AVX512_BF16', 'AVX_VNNI' | ForEach-Object { "-DGGML_$_=OFF" }   # (as turbo builds)
$bat = Join-Path $Work 'build.bat'
Set-Content -LiteralPath $bat -Encoding ASCII -Value @"
@echo off
call "$vs\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=$cuda\bin;$tools\CMake\bin;$tools\Ninja;%PATH%"
cmake -S "$Here" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DTURBO_SOURCE_DIR=$($source -replace '\\', '/')" $($off -join ' ') -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$Arch" "-DCMAKE_CUDA_COMPILER=$cuda\bin\nvcc.exe" || exit /b 1
cmake --build "$build" -j $Jobs --target lamina-glimmer-turbo || exit /b 1
"@
$log = Join-Path $Work 'build.log'
Write-Host "[glimmer-turbo] building (its words: $log)"
cmd.exe /d /c "`"$bat`" > `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) {
    Get-Content -LiteralPath $log -Tail 30
    throw "the build failed: $log"
}

$dlls = @(Get-ChildItem (Join-Path $build 'bin') -Filter *.dll)
$cudaBin = Join-Path $cuda 'bin\x64'
if (-not (Test-Path -LiteralPath $cudaBin)) { $cudaBin = Join-Path $cuda 'bin' }
$dlls += Get-ChildItem $cudaBin | Where-Object { $_.Name -match '^(cublas|cublasLt|cudart)64_\d+\.dll$' }
foreach ($to in ($Into -split ',' | Where-Object { $_ })) {
    $folder = Join-Path (Resolve-Path -LiteralPath $to).Path 'engines\glimmer-turbo'
    New-Item -ItemType Directory -Force $folder | Out-Null
    $dlls | Copy-Item -Destination $folder -Force
    Write-Host "[glimmer-turbo] $folder"
}
if (-not $Into) { Write-Host "[glimmer-turbo] built: $(Join-Path $build 'bin') (-Into DIR copies it beside lamina.exe)" }
