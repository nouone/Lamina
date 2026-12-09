@echo off
rem Basalt (https://github.com/jesdga95/basalt, Blackwell-only, a Strata fork) for the RTX 5070 Ti, beside Lamina:
rem   1. clones Basalt's main into H:\strata\basalt (its v0.4.1 release of Nov 16 predates Qwen4) and records the commit
rem   2. builds it with Visual Studio 2022's C++ tools and CUDA 13, for sm_120 (-DBASALT_MODELS=all)
rem   3. makes its Python environment (.venv, requirements.txt): "basalt serve" runs the Python server as a child
rem   4. downloads Qwen4-35B-A3B-NVFP4.basalt (34.4 GB, jesdga/Qwen4-35B-A3B-Basalt at 9d50f2fa) with hf, checked by SHA-256
rem Nothing of Lamina's is touched. Run it again to go on after a step that stopped.
setlocal
set "SRC=H:\strata\basalt"
set "PACKDIR=H:\strata\Lamina-data\models\basalt-qwen4"
set "PACK=Qwen4-35B-A3B-NVFP4.basalt"
set "PACKREV=9d50f2fabe6d78389e9ad26c013ac9d2bb45edd0"
set "PACKSHA=09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"
for %%t in (git hf python) do (
    where %%t >nul 2>nul || ( echo %%t was not found on the PATH & exit /b 1 )
)

rem ---- 1. source
if not exist "%SRC%\.git" (
    git clone https://github.com/jesdga95/basalt "%SRC%" || exit /b 1
)
for /f %%c in ('git -C "%SRC%" rev-parse HEAD') do set "COMMIT=%%c"
echo Basalt commit %COMMIT%
echo %COMMIT%> "%SRC%\BUILT_COMMIT.txt"

rem ---- 2. build (a Visual Studio developer environment, found with vswhere)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VSCMD_VER (
    if not exist "%VSWHERE%" ( echo vswhere was not found: run this from an x64 VS 2022 developer prompt & exit /b 1 )
    for /f "usebackq delims=" %%v in (`"%VSWHERE%" -latest -version [17^,18^) -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%v"
)
if not defined VSCMD_VER (
    if not defined VS ( echo Visual Studio 2022's C++ tools were not found & exit /b 1 )
    call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
)
pushd "%SRC%"
if not exist build\build.ninja (
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DCMAKE_CUDA_ARCHITECTURES=120 || ( popd & exit /b 1 )
)
cmake --build build || ( popd & echo the build stopped: run this again ^(it goes on^) & exit /b 1 )
set "EXE="
for /f "delims=" %%e in ('where /r "%SRC%" basalt.exe 2^>nul') do if not defined EXE set "EXE=%%e"
if not defined EXE ( popd & echo the build made no basalt.exe & exit /b 1 )
echo engine: %EXE%

rem ---- 3. the server's Python environment
if not exist .venv\Scripts\python.exe python -m venv .venv || ( popd & exit /b 1 )
.venv\Scripts\python -m pip install -q -r requirements.txt || ( popd & exit /b 1 )
popd

rem ---- 4. the Qwen4 pack
if not exist "%PACKDIR%\%PACK%" (
    hf download jesdga/Qwen4-35B-A3B-Basalt %PACK% --revision %PACKREV% --local-dir "%PACKDIR%" || exit /b 1
)
set "HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "%PACKDIR%\%PACK%" SHA256') do if not defined HASH set "HASH=%%h"
set "HASH=%HASH: =%"
if /i not "%HASH%"=="%PACKSHA%" ( echo %PACK% is not the pinned file ^(SHA-256 %HASH%^): move it away and run this again & exit /b 1 )
echo %PACK%: checked
echo.
echo Basalt is ready: bench-basalt.bat measures it on the RTX 5070 Ti.
exit /b 0
