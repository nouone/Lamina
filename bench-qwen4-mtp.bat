@echo off
rem Qwen4-35B-A3B UD-Q6_K_XL + BF16 table (production, run-ai-q6.bat option 7): the model file's own MTP block against the Dec-7 MTP block (download-qwen4-mtp.bat),
rem at verify windows of 2-5 tokens (1-4 drafts), each arm one "lamina bench" run (short questions, 4K and 16K
rem prompts, a coding-agent session; --long adds longer ones), and ISTA-DASLab's GSQ-RCO IQ3_XXS (download-qwen4-iq3xxs.bat)
rem with each MTP block, with nvidia-smi dmon beside it (VRAM, PCIe, power).
rem
rem   bench-qwen4-mtp.bat [RUNS]          (default 3 runs per arm; about 10 minutes per arm)
rem
rem The bench starts its own server on the same GPUs: stop the production server first (this script refuses to run
rem while a lamina.exe is running). Reports: bench-results\qwen4-mtp-1207\<arm>\, comparisons against own-s4
rem (today's production: the model's own block, --spec 4) in compare-<arm>.txt.
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "EXE=%ROOT%build\lamina.exe"
set "BASE=H:\strata\Lamina-data"
set "MODEL=%BASE%\models\qwen4-35b-ud-q6-k-xl-bf16"
set "MTP=%BASE%\models\qwen4-mtp-1207\mtp-Qwen4-35B-A3B-Q8_0.gguf"
set "OUT=%ROOT%bench-results\qwen4-mtp-1207"
set "RUNS=3"
if not "%~1"=="" set "RUNS=%~1"

tasklist /FI "IMAGENAME eq lamina.exe" 2>nul | find /I "lamina.exe" >nul
if not errorlevel 1 (
    echo A lamina.exe is running: stop the production server first ^(the bench needs the same GPUs^).
    exit /b 1
)
if not exist "%EXE%" ( echo missing: "%EXE%" & exit /b 1 )
if not exist "%MTP%" ( echo missing: "%MTP%" - run download-qwen4-mtp.bat first & exit /b 1 )
set "GGUF="
for /R "%MODEL%" %%F in (Qwen4-35B-A3B-*UD-Q6_K_XL-00001-of-*.gguf Qwen4-35B-A3B-*UD-Q6_K_XL.gguf) do (
    if exist "%%~fF" if not defined GGUF set "GGUF=%%~fF"
)
if not defined GGUF ( echo model not found under "%MODEL%" & exit /b 1 )
set "IQ3=%BASE%\models\qwen4-gsq-iq3-xxs\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if not exist "%IQ3%" echo IQ3_XXS not found ^(download-qwen4-iq3xxs.bat^): its arms are skipped
if not exist "%OUT%" mkdir "%OUT%"

rem the production command's engine options, without the conversation cache's spill (each arm starts cold alike)
set "COMMON=--max-context 787288 --ple-io direct --kv-grow --ram-reserve-mib 24576 --runs %RUNS% --long"

rem arm = name|model (q6, iq3, or iq3g1: IQ3_XXS on the RTX 3090 alone)|engine options
set "ARMS=own-s2|q6|--spec 2;own-s3|q6|--spec 3;own-s4|q6|--spec 4;own-s5|q6|--spec 5;new-s2|q6|--drafter "%MTP%" --spec 2;new-s3|q6|--drafter "%MTP%" --spec 3;new-s4|q6|--drafter "%MTP%" --spec 4;new-s5|q6|--drafter "%MTP%" --spec 5;new-s4-p05|q6|--drafter "%MTP%" --spec 4 --spec-min-p 0.5;new-s5-p05|q6|--drafter "%MTP%" --spec 5 --spec-min-p 0.5;iq3-own-s4|iq3|--spec 4;iq3-new-s4|iq3|--drafter "%MTP%" --spec 4;iq3-new-s5|iq3|--drafter "%MTP%" --spec 5;iq3-3090-s4|iq3g1|--spec 4"

:next
if "!ARMS!"=="" goto compare
for /f "tokens=1* delims=;" %%a in ("!ARMS!") do (
    set "ARM=%%a"
    set "ARMS=%%b"
)
for /f "tokens=1,2* delims=|" %%n in ("!ARM!") do (
    set "NAME=%%n"
    set "WHICH=%%o"
    set "OPTS=%%p"
)
set "M=%GGUF%"
set GPUS=--gpu "RTX 3090" --gpu "RTX 5070 Ti"
if "!WHICH!"=="iq3" set "M=%IQ3%"
if "!WHICH!"=="iq3g1" set "M=%IQ3%"
if "!WHICH!"=="iq3g1" set GPUS=--gpu "RTX 3090"
if not exist "!M!" ( echo !NAME!: no model file, skipped & goto next )
echo.
echo ==== !NAME!: !OPTS!
if exist "%OUT%\!NAME!\" ( echo already measured, skipped ^(delete the folder to measure again^) & goto next )
start "dmon-!NAME!" /b cmd /c nvidia-smi dmon -s pucmt -o T -f "%OUT%\!NAME!-dmon.txt"
"%EXE%" bench -m "!M!" !GPUS! %COMMON% !OPTS! --out "%OUT%\!NAME!"
set "RC=!errorlevel!"
taskkill /IM nvidia-smi.exe /F >nul 2>&1
if not "!RC!"=="0" echo !NAME!: the bench stopped with !RC! ^(see its report folder^)
goto next

:compare
for /d %%d in ("%OUT%\*") do (
    if /I not "%%~nxd"=="own-s4" (
        set "A=" & set "B="
        for /R "%OUT%\own-s4" %%r in (results.json) do if exist "%%~fr" set "A=%%~fr"
        for /R "%%~fd" %%r in (results.json) do if exist "%%~fr" set "B=%%~fr"
        if defined A if defined B "%EXE%" bench --compare "!A!" "!B!" > "%OUT%\compare-%%~nxd.txt" 2>&1
    )
)
rem the quant against production's quant, both with the new MTP block
set "A=" & set "B="
for /R "%OUT%\new-s4" %%r in (results.json) do if exist "%%~fr" set "A=%%~fr"
for /R "%OUT%\iq3-new-s4" %%r in (results.json) do if exist "%%~fr" set "B=%%~fr"
if defined A if defined B "%EXE%" bench --compare "!A!" "!B!" > "%OUT%\compare-iq3-vs-q6-new-s4.txt" 2>&1
echo.
echo Reports and comparisons: "%OUT%"
exit /b 0
