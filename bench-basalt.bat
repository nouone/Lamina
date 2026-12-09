@echo off
rem Basalt with Qwen4-35B-A3B (NVFP4 pack) on the RTX 5070 Ti alone, measured by the same "lamina bench --long" suite as
rem bench-qwen4-mtp.bat, so its numbers compare with Lamina's arms. Two arms: Basalt's default drafter on one card
rem (DFlash 2) and its MTP drafter. Lamina may keep serving on the RTX 3090 alone (run-ai-mtp.bat 2), not on both cards.
rem
rem   bench-basalt.bat [RUNS]          (default 3)
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "LAMINA=%ROOT%build\lamina.exe"
set "SRC=H:\strata\basalt"
set "PACK=H:\strata\Lamina-data\models\basalt-qwen4\Qwen4-35B-A3B-NVFP4.basalt"
set "OUT=%ROOT%bench-results\qwen4-mtp-1207"
set "PORT=8091"
set "RUNS=3"
if not "%~1"=="" set "RUNS=%~1"
if not exist "%PACK%" ( echo missing: "%PACK%" - run setup-basalt.bat & exit /b 1 )
set "EXE="
for /f "delims=" %%e in ('where /r "%SRC%" basalt.exe 2^>nul') do if not defined EXE set "EXE=%%e"
if not defined EXE ( echo no basalt.exe under "%SRC%" - run setup-basalt.bat & exit /b 1 )
set "PATH=%SRC%\.venv\Scripts;%PATH%"

rem the RTX 5070 Ti's number as nvidia-smi counts (Basalt's "gpu"), and whether Lamina holds it
set "IDX="
for /f "tokens=1,2 delims=," %%a in ('nvidia-smi --query-gpu^=index^,name --format^=csv^,noheader') do (
    echo %%b | find /I "5070 Ti" >nul && set "IDX=%%a"
)
if not defined IDX ( echo nvidia-smi names no RTX 5070 Ti & exit /b 1 )
nvidia-smi --query-compute-apps=name --format=csv,noheader -i %IDX% 2>nul | find /I "lamina" >nul
if not errorlevel 1 ( echo Lamina is using the RTX 5070 Ti: restart it on the RTX 3090 alone ^(run-ai-mtp.bat 2^) or stop it & exit /b 1 )
"%EXE%" --help > "%OUT%\basalt-help.txt" 2>&1

for %%A in ("basalt-dflash|" "basalt-mtp|--drafter mtp") do (
    for /f "tokens=1* delims=|" %%n in (%%A) do ( set "NAME=%%n" & set "OPTS=%%o" )
    echo.
    echo ==== !NAME!: !OPTS!
    if exist "%OUT%\!NAME!\" (
        echo already measured, skipped
    ) else (
        set "LOG=%OUT%\!NAME!-server.log"
        start "basalt-!NAME!" /min cmd /c ""%EXE%" serve "%PACK%" --gpu %IDX% --port %PORT% --kv int8 --max-context 262144 --ple-io ram !OPTS! > "!LOG!" 2>&1"
        set "READY="
        rem Basalt says "ready" and answers /v1/models before it loads the weights: ready means a real one-token reply
        for /l %%i in (1,1,180) do if not defined READY (
            curl -s -f -m 120 http://127.0.0.1:%PORT%/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"lamina\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" >nul 2>&1 && set "READY=1"
            if not defined READY timeout /t 5 /nobreak >nul
        )
        if not defined READY (
            echo Basalt did not get ready in 15 minutes: see "!LOG!"
        ) else (
            start "dmon-!NAME!" /b cmd /c nvidia-smi dmon -i %IDX% -s pucmt -o T -f "%OUT%\!NAME!-dmon.txt"
            "%LAMINA%" bench --url http://127.0.0.1:%PORT% --foreign --runs %RUNS% --long --out "%OUT%\!NAME!"
            taskkill /IM nvidia-smi.exe /F >nul 2>&1
        )
        taskkill /FI "WINDOWTITLE eq basalt-!NAME!*" /T /F >nul 2>&1
        taskkill /IM basalt.exe /F >nul 2>&1
        timeout /t 5 /nobreak >nul
    )
)
echo.
echo Reports: "%OUT%\basalt-*"
exit /b 0
