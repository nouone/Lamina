@echo off
rem Qwen4-35B-A3B's updated MTP block (Qwen commit e45bb95, "Update MTP weights (1207)") as unsloth's standalone
rem Q8_0 file, at unsloth's commit 00b08184 ("Official Qwen4 MTP update"), with hf download, checked by SHA-256.
rem
rem   download-qwen4-mtp.bat [FOLDER]      (default H:\strata\Lamina-data\models\qwen4-mtp-1207)
rem
rem A folder of its own: no model file is touched; rollback is LAMINA_QWEN4_MTP=off. run-ai-mtp.bat uses it.
setlocal
set "REPO=unsloth/Qwen4-35B-A3B-GGUF"
set "REV=00b08184c5b2e4e98cb4c306ac95f86375950aa4"
set "SHA=09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6"
set "SRC=MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
set "NAME=mtp-Qwen4-35B-A3B-Q8_0.gguf"
set "DEST=H:\strata\Lamina-data\models\qwen4-mtp-1207"
if not "%~1"=="" set "DEST=%~f1"
set "FILE=%DEST%\%NAME%"
where hf >nul 2>nul
if errorlevel 1 ( echo hf was not found: pip install -U "huggingface_hub[cli]" & exit /b 1 )
if exist "%FILE%" goto check
echo %NAME% (2.0 GB) from %REPO% at %REV% ...
hf download "%REPO%" "%SRC%" --revision %REV% --local-dir "%DEST%"
if errorlevel 1 ( echo the download failed: run this again to go on from where it stopped & exit /b 1 )
if /I not "%SRC%"=="%NAME%" move /y "%DEST%\%SRC:/=\%" "%FILE%" >nul
:check
call :sha "%FILE%"
if /i not "%HASH%"=="%SHA%" ( echo "%FILE%" is not the pinned file ^(SHA-256 %HASH%^): move it away and run this again & exit /b 1 )
echo %NAME%: checked ^(SHA-256 %SHA:~0,12%...^)
echo run-ai-mtp.bat uses it; elsewhere: --drafter "%FILE%"
exit /b 0

:sha
set "HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile %1 SHA256') do if not defined HASH set "HASH=%%h"
if not defined HASH exit /b 1
set "HASH=%HASH: =%"
exit /b 0
