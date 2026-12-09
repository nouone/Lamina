@echo off
rem SC117's abliterated Qwen4-35B-A3B GSQ-RCO IQ3_XXS main file (15.5 GB, Dec-7 MTP synced) at commit b122be76,
rem with hf download, checked by SHA-256. Its n-gram table (shard 2) is not downloaded: the BF16 table beside the
rem UD-Q6_K_XL + BF16 model (the same 40,960,917,696-byte file) is hard-linked in under the shard's name.
rem
rem   download-qwen4-iq3xxs-abl.bat [FOLDER]   (default H:\strata\Lamina-data\models\qwen4-gsq-iq3-xxs-abl)
rem Not used by run-ai-mtp.bat until tools\gguf_audit.py has compared it with ISTA-DASLab's file and passed it.
setlocal
set "REPO=SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF"
set "REV=b122be76466f0470f62bc75bdcb42b1389d5ae45"
set "SHA=8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3"
set "SRC=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"
set "NAME=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"
set "DEST=H:\strata\Lamina-data\models\qwen4-gsq-iq3-xxs-abl"
if not "%~1"=="" set "DEST=%~f1"
set "FILE=%DEST%\%NAME%"
where hf >nul 2>nul
if errorlevel 1 ( echo hf was not found: pip install -U "huggingface_hub[cli]" & exit /b 1 )
if exist "%FILE%" goto check
echo %NAME% (15.5 GB) from %REPO% at %REV% ...
hf download "%REPO%" "%SRC%" --revision %REV% --local-dir "%DEST%"
if errorlevel 1 ( echo the download failed: run this again to go on from where it stopped & exit /b 1 )
if /I not "%SRC%"=="%NAME%" move /y "%DEST%\%SRC:/=\%" "%FILE%" >nul
:check
call :sha "%FILE%"
if /i not "%HASH%"=="%SHA%" ( echo "%FILE%" is not the pinned file ^(SHA-256 %HASH%^): move it away and run this again & exit /b 1 )
echo %NAME%: checked ^(SHA-256 %SHA:~0,12%...^)
set "TABLE=H:\strata\Lamina-data\models\qwen4-35b-ud-q6-k-xl-bf16\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
set "SHARD2=%DEST%\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf"
if exist "%SHARD2%" ( echo n-gram table: there already & exit /b 0 )
if not exist "%TABLE%" ( echo BF16 table not found: "%TABLE%" & exit /b 1 )
mklink /H "%SHARD2%" "%TABLE%" >nul
if errorlevel 1 ( echo the hard link failed: copy "%TABLE%" to "%SHARD2%" & exit /b 1 )
echo n-gram table: hard-linked from "%TABLE%"
exit /b 0

:sha
set "HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile %1 SHA256') do if not defined HASH set "HASH=%%h"
if not defined HASH exit /b 1
set "HASH=%HASH: =%"
exit /b 0
