@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================================
REM Full COLMAP automatic reconstruction for a numeric scene range.
REM
REM Usage:
REM   run_colmap_auto_full_range_new_output_timed_v1.bat 51 60
REM   run_colmap_auto_full_range_new_output_timed_v1.bat 51 60 force
REM
REM Default mode is resume:
REM   - completed scenes (completion marker exists) are skipped;
REM   - an incomplete old scene folder is renamed to *_partial_<timestamp> and
REM     reconstructed again from scratch, so a half-written database is not reused.
REM ============================================================================

REM ----------------------- PATHS -----------------------
if not defined COLMAP_EXE (echo Set COLMAP_EXE to an absolute path. & exit /b 2)
if not defined IMAGES_PARENT (echo Set IMAGES_PARENT to an absolute path. & exit /b 2)
if not defined WORKSPACES_PARENT (echo Set WORKSPACES_PARENT to an absolute path. & exit /b 2)
if not defined REPORT_DIR (echo Set REPORT_DIR to an absolute path. & exit /b 2)

REM ---------------- ORIGINAL AUTOMATIC_RECONSTRUCTOR SETTINGS ----------------
REM Kept from the user's previous colmap_auto.bat.
set "QUALITY=extreme"
set "SINGLE_CAMERA=1"
set "CAMERA_MODEL=OPENCV"
set "DATA_TYPE=individual"

REM ----------------------- ARGUMENTS -----------------------
set "IDX_START=%~1"
set "IDX_END=%~2"
set "RUN_MODE=%~3"

if "%IDX_START%"=="" goto :USAGE
if "%IDX_END%"=="" goto :USAGE
if "%RUN_MODE%"=="" set "RUN_MODE=resume"
if /I not "%RUN_MODE%"=="resume" if /I not "%RUN_MODE%"=="force" (
  echo [FATAL] Third argument must be resume or force.
  exit /b 2
)

for /f "delims=0123456789" %%A in ("%IDX_START%") do if not "%%A"=="" goto :BAD_RANGE
for /f "delims=0123456789" %%A in ("%IDX_END%") do if not "%%A"=="" goto :BAD_RANGE
set /a START_NUM=%IDX_START%
set /a END_NUM=%IDX_END%
if %START_NUM% GTR %END_NUM% goto :BAD_RANGE

if not exist "%COLMAP_EXE%" (
  echo [FATAL] COLMAP executable not found: "%COLMAP_EXE%"
  exit /b 3
)
if not exist "%IMAGES_PARENT%" (
  echo [FATAL] Image root not found: "%IMAGES_PARENT%"
  exit /b 4
)
if not exist "%WORKSPACES_PARENT%" mkdir "%WORKSPACES_PARENT%"
if not exist "%REPORT_DIR%" mkdir "%REPORT_DIR%"

for /f "delims=" %%A in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyy-MM-dd_HH-mm-ss')"') do set "BATCH_TS=%%A"
set "SUMMARY_CSV=%REPORT_DIR%\colmap_auto_full_%START_NUM%_%END_NUM%_%BATCH_TS%.csv"
echo scene_id,status,image_count,quality,start_time,end_time,elapsed_sec,exit_code,sparse_model_count,fused_ply_count,workspace,log_file>"%SUMMARY_CSV%"

call :GET_EPOCH BATCH_START
set /a OK_COUNT=0
set /a SKIP_COUNT=0
set /a FAIL_COUNT=0

 echo ============================================================================
 echo Full COLMAP automatic reconstruction: %START_NUM% to %END_NUM% ^(inclusive^)
 echo Mode       : %RUN_MODE%
 echo Images     : %IMAGES_PARENT%\^<scene_id^>
 echo Outputs    : %WORKSPACES_PARENT%\^<scene_id^>
 echo Quality    : %QUALITY%
 echo Camera     : %CAMERA_MODEL% ^(single_camera=%SINGLE_CAMERA%^)
 echo Summary    : %SUMMARY_CSV%
 echo ============================================================================

for /L %%I in (%START_NUM%,1,%END_NUM%) do call :PROCESS_SCENE %%I

call :GET_EPOCH BATCH_END
set /a BATCH_SEC=BATCH_END-BATCH_START
call :FORMAT_SEC !BATCH_SEC! BATCH_TEXT

echo.
echo ============================================================================
echo Finished. Success=!OK_COUNT! Skipped=!SKIP_COUNT! Failed=!FAIL_COUNT!
echo Batch time: !BATCH_TEXT! ^(!BATCH_SEC! sec^)
echo Report: "%SUMMARY_CSV%"
echo ============================================================================
if !FAIL_COUNT! GTR 0 exit /b 1
if !SKIP_COUNT! GTR 0 exit /b 1
exit /b 0

:PROCESS_SCENE
setlocal EnableExtensions EnableDelayedExpansion
set "SCENE_ID=%~1"
set "IMAGE_DIR=%IMAGES_PARENT%\!SCENE_ID!"
set "WORKDIR=%WORKSPACES_PARENT%\!SCENE_ID!"
set "COMPLETE_MARKER=!WORKDIR!\automatic_reconstruction_complete.marker"
set "IMAGE_COUNT=0"
set "SPARSE_COUNT=0"
set "FUSED_COUNT=0"
set "EXITCODE=0"
set "STATUS=FAILED"

if not exist "!IMAGE_DIR!" (
  echo [SKIP][!SCENE_ID!] Missing image directory: "!IMAGE_DIR!"
  endlocal & set /a SKIP_COUNT+=1
  exit /b 0
)

for /f "delims=" %%N in ('powershell -NoProfile -Command "$p='!IMAGE_DIR!'; @(Get-ChildItem -LiteralPath $p -File ^| Where-Object { @('.jpg','.jpeg','.png','.tif','.tiff') -contains $_.Extension.ToLower() }).Count"') do set "IMAGE_COUNT=%%N"
if !IMAGE_COUNT! LSS 2 (
  echo [SKIP][!SCENE_ID!] Only !IMAGE_COUNT! image^(s^) found in "!IMAGE_DIR!"
  endlocal & set /a SKIP_COUNT+=1
  exit /b 0
)

if /I "%RUN_MODE%"=="resume" if exist "!COMPLETE_MARKER!" (
  echo [SKIP][!SCENE_ID!] Completion marker found: "!COMPLETE_MARKER!"
  endlocal & set /a SKIP_COUNT+=1
  exit /b 0
)

for /f "delims=" %%A in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyy-MM-dd_HH-mm-ss')"') do set "SCENE_TS=%%A"

if /I "%RUN_MODE%"=="force" if exist "!WORKDIR!" (
  echo [CLEAN][!SCENE_ID!] Removing previous output: "!WORKDIR!"
  rmdir /s /q "!WORKDIR!"
)

REM automatic_reconstructor is safest with a clean workspace. If a previous run
REM stopped halfway and no completion marker exists, preserve it under a renamed
REM folder and restart this scene cleanly.
if /I "%RUN_MODE%"=="resume" if exist "!WORKDIR!" if not exist "!COMPLETE_MARKER!" (
  set "PARTIAL_DIR=%WORKSPACES_PARENT%\!SCENE_ID!_partial_!SCENE_TS!"
  echo [RECOVER][!SCENE_ID!] Previous incomplete output moved to:
  echo                       "!PARTIAL_DIR!"
  move "!WORKDIR!" "!PARTIAL_DIR!" >nul
  if errorlevel 1 (
    echo [FAIL][!SCENE_ID!] Could not preserve the incomplete workspace.
    endlocal & set /a FAIL_COUNT+=1
    exit /b 1
  )
)

mkdir "!WORKDIR!" >nul 2>&1
set "LOGFILE=!WORKDIR!\colmap_auto_!QUALITY!_!SCENE_ID!_!SCENE_TS!.log"
set "SCENE_CSV=!WORKDIR!\automatic_reconstruction_timing.csv"

for /f "delims=" %%A in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyy-MM-dd HH:mm:ss')"') do set "START_ISO=%%A"
call :GET_EPOCH SCENE_START

 echo.
 echo -----------------------------------------------------------------------------
 echo [SCENE !SCENE_ID!] images=!IMAGE_COUNT!
 echo [SCENE !SCENE_ID!] image_path="!IMAGE_DIR!"
 echo [SCENE !SCENE_ID!] workspace="!WORKDIR!"
 echo [SCENE !SCENE_ID!] log="!LOGFILE!"
 echo -----------------------------------------------------------------------------
 echo [automatic_reconstructor] Start !START_ISO!

(
  echo Scene: !SCENE_ID!
  echo Images: !IMAGE_DIR!
  echo Workspace: !WORKDIR!
  echo Quality: %QUALITY%
  echo Data type: %DATA_TYPE%
  echo Single camera: %SINGLE_CAMERA%
  echo Camera model: %CAMERA_MODEL%
  echo Start: !START_ISO!
) >"!LOGFILE!"

REM This is the original automated reconstruction command, with only the image
REM root and the new workspace root changed to the current project structure.
"%COLMAP_EXE%" automatic_reconstructor ^
  --workspace_path "!WORKDIR!" ^
  --image_path "!IMAGE_DIR!" ^
  --quality %QUALITY% ^
  --data_type %DATA_TYPE% ^
  --single_camera %SINGLE_CAMERA% ^
  --camera_model %CAMERA_MODEL% ^
  >>"!LOGFILE!" 2>&1
set "EXITCODE=!ERRORLEVEL!"

call :GET_EPOCH SCENE_END
set /a ELAPSED_SEC=SCENE_END-SCENE_START
for /f "delims=" %%A in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyy-MM-dd HH:mm:ss')"') do set "END_ISO=%%A"
call :FORMAT_SEC !ELAPSED_SEC! ELAPSED_TEXT

REM Search recursively because COLMAP versions may use dense, dense\0, etc.
for /f "delims=" %%N in ('powershell -NoProfile -Command "$p='!WORKDIR!'; if(Test-Path -LiteralPath $p){ @(Get-ChildItem -LiteralPath $p -Directory -Recurse -ErrorAction SilentlyContinue ^| Where-Object { (Test-Path -LiteralPath (Join-Path $_.FullName 'cameras.bin')) -and (Test-Path -LiteralPath (Join-Path $_.FullName 'images.bin')) -and (Test-Path -LiteralPath (Join-Path $_.FullName 'points3D.bin')) }).Count } else {0}"') do set "SPARSE_COUNT=%%N"
for /f "delims=" %%N in ('powershell -NoProfile -Command "$p='!WORKDIR!'; if(Test-Path -LiteralPath $p){ @(Get-ChildItem -LiteralPath $p -File -Recurse -Filter 'fused.ply' -ErrorAction SilentlyContinue).Count } else {0}"') do set "FUSED_COUNT=%%N"

if "!EXITCODE!"=="0" (
  if !FUSED_COUNT! GTR 0 (
    set "STATUS=OK"
    >"!COMPLETE_MARKER!" echo completed !END_ISO! elapsed_sec=!ELAPSED_SEC! sparse_models=!SPARSE_COUNT! fused_ply=!FUSED_COUNT!
    set /a RESULT_OK=1
  ) else (
    set "STATUS=FAILED_NO_FUSED_PLY"
    set /a RESULT_OK=0
  )
) else (
  set "STATUS=FAILED_EXIT_CODE"
  set /a RESULT_OK=0
)

(
  echo scene_id,status,image_count,quality,start_time,end_time,elapsed_sec,exit_code,sparse_model_count,fused_ply_count,workspace,log_file
  echo !SCENE_ID!,!STATUS!,!IMAGE_COUNT!,%QUALITY%,"!START_ISO!","!END_ISO!",!ELAPSED_SEC!,!EXITCODE!,!SPARSE_COUNT!,!FUSED_COUNT!,"!WORKDIR!","!LOGFILE!"
)>"!SCENE_CSV!"

echo !SCENE_ID!,!STATUS!,!IMAGE_COUNT!,%QUALITY%,"!START_ISO!","!END_ISO!",!ELAPSED_SEC!,!EXITCODE!,!SPARSE_COUNT!,!FUSED_COUNT!,"!WORKDIR!","!LOGFILE!">>"%SUMMARY_CSV%"

echo [automatic_reconstructor] End !END_ISO! - !ELAPSED_TEXT! ^(!ELAPSED_SEC! sec^) exit=!EXITCODE!
echo [output] sparse model folders=!SPARSE_COUNT!, fused.ply files=!FUSED_COUNT!

if !RESULT_OK! EQU 1 (
  echo [DONE][!SCENE_ID!] Output: "!WORKDIR!"
  endlocal & set /a OK_COUNT+=1
  exit /b 0
) else (
  echo [FAIL][!SCENE_ID!] See log: "!LOGFILE!"
  endlocal & set /a FAIL_COUNT+=1
  exit /b 1
)

:GET_EPOCH
for /f "delims=" %%A in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set "%~1=%%A"
exit /b 0

:FORMAT_SEC
setlocal EnableDelayedExpansion
set /a _SEC=%~1
set /a _H=_SEC/3600
set /a _M=(_SEC%%3600)/60
set /a _S=_SEC%%60
if !_H! GTR 0 (
  set "_TXT=!_H!h !_M!m !_S!s"
) else if !_M! GTR 0 (
  set "_TXT=!_M!m !_S!s"
) else (
  set "_TXT=!_S!s"
)
endlocal & set "%~2=%_TXT%"
exit /b 0

:USAGE
echo Usage: %~nx0 IDX_START IDX_END [resume^|force]
echo Example: %~nx0 51 60
echo Example: %~nx0 51 60 force
exit /b 1

:BAD_RANGE
echo [FATAL] IDX_START and IDX_END must be integers and IDX_START must be ^<= IDX_END.
exit /b 1
