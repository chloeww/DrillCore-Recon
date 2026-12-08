@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================
REM  run_colmap_sfm_plus_undistort_range_timed_v2.bat
REM
REM  Usage:
REM    run_colmap_sfm_plus_undistort_range_timed_v2.bat IDX_START IDX_END
REM
REM  Example:
REM    run_colmap_sfm_plus_undistort_range_timed_v2.bat 51 60
REM
REM  The range is inclusive: 51, 52, ..., 60.
REM
REM  Expected input layout:
REM    IMAGES_PARENT\51\<images>
REM    IMAGES_PARENT\52\<images>
REM    ...
REM
REM  COLMAP processing order is intentionally kept the same as
REM  the uploaded script:
REM    1) feature_extractor
REM    2) exhaustive_matcher
REM    3) mapper
REM    4) export every original sparse model to TXT
REM    5) select the model with the most registered images
REM    6) image_undistorter
REM    7) export the undistorted sparse model to TXT
REM
REM  Per-scene outputs:
REM    WORKSPACES_PARENT\<ID>\db.db
REM    WORKSPACES_PARENT\<ID>\sparse\<model_id>\
REM    WORKSPACES_PARENT\<ID>\sparse\<model_id>_txt\
REM    WORKSPACES_PARENT\<ID>\mvs\images\
REM    WORKSPACES_PARENT\<ID>\mvs\sparse\
REM    WORKSPACES_PARENT\<ID>\mvs\sparse_txt\
REM    WORKSPACES_PARENT\<ID>\timing_summary.csv
REM
REM  Batch outputs:
REM    batch_summary_<start>_<end>_<timestamp>.log
REM    batch_timing_<start>_<end>_<timestamp>.csv
REM ============================================================

REM ====== Your environment ======
if not defined COLMAP_EXE (echo Set COLMAP_EXE to the absolute executable path. & exit /b 2)
if not defined IMAGES_PARENT (echo Set IMAGES_PARENT to an absolute directory. & exit /b 2)
if not defined WORKSPACES_PARENT (echo Set WORKSPACES_PARENT to an absolute directory. & exit /b 2)

REM ====== Inclusive scene-ID range ======
set "START_ID=%~1"
set "END_ID=%~2"

if not defined START_ID (
  echo [FATAL] Missing IDX_START. Example: %~nx0 51 60
  exit /b 2
)
if not defined END_ID (
  echo [FATAL] Missing IDX_END. Example: %~nx0 51 60
  exit /b 2
)

REM Strict non-negative integer validation.
echo(%START_ID%| findstr /r /x "[0-9][0-9]*" >nul || (
  echo [FATAL] IDX_START must be a non-negative integer: "%START_ID%"
  exit /b 2
)
echo(%END_ID%| findstr /r /x "[0-9][0-9]*" >nul || (
  echo [FATAL] IDX_END must be a non-negative integer: "%END_ID%"
  exit /b 2
)

if %START_ID% GTR %END_ID% (
  echo [FATAL] IDX_START must be less than or equal to IDX_END.
  exit /b 2
)

REM ====== Global checks ======
if not exist "%COLMAP_EXE%" (
  echo [FATAL] COLMAP_EXE not found: "%COLMAP_EXE%"
  exit /b 3
)
if not exist "%IMAGES_PARENT%" (
  echo [FATAL] IMAGES_PARENT not found: "%IMAGES_PARENT%"
  exit /b 4
)
if not exist "%WORKSPACES_PARENT%" (
  echo [WARN] Creating WORKSPACES_PARENT: "%WORKSPACES_PARENT%"
  mkdir "%WORKSPACES_PARENT%" || (
    echo [FATAL] Failed to create WORKSPACES_PARENT.
    exit /b 5
  )
)

REM ====== Batch log and timer ======
call :get_timestamp BATCH_TS
call :get_epoch BATCH_START_EPOCH

set "BATCH_LOG=%WORKSPACES_PARENT%\batch_summary_%START_ID%_%END_ID%_%BATCH_TS%.log"
set "BATCH_CSV=%WORKSPACES_PARENT%\batch_timing_%START_ID%_%END_ID%_%BATCH_TS%.csv"

set /a SUCCESS_COUNT=0
set /a SKIP_COUNT=0
set /a FAIL_COUNT=0
set "SUCCESS_IDS="
set "SKIP_IDS="
set "FAIL_IDS="

echo ============================================================ > "%BATCH_LOG%"
echo Batch started: %DATE% %TIME% >> "%BATCH_LOG%"
echo Inclusive range: %START_ID% to %END_ID% >> "%BATCH_LOG%"
echo COLMAP_EXE: %COLMAP_EXE% >> "%BATCH_LOG%"
echo IMAGES_PARENT: %IMAGES_PARENT% >> "%BATCH_LOG%"
echo WORKSPACES_PARENT: %WORKSPACES_PARENT% >> "%BATCH_LOG%"
echo ============================================================ >> "%BATCH_LOG%"

echo scene_id,status,failed_stage,image_count,registered_images,feature_sec,matching_sec,mapper_sec,export_original_txt_sec,undistort_sec,export_undistorted_txt_sec,total_sec,log_file > "%BATCH_CSV%"

echo [INFO] Inclusive scene range: %START_ID% to %END_ID%
echo [INFO] Batch log: "%BATCH_LOG%"
echo [INFO] Timing CSV: "%BATCH_CSV%"
echo.

for /l %%I in (%START_ID%,1,%END_ID%) do (
  echo ------------------------------------------------------------
  echo [INFO] Running scene ID %%I
  echo ------------------------------------------------------------
  echo. >> "%BATCH_LOG%"
  echo ------------------------------------------------------------ >> "%BATCH_LOG%"
  echo [INFO] Running scene ID %%I at !DATE! !TIME! >> "%BATCH_LOG%"
  echo ------------------------------------------------------------ >> "%BATCH_LOG%"

  call :run_one %%I
  set "RC=!ERRORLEVEL!"

  if "!RC!"=="0" (
    set /a SUCCESS_COUNT+=1
    if defined SUCCESS_IDS (set "SUCCESS_IDS=!SUCCESS_IDS!,%%I") else set "SUCCESS_IDS=%%I"
    echo [OK] Scene %%I completed successfully. >> "%BATCH_LOG%"
  ) else if "!RC!"=="10" (
    set /a SKIP_COUNT+=1
    if defined SKIP_IDS (set "SKIP_IDS=!SKIP_IDS!,%%I") else set "SKIP_IDS=%%I"
    echo [SKIP] Scene %%I skipped: !LAST_FAILED_STAGE!. >> "%BATCH_LOG%"
  ) else (
    set /a FAIL_COUNT+=1
    if defined FAIL_IDS (set "FAIL_IDS=!FAIL_IDS!,%%I") else set "FAIL_IDS=%%I"
    echo [ERROR] Scene %%I failed with exit code !RC! at stage !LAST_FAILED_STAGE!. >> "%BATCH_LOG%"
  )

  >> "%BATCH_CSV%" echo !LAST_ID!,!LAST_STATUS!,!LAST_FAILED_STAGE!,!LAST_IMAGE_COUNT!,!LAST_REGISTERED_IMAGES!,!LAST_FEATURE_SEC!,!LAST_MATCHING_SEC!,!LAST_MAPPER_SEC!,!LAST_EXPORT_ORIGINAL_SEC!,!LAST_UNDISTORT_SEC!,!LAST_EXPORT_UNDISTORTED_SEC!,!LAST_TOTAL_SEC!,"!LAST_LOGFILE!"
)

call :get_epoch BATCH_END_EPOCH
set /a BATCH_ELAPSED=BATCH_END_EPOCH-BATCH_START_EPOCH
call :format_seconds %BATCH_ELAPSED%
set "BATCH_ELAPSED_FMT=%FMT_TIME%"

echo. >> "%BATCH_LOG%"
echo ============================================================ >> "%BATCH_LOG%"
echo Batch finished: %DATE% %TIME% >> "%BATCH_LOG%"
echo Success count: %SUCCESS_COUNT% >> "%BATCH_LOG%"
echo Skip count   : %SKIP_COUNT% >> "%BATCH_LOG%"
echo Fail count   : %FAIL_COUNT% >> "%BATCH_LOG%"
echo Success IDs  : %SUCCESS_IDS% >> "%BATCH_LOG%"
echo Skip IDs     : %SKIP_IDS% >> "%BATCH_LOG%"
echo Fail IDs     : %FAIL_IDS% >> "%BATCH_LOG%"
echo Total elapsed: %BATCH_ELAPSED_FMT% ^(%BATCH_ELAPSED% sec^) >> "%BATCH_LOG%"
echo Timing CSV   : %BATCH_CSV% >> "%BATCH_LOG%"
echo ============================================================ >> "%BATCH_LOG%"

echo.
echo ============================================================
echo Batch finished.
echo Success count: %SUCCESS_COUNT%
echo Skip count   : %SKIP_COUNT%
echo Fail count   : %FAIL_COUNT%
echo Success IDs  : %SUCCESS_IDS%
echo Skip IDs     : %SKIP_IDS%
echo Fail IDs     : %FAIL_IDS%
echo Total elapsed: %BATCH_ELAPSED_FMT%
echo Batch log    : "%BATCH_LOG%"
echo Timing CSV   : "%BATCH_CSV%"
echo ============================================================

if %FAIL_COUNT% GTR 0 (exit /b 1) else exit /b 0

REM ============================================================
REM Run one scene ID
REM ============================================================
:run_one
set "ID=%~1"

set "IMG_FOLDER=%IMAGES_PARENT%\%ID%"
set "WORKDIR=%WORKSPACES_PARENT%\%ID%"
set "DB=%WORKDIR%\db.db"
set "SPARSE=%WORKDIR%\sparse"

set "BEST_SPARSE="
set "BEST_SPARSE_TXT="
set /a BEST_REG_IMAGES=-1

set "MVS_DIR=%WORKDIR%\mvs"
set "MVS_IMAGES=%MVS_DIR%\images"
set "MVS_SPARSE=%MVS_DIR%\sparse"
set "MVS_SPARSE_TXT=%MVS_DIR%\sparse_txt"

REM Initialise stage timings and batch-return values.
set /a IMAGE_COUNT=0
set /a FEATURE_SEC=0
set /a MATCHING_SEC=0
set /a MAPPER_SEC=0
set /a EXPORT_ORIGINAL_SEC=0
set /a UNDISTORT_SEC=0
set /a EXPORT_UNDISTORTED_SEC=0
set /a ITEM_ELAPSED=0
set "FAILED_STAGE="
set "LOGFILE="

set "LAST_ID=%ID%"
set "LAST_STATUS=FAILED"
set "LAST_FAILED_STAGE=not_started"
set "LAST_IMAGE_COUNT=0"
set "LAST_REGISTERED_IMAGES=0"
set "LAST_FEATURE_SEC=0"
set "LAST_MATCHING_SEC=0"
set "LAST_MAPPER_SEC=0"
set "LAST_EXPORT_ORIGINAL_SEC=0"
set "LAST_UNDISTORT_SEC=0"
set "LAST_EXPORT_UNDISTORTED_SEC=0"
set "LAST_TOTAL_SEC=0"
set "LAST_LOGFILE="

if not exist "!IMG_FOLDER!" (
  echo [SKIP] Image folder not found: "!IMG_FOLDER!"
  >> "%BATCH_LOG%" echo [SKIP] Scene !ID!: image folder not found: "!IMG_FOLDER!"
  set "LAST_STATUS=SKIPPED"
  set "LAST_FAILED_STAGE=image_folder_missing"
  exit /b 10
)

REM Count supported image files directly inside the scene folder.
for /f %%C in ('powershell -NoProfile -Command "$p='!IMG_FOLDER!'; @(Get-ChildItem -LiteralPath $p -File ^| Where-Object { $_.Extension -match '^\.(jpg^|jpeg^|png^|tif^|tiff^|bmp)$' }).Count"') do set "IMAGE_COUNT=%%C"
set "LAST_IMAGE_COUNT=!IMAGE_COUNT!"

if !IMAGE_COUNT! LSS 2 (
  echo [SKIP] Scene !ID! has fewer than 2 supported image files: !IMAGE_COUNT!
  >> "%BATCH_LOG%" echo [SKIP] Scene !ID!: fewer than 2 supported image files: !IMAGE_COUNT!
  set "LAST_STATUS=SKIPPED"
  set "LAST_FAILED_STAGE=insufficient_images"
  exit /b 10
)

if not exist "!WORKDIR!" mkdir "!WORKDIR!" || (
  echo [FATAL] Failed to create WORKDIR: "!WORKDIR!"
  >> "%BATCH_LOG%" echo [FATAL] Scene !ID!: failed to create WORKDIR.
  set "LAST_FAILED_STAGE=create_workdir"
  exit /b 6
)

pushd "!WORKDIR!" >nul

call :get_timestamp TS
set "LOGFILE=!WORKDIR!\colmap_sfm_undistort_!ID!_!TS!.log"
set "SCENE_TIMING_CSV=!WORKDIR!\timing_summary.csv"
set "LAST_LOGFILE=!LOGFILE!"
call :get_epoch ITEM_START_EPOCH

echo Starting COLMAP SfM+Undistort for scene !ID! at !DATE! !TIME! > "!LOGFILE!"
echo Image folder: !IMG_FOLDER! >> "!LOGFILE!"
echo Image count: !IMAGE_COUNT! >> "!LOGFILE!"
echo [LOG] "!LOGFILE!"
>> "%BATCH_LOG%" echo [LOG] Scene !ID! logfile: "!LOGFILE!"

REM ============================================================
REM  1) Feature extraction
REM  COLMAP command and parameters are unchanged.
REM ============================================================
set "FAILED_STAGE=feature_extraction"
call :get_epoch STAGE_START
call :log_both "[Feature extraction] Start: !DATE! !TIME!"
"%COLMAP_EXE%" feature_extractor ^
  --database_path "!DB!" ^
  --image_path "!IMG_FOLDER!" ^
  --SiftExtraction.max_num_features 30000 ^
  --SiftExtraction.domain_size_pooling 1 >> "!LOGFILE!" 2>&1
if errorlevel 1 goto :scene_error
call :get_epoch STAGE_END
set /a FEATURE_SEC=STAGE_END-STAGE_START
set "LAST_FEATURE_SEC=!FEATURE_SEC!"
call :format_seconds !FEATURE_SEC!
call :log_both "[Feature extraction] Done in !FMT_TIME! (!FEATURE_SEC! sec)"

REM ============================================================
REM  2) Matching
REM  COLMAP command and parameters are unchanged.
REM ============================================================
set "FAILED_STAGE=matching"
call :get_epoch STAGE_START
call :log_both "[Matching] Start: !DATE! !TIME!"
"%COLMAP_EXE%" exhaustive_matcher ^
  --database_path "!DB!" ^
  --SiftMatching.max_num_matches 40000 ^
  --SiftMatching.guided_matching 1 >> "!LOGFILE!" 2>&1
if errorlevel 1 goto :scene_error
call :get_epoch STAGE_END
set /a MATCHING_SEC=STAGE_END-STAGE_START
set "LAST_MATCHING_SEC=!MATCHING_SEC!"
call :format_seconds !MATCHING_SEC!
call :log_both "[Matching] Done in !FMT_TIME! (!MATCHING_SEC! sec)"

REM ============================================================
REM  3) Mapper / SfM
REM  COLMAP command and parameters are unchanged.
REM ============================================================
set "FAILED_STAGE=mapper"
call :get_epoch STAGE_START
call :log_both "[Mapper] Start: !DATE! !TIME!"
if not exist "!SPARSE!" mkdir "!SPARSE!"
"%COLMAP_EXE%" mapper ^
  --database_path "!DB!" ^
  --image_path "!IMG_FOLDER!" ^
  --output_path "!SPARSE!" ^
  --Mapper.init_min_tri_angle 4 ^
  --Mapper.filter_min_tri_angle 2 >> "!LOGFILE!" 2>&1
if errorlevel 1 goto :scene_error
call :get_epoch STAGE_END
set /a MAPPER_SEC=STAGE_END-STAGE_START
set "LAST_MAPPER_SEC=!MAPPER_SEC!"
call :format_seconds !MAPPER_SEC!
call :log_both "[Mapper] Done in !FMT_TIME! (!MAPPER_SEC! sec)"

if not exist "!SPARSE!" (
  echo [FATAL] Expected SfM output folder missing: "!SPARSE!" >> "!LOGFILE!"
  goto :scene_error
)

REM ============================================================
REM  3b) Export ORIGINAL sparse models to TXT and select the model
REM      with the most registered images.
REM  model_converter process is unchanged.
REM ============================================================
set "FAILED_STAGE=export_original_models_to_txt"
call :get_epoch STAGE_START
call :log_both "[Export original models to TXT] Start: !DATE! !TIME!"

for /d %%S in ("!SPARSE!\*") do (
  set "CUR_SPARSE=%%~fS"
  set "CUR_NAME=%%~nxS"

  REM Ignore TXT export directories left by a previous run.
  if /i not "!CUR_NAME:~-4!"=="_txt" (
    if exist "!CUR_SPARSE!\cameras.bin" (
      set "CUR_SPARSE_TXT=!CUR_SPARSE!_txt"
      echo [Export] Model: "!CUR_SPARSE!" to "!CUR_SPARSE_TXT!" >> "!LOGFILE!"
      if not exist "!CUR_SPARSE_TXT!" mkdir "!CUR_SPARSE_TXT!"

      "%COLMAP_EXE%" model_converter ^
        --input_path "!CUR_SPARSE!" ^
        --output_path "!CUR_SPARSE_TXT!" ^
        --output_type TXT >> "!LOGFILE!" 2>&1
      if errorlevel 1 goto :scene_error

      set "CUR_REG_IMAGES=0"
      for /f %%C in ('powershell -NoProfile -Command "$p='!CUR_SPARSE_TXT!\images.txt'; if (Test-Path -LiteralPath $p) { $n=((Get-Content -LiteralPath $p ^| Where-Object { $_ -notmatch '^\s*#' -and $_.Trim() -ne '' }).Count / 2); [int]$n } else { 0 }"') do set "CUR_REG_IMAGES=%%C"

      echo [Model stats] "!CUR_SPARSE!" registered_images=!CUR_REG_IMAGES! >> "!LOGFILE!"

      if !CUR_REG_IMAGES! GTR !BEST_REG_IMAGES! (
        set /a BEST_REG_IMAGES=!CUR_REG_IMAGES!
        set "BEST_SPARSE=!CUR_SPARSE!"
        set "BEST_SPARSE_TXT=!CUR_SPARSE_TXT!"
      )
    )
  )
)

if not defined BEST_SPARSE (
  echo [FATAL] No valid sparse BIN model found under "!SPARSE!" >> "!LOGFILE!"
  goto :scene_error
)

call :get_epoch STAGE_END
set /a EXPORT_ORIGINAL_SEC=STAGE_END-STAGE_START
set "LAST_EXPORT_ORIGINAL_SEC=!EXPORT_ORIGINAL_SEC!"
set "LAST_REGISTERED_IMAGES=!BEST_REG_IMAGES!"
call :format_seconds !EXPORT_ORIGINAL_SEC!
call :log_both "[Export original models to TXT] Done in !FMT_TIME! (!EXPORT_ORIGINAL_SEC! sec)"
echo [Best model] "!BEST_SPARSE!" with !BEST_REG_IMAGES! registered images >> "!LOGFILE!"

REM ============================================================
REM  4) Image undistorter
REM  COLMAP command and parameters are unchanged.
REM ============================================================
set "FAILED_STAGE=image_undistorter"
call :get_epoch STAGE_START
call :log_both "[Image undistorter] Start: !DATE! !TIME!"
if not exist "!MVS_DIR!" mkdir "!MVS_DIR!"
"%COLMAP_EXE%" image_undistorter ^
  --image_path "!IMG_FOLDER!" ^
  --input_path "!BEST_SPARSE!" ^
  --output_path "!MVS_DIR!" ^
  --output_type COLMAP ^
  --max_image_size 4000 >> "!LOGFILE!" 2>&1
if errorlevel 1 goto :scene_error
call :get_epoch STAGE_END
set /a UNDISTORT_SEC=STAGE_END-STAGE_START
set "LAST_UNDISTORT_SEC=!UNDISTORT_SEC!"
call :format_seconds !UNDISTORT_SEC!
call :log_both "[Image undistorter] Done in !FMT_TIME! (!UNDISTORT_SEC! sec)"

REM ============================================================
REM  4b) Export UNDISTORTED sparse model to TXT
REM  model_converter process is unchanged.
REM ============================================================
set "FAILED_STAGE=export_undistorted_model_to_txt"
call :get_epoch STAGE_START
call :log_both "[Export undistorted model to TXT] Start: !DATE! !TIME!"

set "MVS_MODEL=!MVS_SPARSE!"
if exist "!MVS_SPARSE!\0" set "MVS_MODEL=!MVS_SPARSE!\0"

if not exist "!MVS_MODEL!" (
  echo [FATAL] Undistorted sparse model not found: "!MVS_MODEL!" >> "!LOGFILE!"
  goto :scene_error
)

if not exist "!MVS_SPARSE_TXT!" mkdir "!MVS_SPARSE_TXT!"

"%COLMAP_EXE%" model_converter ^
  --input_path "!MVS_MODEL!" ^
  --output_path "!MVS_SPARSE_TXT!" ^
  --output_type TXT >> "!LOGFILE!" 2>&1
if errorlevel 1 goto :scene_error

call :get_epoch STAGE_END
set /a EXPORT_UNDISTORTED_SEC=STAGE_END-STAGE_START
set "LAST_EXPORT_UNDISTORTED_SEC=!EXPORT_UNDISTORTED_SEC!"
call :format_seconds !EXPORT_UNDISTORTED_SEC!
call :log_both "[Export undistorted model to TXT] Done in !FMT_TIME! (!EXPORT_UNDISTORTED_SEC! sec)"

call :get_epoch ITEM_END_EPOCH
set /a ITEM_ELAPSED=ITEM_END_EPOCH-ITEM_START_EPOCH
set "LAST_TOTAL_SEC=!ITEM_ELAPSED!"
call :format_seconds !ITEM_ELAPSED!
set "ITEM_ELAPSED_FMT=!FMT_TIME!"

set "FAILED_STAGE="
set "LAST_STATUS=OK"
set "LAST_FAILED_STAGE="
call :log_both "[DONE] Scene !ID! completed in !ITEM_ELAPSED_FMT! (!ITEM_ELAPSED! sec)"
echo [OK] Best original sparse model: "!BEST_SPARSE!"
echo [OK] Original sparse TXT: "!BEST_SPARSE_TXT!"
echo [OK] Undistorted images: "!MVS_IMAGES!"
echo [OK] Undistorted sparse TXT: "!MVS_SPARSE_TXT!"

REM Per-scene timing summary.
echo scene_id,status,image_count,registered_images,feature_sec,matching_sec,mapper_sec,export_original_txt_sec,undistort_sec,export_undistorted_txt_sec,total_sec,log_file > "!SCENE_TIMING_CSV!"
echo !ID!,OK,!IMAGE_COUNT!,!BEST_REG_IMAGES!,!FEATURE_SEC!,!MATCHING_SEC!,!MAPPER_SEC!,!EXPORT_ORIGINAL_SEC!,!UNDISTORT_SEC!,!EXPORT_UNDISTORTED_SEC!,!ITEM_ELAPSED!,"!LOGFILE!" >> "!SCENE_TIMING_CSV!"

>> "%BATCH_LOG%" echo [OK] Scene !ID! elapsed: !ITEM_ELAPSED_FMT! ^(!ITEM_ELAPSED! sec^), registered_images=!BEST_REG_IMAGES!

popd >nul
exit /b 0

:scene_error
set "RC=!ERRORLEVEL!"
if "!RC!"=="0" set "RC=1"
call :get_epoch ITEM_END_EPOCH
set /a ITEM_ELAPSED=ITEM_END_EPOCH-ITEM_START_EPOCH
set "LAST_TOTAL_SEC=!ITEM_ELAPSED!"
set "LAST_STATUS=FAILED"
set "LAST_FAILED_STAGE=!FAILED_STAGE!"
set "LAST_REGISTERED_IMAGES=!BEST_REG_IMAGES!"
call :format_seconds !ITEM_ELAPSED!
set "ITEM_ELAPSED_FMT=!FMT_TIME!"

call :log_both "[ERROR] Scene !ID! failed at stage !FAILED_STAGE! after !ITEM_ELAPSED_FMT! (!ITEM_ELAPSED! sec)."
echo [ERROR] Check log: "!LOGFILE!"
>> "%BATCH_LOG%" echo [ERROR] Scene !ID! failed at !FAILED_STAGE! after !ITEM_ELAPSED_FMT! ^(!ITEM_ELAPSED! sec^) - log: "!LOGFILE!"

popd >nul
exit /b !RC!

REM ============================================================
REM Helpers
REM ============================================================
:get_timestamp
setlocal
for /f "usebackq delims=" %%t in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"`) do set "_TS=%%t"
endlocal & set "%~1=%_TS%"
exit /b 0

:get_epoch
setlocal
for /f %%s in ('powershell -NoProfile -Command "[int][double]::Parse((Get-Date -UFormat %%s))"') do set "_EPOCH=%%s"
endlocal & set "%~1=%_EPOCH%"
exit /b 0

:format_seconds
setlocal
set /a _sec=%~1
set /a _hh=_sec/3600
set /a _mm=(_sec%%3600)/60
set /a _ss=_sec%%60
if %_hh% LSS 10 set "_hh=0%_hh%"
if %_mm% LSS 10 set "_mm=0%_mm%"
if %_ss% LSS 10 set "_ss=0%_ss%"
endlocal & set "FMT_TIME=%_hh%:%_mm%:%_ss%"
exit /b 0

:log_both
setlocal
set "_MSG=%~1"
echo %_MSG%
echo %_MSG% >> "%LOGFILE%"
endlocal
exit /b 0
