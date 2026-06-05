@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "PROJECT_ROOT=%%~fI"

echo ============================================================
echo Batch Extract Only Tooth
echo ============================================================
echo OBJ directory : %PROJECT_ROOT%\AlignedMeshes
echo JSON directory: %PROJECT_ROOT%\ResultJson
echo STL output    : %PROJECT_ROOT%\Only Tooth
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    exit /b 1
)

python "%SCRIPT_DIR%extract_only_tooth.py" ^
    --mesh-dir "%PROJECT_ROOT%\AlignedMeshes" ^
    --json-dir "%PROJECT_ROOT%\ResultJson" ^
    --output-dir "%PROJECT_ROOT%\Only Tooth" ^
    %*

set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%EXIT_CODE%"=="0" (
    echo Batch extraction completed successfully.
) else (
    echo Batch extraction finished with errors. Exit code: %EXIT_CODE%
)

exit /b %EXIT_CODE%
