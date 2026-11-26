@echo off
REM Runs a Python script of this project with the same Python the other launchers find:   run_py.bat scripts\golden.py check
REM The script writes its own log under out\ . Stays open at the end unless NO_PAUSE is set.
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PY="
set "PYARGS="
REM setup.bat makes a private environment here (.venv): use it when it exists.
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if defined RIDGELIFTER_PYTHON set "PY=%RIDGELIFTER_PYTHON%"
if not defined PY if exist "python_path.txt" set /p PY=<"python_path.txt"
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    py -3 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        set "PY=py"
        set "PYARGS=-3"
    )
)
if not defined PY for %%P in ("%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%LOCALAPPDATA%\miniconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe") do if not defined PY if exist %%P set "PY=%%~P"
if not defined PY (
    echo No Python found. Set RIDGELIFTER_PYTHON or put the full path to python.exe in python_path.txt.
    if not defined NO_PAUSE pause
    exit /b 1
)
echo Using Python: %PY% %PYARGS%
"%PY%" %PYARGS% %*
set "RC=%ERRORLEVEL%"
echo.
echo Finished with exit code %RC%.
if not defined NO_PAUSE pause
exit /b %RC%
