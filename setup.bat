@echo off
REM One-time setup for someone who has Python 3.10 or newer: makes a private environment (.venv) here, installs the packages into it,
REM writes mcp_config.json for an AI agent, and makes your data folder (Documents\RidgeLifter). Safe to run again.
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PY="
set "PYARGS="
if defined RIDGELIFTER_PYTHON call :try "%RIDGELIFTER_PYTHON%"
REM the versions the pinned packages are tested on come first (3.13, 3.12, 3.11), then whatever else is 3.10 or newer
for %%V in (3.13 3.12 3.11) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>nul
        if not errorlevel 1 (
            set "PY=py"
            set "PYARGS=-%%V"
        )
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "PY=py"
        set "PYARGS=-3"
    )
)
call :try "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
call :try "%USERPROFILE%\miniconda3\python.exe"
call :try "%USERPROFILE%\anaconda3\python.exe"
if not defined PY goto :nopython

echo Using Python: %PY% %PYARGS%
if not exist ".venv\Scripts\python.exe" (
    echo Making the private environment in .venv ...
    "%PY%" %PYARGS% -m venv .venv
    if errorlevel 1 goto :fail
)
set "VPY=%CD%\.venv\Scripts\python.exe"

set "REQFILE=requirements.txt"
if exist requirements.lock set "REQFILE=requirements.lock"
echo Installing the packages from !REQFILE! ...
"%VPY%" -m pip install --upgrade pip >nul 2>nul
"%VPY%" -m pip install -r !REQFILE!
if errorlevel 1 goto :fail
"%VPY%" scripts\check_requirements.py
if errorlevel 1 goto :fail

"%VPY%" scripts\write_mcp_config.py
"%VPY%" -c "from ridgelifter.paths import data_root, ensure_data_folder; print('Your data folder (projects, references, out):', ensure_data_folder(data_root()))"

echo.
echo Setup is done. Double-click RidgeLifter.bat to start the editor.
echo To use it with an AI agent, see the README ("Using it with an AI agent"): the block to paste is in mcp_config.json.
pause
exit /b 0

:nopython
echo Could not find Python 3.10 or newer. Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then run setup.bat again.
pause
exit /b 1

:fail
echo.
echo Setup stopped because of an error. See the messages above.
pause
exit /b 1

REM :try <path-to-python.exe> -- sets PY if PY is unset and the path is a working Python 3.10+.
:try
if defined PY goto :eof
if not exist "%~1" goto :eof
"%~1" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
goto :eof
