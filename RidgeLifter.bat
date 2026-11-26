@echo off
REM Starts the RidgeLifter v3 engine and editor (http://127.0.0.1:8765). Double-click, or run from a console
REM (extra arguments are passed through, e.g.  RidgeLifter.bat --project my_island).
setlocal EnableDelayedExpansion

REM Move to the folder this .bat lives in, regardless of where it was launched from.
cd /d "%~dp0"

set "PY="
set "PYARGS="
REM setup.bat makes a private environment here (.venv): use it when it exists.
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"

REM --- 1. Explicit override: environment variable, or a python_path.txt next to this file
REM        whose first line is the full path to python.exe.
if defined RIDGELIFTER_PYTHON call :try "%RIDGELIFTER_PYTHON%"
if not defined PY if exist "python_path.txt" (
    set /p CAND=<"python_path.txt"
    call :try "!CAND!"
)

REM --- 2. Python on PATH (a double-clicked .bat often does NOT see conda's Python).
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=python"
)

REM --- 3. The Windows py launcher.
if not defined PY (
    py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "PY=py"
        set "PYARGS=-3"
    )
)

REM --- 4. Common install locations (Miniconda/Anaconda, python.org installer).
call :try "%USERPROFILE%\miniconda3\python.exe"
call :try "%USERPROFILE%\anaconda3\python.exe"
call :try "%LOCALAPPDATA%\miniconda3\python.exe"
call :try "%LOCALAPPDATA%\anaconda3\python.exe"
call :try "%ProgramData%\miniconda3\python.exe"
call :try "%ProgramData%\anaconda3\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"

if not defined PY goto :nopython

echo Using Python: %PY% %PYARGS%

REM --- Check requirements.txt against THIS Python. The list lives only in requirements.txt,
REM     so this check can't fall out of date when a package is added.
"%PY%" %PYARGS% scripts\check_requirements.py
if errorlevel 1 goto :missingpkgs
goto :launch

:missingpkgs
echo.
set /p ANSWER=Install them now with pip? [Y/N]: 
if /i not "!ANSWER!"=="Y" (
    echo Skipped. Run this when ready:  "%PY%" %PYARGS% -m pip install -r requirements.txt
    pause
    exit /b 1
)
set "REQFILE=requirements.txt"
if exist requirements.lock set "REQFILE=requirements.lock"
echo Installing from !REQFILE!
"%PY%" %PYARGS% -m pip install -r !REQFILE!
if errorlevel 1 (
    echo.
    echo pip reported an error. See the messages above.
    pause
    exit /b 1
)
"%PY%" %PYARGS% scripts\check_requirements.py
if errorlevel 1 (
    echo.
    echo Still missing packages after pip. See the messages above.
    pause
    exit /b 1
)
echo.

:launch
echo Starting the RidgeLifter engine. Close this window or press Ctrl+C to stop it.
"%PY%" %PYARGS% ridgelifter.py %*
if errorlevel 1 (
    echo.
    echo RidgeLifter exited with an error. See the messages above.
    pause
)
exit /b %ERRORLEVEL%

:nopython
echo Could not find a usable Python 3.10 or newer.
echo.
echo Looked for: RIDGELIFTER_PYTHON, python_path.txt, python on PATH, the py launcher,
echo Miniconda/Anaconda under your user profile, and python.org installs.
echo.
echo To fix: find the Python you use for other projects ^(in a terminal where it works,
echo run:  where python^), then create a file named python_path.txt in this folder
echo containing just the full path to python.exe, e.g.
echo    C:\Users\YourName\miniconda3\python.exe
pause
exit /b 1

REM :try <path-to-python.exe> -- sets PY if PY is unset and the path is a working Python 3.10+.
:try
if defined PY goto :eof
if not exist "%~1" goto :eof
"%~1" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
goto :eof
