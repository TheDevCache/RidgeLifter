@echo off
REM Runs the RidgeLifter test suite (see the modes below).
REM Finds Python the same way RidgeLifter.bat does, and stays open at the end so the result stays on screen.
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
"%PY%" %PYARGS% -m pytest --version >nul 2>nul
if errorlevel 1 (
    echo pytest is missing: run   "%PY%" %PYARGS% -m pip install pytest   and try again.
    if not defined NO_PAUSE pause
    exit /b 1
)
REM The full output is also written to out\last_test_run.txt so it can be read without copying it out of this window.
REM   run_tests.bat fast      everything except the slow tests and the browser (editor) tests; the one to run after a change
REM   run_tests.bat full      everything
REM   run_tests.bat browser   only the editor tests (needs Chromium and a built editor)
REM   run_tests.bat <path>    pytest on that path or those arguments, e.g.  run_tests.bat tests\layers\test_network.py
if not exist out mkdir out
if /i "%~1"=="fast" goto :fast
if /i "%~1"=="browser" goto :browser
if "%~1"=="" goto :full
if /i "%~1"=="full" goto :full
"%PY%" %PYARGS% -m pytest -q --tb=short --durations=15 %* > out\last_test_run.txt 2>&1
set "RC=%ERRORLEVEL%"
goto :done
:fast
"%PY%" %PYARGS% -m pytest -q --tb=short --durations=15 -m "not slow" --ignore=tests\editor tests > out\last_test_run.txt 2>&1
set "RC=%ERRORLEVEL%"
goto :done
:browser
"%PY%" %PYARGS% -m pytest -q --tb=short --durations=15 tests\editor > out\last_test_run.txt 2>&1
set "RC=%ERRORLEVEL%"
goto :done
:full
"%PY%" %PYARGS% -m pytest -q --tb=short tests > out\last_test_run.txt 2>&1
set "RC=%ERRORLEVEL%"
:done
type out\last_test_run.txt
echo.
echo Finished with exit code %RC%.
if not defined NO_PAUSE pause
exit /b %RC%
