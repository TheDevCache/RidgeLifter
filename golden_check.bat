@echo off
REM Compares the current code with the recorded golden hashes. After every restructuring step the answer must be: GOLDEN OK.
cd /d "%~dp0"
if "%~1"=="" (call run_py.bat scripts\golden.py check) else (call run_py.bat scripts\golden.py check --resolution %~1)
