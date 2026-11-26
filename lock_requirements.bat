@echo off
REM Writes requirements.lock: the exact versions of the packages that work on this machine (pip freeze). RidgeLifter.bat installs from it when it exists.
cd /d "%~dp0"
call run_py.bat scripts\lock_requirements.py
