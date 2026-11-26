@echo off
REM Records the golden hashes (layer results, finished height, export files) of the frozen projects. Run it on UNTOUCHED code, once, before a restructuring step.
REM   golden_record.bat            native resolution
REM   golden_record.bat 4033       also at 4033 (slow; run at the end of a phase)
cd /d "%~dp0"
if "%~1"=="" (call run_py.bat scripts\golden.py record) else (call run_py.bat scripts\golden.py record --resolution %~1)
