@echo off
REM Where does an export spend its time? Just run it: it profiles the newest project with v7 in its name (else the largest) in the data folder at 2049 and then 4033, and writes out\profile_export.txt.
cd /d "%~dp0"
call run_py.bat scripts\profile_export.py %*
