@echo off
REM Copies a project into tests\golden\projects as its frozen copy (default: a project of yours, projects\my_map.rl.json), after checking it holds no personal information.
cd /d "%~dp0"
set "P=%~1"
if "%P%"=="" set "P=projects\my_map.rl.json"
call run_py.bat scripts\golden.py freeze "%P%"
