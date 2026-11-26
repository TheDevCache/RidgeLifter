@echo off
REM Rewrites tests\golden\tools.json and editor\src\api_tools.ts after an INTENDED change to the tools (commit both with the change and say why).
cd /d "%~dp0"
call run_py.bat scripts\tool_surface.py --update
call run_py.bat scripts\make_api_types.py
