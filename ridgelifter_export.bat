@echo off
REM Exports a project without the editor:  ridgelifter_export.bat my_island --res 4033 --out out\final --formats r16 --tile-size 1009
REM Same code as the editor's Export. See scripts\export_cli.py for the options.
cd /d "%~dp0"
call run_py.bat scripts\export_cli.py %*
