@echo off
REM The routine at the end of every v6.2 restructuring step (5.3d section 2.4): structure + tool surface + personal-information scan + the fast tests, then the golden outputs.
REM The summary is written to out\check_step.txt. Needs: golden_record.bat has been run once on the untouched code.
setlocal
cd /d "%~dp0"
set NO_PAUSE=1
if not exist out mkdir out
echo === fast tests === > out\check_step.txt
call run_tests.bat fast
findstr /R /C:"passed" /C:"failed" /C:"error" out\last_test_run.txt >> out\check_step.txt
echo === golden outputs === >> out\check_step.txt
call run_py.bat scripts\golden.py check
call run_py.bat scripts\show_log.py golden_check.txt >> out\check_step.txt
echo.
echo ===== summary (also in out\check_step.txt) =====
type out\check_step.txt
pause
