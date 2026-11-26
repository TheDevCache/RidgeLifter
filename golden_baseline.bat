@echo off
REM One-off: records the golden hashes from the code as it was BEFORE v6.2 (copy in ..\RidgeLifter_baseline), runs the 4 tests that failed in check_step on that old code,
REM copies the hashes into this project, then checks the current code against them. Takes a few minutes; each stage prints what it is doing.
setlocal
cd /d "%~dp0"
set NO_PAUSE=1
if not exist "..\RidgeLifter_baseline\scripts\golden.py" (echo The baseline folder is missing. & pause & exit /b 1)
echo === 1 of 4: record golden hashes on the OLD code ===
pushd "..\RidgeLifter_baseline"
call run_py.bat scripts\golden.py record
echo === 2 of 4: the 4 failing tests on the OLD code ===
call run_py.bat -m pytest -q -p no:cacheprovider tests/test_gui_live.py::test_user_edit_is_written_back_after_debounce_and_logged_as_user tests/test_v3_p1.py::test_every_tool_is_documented_typed_and_edit_tools_take_a_reason tests/test_v3_p4.py::test_person_markup_agent_reads_acts_and_closes tests/test_v4_v4.py::test_refresh_overlay_asks_first_when_markup_was_drawn_on_the_old_basis > "%~dp0out\baseline_4_tests.txt" 2>&1
type "%~dp0out\baseline_4_tests.txt"
popd
echo === 3 of 4: copy the hashes here ===
copy /y "..\RidgeLifter_baseline\tests\golden\hashes.json" "tests\golden\hashes.json"
echo === 4 of 4: check the CURRENT code against them ===
call "%~dp0run_py.bat" scripts\golden.py check
echo.
echo Done. Results: out\golden_check.txt and out\baseline_4_tests.txt
pause
