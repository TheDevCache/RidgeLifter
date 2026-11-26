@echo off
REM Builds the golden-output fixture project (a small deterministic island that uses every layer type) into tests\golden\projects, in the current file format.
REM Run it once, then golden_record.bat to store its hashes. Needed after any change to the file format.
call run_py.bat scripts\make_golden_fixture.py %*
