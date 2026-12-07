@echo off
python "%~dp0..\_shared\openfoam_benchmark.py" openfoam_dimes_holder
exit /b %errorlevel%
