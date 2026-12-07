@echo off
python "%~dp0..\_shared\openfoam_benchmark.py" openfoam_radiation_benchmark
exit /b %errorlevel%
