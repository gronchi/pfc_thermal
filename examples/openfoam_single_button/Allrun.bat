@echo off
pushd "%~dp0\..\.."
python examples\openfoam_single_button\run.py --run --compare %*
set "button_exit_code=%ERRORLEVEL%"
popd
exit /b %button_exit_code%
