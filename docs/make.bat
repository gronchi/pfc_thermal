@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined SPHINXBUILD set "SPHINXBUILD=python -m sphinx"
if not defined SPHINXOPTS set "SPHINXOPTS=-W"
set "target=%~1"
if not defined target set "target=help"
%SPHINXBUILD% -M %target% source build %SPHINXOPTS% %O%
set "status=%errorlevel%"
popd
exit /b %status%
