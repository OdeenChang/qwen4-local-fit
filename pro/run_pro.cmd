@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
python "%SCRIPT_DIR%qwen4_pro.py" %*
exit /b %ERRORLEVEL%
