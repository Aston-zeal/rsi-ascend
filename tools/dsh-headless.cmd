@echo off
setlocal
set ELECTRON_RUN_AS_NODE=1
if not defined DSH_INSTALL_DIR set DSH_INSTALL_DIR=D:\Program Files\dsh\resources\app.asar\dsh\node_modules\@deepseek-ai\dsh
"D:\Program Files\dsh\DeepSeek Harness.exe" "D:\RSI\tools\dsh-headless.cjs" %*
exit /b %ERRORLEVEL%
