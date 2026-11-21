@echo off
setlocal
cd /d "%~dp0.."
title QIN - Local memory inference
py -3.11 -m qin.server --port 8261 --device cuda --host-budget-gib 24 --gpu-budget-gib 6 --pinned-host-gib 12 --host-transfer-mode staged_async --kernel-variant legacy --open-browser
if errorlevel 1 (
  echo.
  echo QIN could not start. The error is shown above.
  pause
)
endlocal
