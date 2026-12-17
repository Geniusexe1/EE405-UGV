@echo off
rem Closes the panel on this laptop (the robot keeps running: nothing is sent to it).
curl -s -m 5 -X POST http://localhost:8800/local/quit >nul
if errorlevel 1 (echo The panel is not running.) else (echo Panel closed.)
timeout /t 2 >nul
