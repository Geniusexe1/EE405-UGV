@echo off
cd /d "%~dp0"
rem Starts the panel server (no console window); it opens http://localhost:8800 in the browser by itself.
start "" pyw -3 server.py %*
