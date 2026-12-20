@echo off
title PlacementIQ - Local Server
cd /d "%~dp0"

echo Starting PlacementIQ server at http://127.0.0.1:8000 ...
echo Press Ctrl+C in this window to stop the server.
echo.

start "" "http://127.0.0.1:8000"
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload

pause
