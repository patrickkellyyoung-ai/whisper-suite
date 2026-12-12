@echo off
setlocal
echo Starting Whisper ATLAS on http://127.0.0.1:11435 ...
start "Whisper ATLAS" /min cmd /c "python -m atlas serve --host 127.0.0.1 --port 11435"
timeout /t 2 /nobreak >nul
echo Starting Whisper APEX Studio on http://127.0.0.1:11436 ...
start "Whisper APEX" /min cmd /c "python -m apex serve --host 127.0.0.1 --port 11436"
timeout /t 2 /nobreak >nul
echo Opening Whisper APEX Studio window...
python -m apex window http://127.0.0.1:11436/
