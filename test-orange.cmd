@echo off
setlocal
cd /d "%~dp0"
python -X utf8 src\play.py --mode vision --index 0 --color orange --fps 30
pause
