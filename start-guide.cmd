@echo off
setlocal
cd /d "%~dp0"
python -X utf8 src\play.py --mode guide
pause
