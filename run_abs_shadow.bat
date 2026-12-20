@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
:loop
python abs_shadow.py
echo 종료됨, 30초 뒤 다시 시작
timeout /t 30 >nul
goto loop
