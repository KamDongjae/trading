@echo off
chcp 65001 > nul
title Binance V3 short sv2 squeeze compare
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d C:\Users\K\Desktop\trading
rem [2026-12-05] V3 short + sv2 overheat score + squeeze cut (binance_backtest17.py)
python binance_backtest17.py > reports\binance_backtest17_log.txt 2>&1
type reports\binance_backtest17_log.txt
echo.
echo DONE. you can close this window.
timeout /t 600 > nul
