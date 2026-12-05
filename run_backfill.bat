@echo off
chcp 65001 > nul
title Pyramide backfill
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d C:\Users\K\Desktop\trading
python backfill_gap.py > backfill_console.txt 2>&1
