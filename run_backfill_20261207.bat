@echo off
chcp 65001 > nul
title Pyramide backfill 12/07
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d C:\Users\K\Desktop\trading
python backfill_gap_20261207.py > backfill_console_20261207.txt 2>&1
