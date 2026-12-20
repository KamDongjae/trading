@echo off
cd /d "%~dp0"
set "GIT_TERMINAL_PROMPT=0"
echo [%date% %time%] start > git_pull_now_log.txt
if not exist "backups\20261220\." mkdir "backups\20261220"
copy /y "strategies\binance_v3_short.json" "backups\20261220\binance_v3_short.json" >> git_pull_now_log.txt 2>&1
copy /y "strategies\binance_v3_short_entry.py" "backups\20261220\binance_v3_short_entry.py" >> git_pull_now_log.txt 2>&1
echo --- fetch >> git_pull_now_log.txt
git fetch origin >> git_pull_now_log.txt 2>&1
echo fetch code %errorlevel% >> git_pull_now_log.txt
echo --- unstage >> git_pull_now_log.txt
git reset -q >> git_pull_now_log.txt 2>&1
echo reset code %errorlevel% >> git_pull_now_log.txt
echo --- checkout remote strategy >> git_pull_now_log.txt
git checkout origin/main -- strategies/binance_v3_short.json strategies/binance_v3_short_entry.py >> git_pull_now_log.txt 2>&1
echo checkout code %errorlevel% >> git_pull_now_log.txt
git reset -q -- strategies/binance_v3_short.json strategies/binance_v3_short_entry.py >> git_pull_now_log.txt 2>&1
echo --- pull >> git_pull_now_log.txt
git pull --no-rebase >> git_pull_now_log.txt 2>&1
echo pull code %errorlevel% >> git_pull_now_log.txt
echo --- after >> git_pull_now_log.txt
git status --short -uno >> git_pull_now_log.txt 2>&1
git log -5 --oneline >> git_pull_now_log.txt 2>&1
echo [%date% %time%] end >> git_pull_now_log.txt
