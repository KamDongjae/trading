@echo off
setlocal
chcp 65001 > nul
cd /d "%~dp0" || exit /b 1
if not exist "results\." mkdir "results" || exit /b 1
rem Git이 작업 트리를 갱신하는 동안 추적 중인 파일을 로그로 열지 않는다.
set "push_log=results\git_push_log.txt"
set "GIT_TERMINAL_PROMPT=0"
set "GCM_INTERACTIVE=never"
set "LC_ALL=C"

echo [%date% %time%] auto push start >> "%push_log%"
call :sync >> "%push_log%" 2>&1
set "push_result=%errorlevel%"
echo [%date% %time%] push done (code %push_result%) >> "%push_log%"
exit /b %push_result%

:sync
git diff --cached --quiet
if errorlevel 2 exit /b %errorlevel%
if errorlevel 1 (
    echo Index already contains staged changes. Auto push stopped.
    exit /b 1
)
python -X utf8 "%~dp0auto_git_sync.py" || exit /b 1

rem 공유용 코드, 설정, 모의매매 리포트를 올린다. 기기 백업과 포지션 상태는 로컬에 보관한다.
set "push_paths=results\.auto-git-paths-%RANDOM%-%RANDOM%.nul"
git ls-files -z --modified --others --exclude-standard -- *.py *.txt *.md *.bat *.json restart_all.ps1 restart_if_changed.ps1 watch_trading_services.ps1 reports analysis ^
    ":(exclude).codex-attachments/" ":(exclude)backups/" ":(exclude)claude_view/auto_entry_positions.json" ":(exclude)reports/service_watchdog.log" ^
    ":(exclude)strategies/binance_v3_short.json" ":(exclude)strategies/binance_v3_short_entry.py" ^
    ":(exclude)collector_log.txt" ":(exclude)git_push_log.txt" > "%push_paths%"
if errorlevel 1 (
    del /q "%push_paths%"
    exit /b 1
)
git --literal-pathspecs add --pathspec-from-file="%push_paths%" --pathspec-file-nul
set "stage_result=%errorlevel%"
del /q "%push_paths%"
if not "%stage_result%"=="0" exit /b %stage_result%

git diff --cached --quiet
if errorlevel 2 exit /b %errorlevel%
if errorlevel 1 (
    git commit -m "auto: update %date% %time%" || exit /b 1
) else (
    echo [%date% %time%] no new changes
)

call :push_with_retry
exit /b %errorlevel%

:push_with_retry
set "push_attempt_log=results\.auto-git-push-%RANDOM%-%RANDOM%.txt"
git push --porcelain > "%push_attempt_log%" 2>&1
set "first_push_result=%errorlevel%"
type "%push_attempt_log%"
if "%first_push_result%"=="0" (
    del /q "%push_attempt_log%"
    exit /b 0
)
findstr /L /C:"[rejected] (fetch first)" /C:"[rejected] (non-fast-forward)" "%push_attempt_log%" > nul
set "remote_advanced=%errorlevel%"
del /q "%push_attempt_log%"
if not "%remote_advanced%"=="0" exit /b %first_push_result%

rem The independent review publisher may update the remote after the first pull.
echo [%date% %time%] remote advanced during auto push, synchronizing and retrying once
python -X utf8 "%~dp0auto_git_sync.py" || exit /b 1
git push --porcelain
exit /b %errorlevel%
