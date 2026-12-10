@echo off
REM ============================================================
REM  NHL Pipeline — 10:00 AM  (post-game results)
REM  Hockey Reference has last night's box scores by ~10am.
REM  Scrapes scores, player logs, updates accuracy.
REM ============================================================
cd /d "C:\Users\PC\OneDrive - Suffolk University\Prediction Models\NHL"
set PYTHON=C:\Users\PC\anaconda3\python.exe

echo [%date% %time%] Starting results pipeline...
if not exist logs mkdir logs

echo Updating 2026-27 schedule and final scores from NHL API...
%PYTHON% seed_season.py

echo Scraping any 2026-27 box scores not yet in DB (catches up missed days)...
%PYTHON% scrape_gamestats.py --season 2026-27

echo Scraping any 2026-27 player game logs not yet in DB...
%PYTHON% scrape_playergamelog.py --season 2026-27 --auto-add

echo Auditing last 14 days vs NHL API and repairing gaps (logged to DataQualityLog)...
%PYTHON% audit_data.py --season 2026-27 --days 14 --apply --log --list 5 > logs\data_audit_latest.txt 2>&1
if errorlevel 1 echo   [DATA AUDIT] Issues remain - see logs\data_audit_latest.txt

echo Backfilling predictions for any finished 2026-27 games that were never predicted...
%PYTHON% fill_missing_predictions.py --all-missing --season 2026-27

echo Updating player prediction accuracy...
%PYTHON% update_player_accuracy.py

echo Resolving pending team predictions...
%PYTHON% fix_pending_predictions.py

echo Refreshing team standings, player and goalie stats from NHL API...
%PYTHON% update_stats_nhlapi.py

echo Updating calculated fields...
%PYTHON% update_calculated_fields.py

echo [%date% %time%] Results pipeline complete.
