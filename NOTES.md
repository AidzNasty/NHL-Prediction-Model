# NHL Prediction Model — Working Notes
**Project**: NHL daily ML prediction model (MotherDuck / DuckDB)
**Updated**: 2026-03-26

---

## Database
- **Engine**: MotherDuck (DuckDB cloud)
- **DB name**: set via `MOTHERDUCK_DB` in `.env` — all scripts resolve to `my_db`
- **Teams table abbreviations**: Uses NHL standard (NJD, SJS, TBL, LAK, VGK) — NOT Hockey Reference style (N.J, S.J, T.B, L.A, VEG)

## Active Scripts (core pipeline)
| Script | Purpose | Run when |
|---|---|---|
| `train_and_predict.py` | Retrain models + predict today's games | Daily |
| `scrape_gamestats.py` | Pull team box score stats from Hockey Reference | After games |
| `scrape_nhl_lineups.py` | Pull starting goalies + active players from NHL API | Morning + evening |
| `scrape_dailyfaceoff.py` | Lineup status + starting goalies from Daily Faceoff | Morning + evening |
| `update_player_accuracy.py` | Update player prediction actuals from NHL API | Daily AM |
| `player_model.py` | Player-level ML model | (imported) |
| `team_model.py` | Team-level ML model | (imported) |
| `db_features.py` | Feature engineering for models | (imported) |
| `db_connection.py` | Shared MotherDuck connection | (imported) |

## One-Time Fix Scripts
| Script | Purpose |
|---|---|
| `add_missing_players.py` | Insert players on NHL rosters missing from Players table |
| `fix_mangled_names.py` | Fix truncated/broken player names from import encoding issues |
| `fix_bad_jersey_matches.py` | Null out jersey numbers matched to wrong players |
| `fix_missing_scores.py` | Backfill NULL scores from Hockey Reference |
| `fix_null_gamestats.py` | Delete incomplete GameStats rows for re-scraping |
| `fix_pending_predictions.py` | Resolve old Predictions rows in legacy integer-FK format |

## Database Tables (DDL: nhl_motherduck_ddl.sql)
- `Teams` — 32 teams, static reference
- `Games` — one row per game, FK → Teams
- `GameStats` — two rows per game (one per team), FK → Games + Teams
- `Players` — FK → Teams
- `PlayerStats` — FK → Players + Games
- `Predictions` — FK → Games + Teams
- `PlayerPredictions` — FK → Players + Games
- `PlayerGameStatus` — FK → Players + Games (columns: StatusID, PlayerID, GameID, Status, StatusDate, ConfirmedLineup)
- `StatCategories`, `TeamStandings`, `PlayerContracts`, `GoalieStats`

---

## Known Issues & Fixes

### [FIXED 2026-03-26] Windows charmap crash (all core scripts)
- **Cause**: Unicode symbols (`✓`, `✗`, `→`, `≥`, `⭐`) in print statements fail on Windows cp1252
- **Fix**: Replaced with ASCII equivalents in all core pipeline scripts

### [FIXED 2026-03-26] Team abbreviation mismatch in NHL API scripts
- **Cause**: Scripts used Hockey Reference abbreviation mappings (NJD→N.J, VGK→VEG etc.) but the DB Teams table uses NHL standard abbreviations (same as API)
- **Fixed in**: `scrape_nhl_lineups.py`, `update_player_accuracy.py`, `fix_mangled_names.py`
- **Rule**: No abbreviation mapping needed when querying Teams table from NHL API data

### [FIXED 2026-03-26] PlayerGameStatus INSERT used wrong column name
- **Error**: `Table PlayerGameStatus does not have a column with name "Notes"` (column is `GameID`)
- **Fix**: Updated INSERT in `scrape_nhl_lineups.py` to use `(StatusID, PlayerID, Status, StatusDate, ConfirmedLineup)`

### [FIXED 2026-03-26] Starting goalie not captured for LIVE/FINAL games
- **Cause**: NHL API `starter=True` only set during PRE game state; is NULL once game starts
- **Fix**: Added TOI-based fallback in `scrape_nhl_lineups.py` — goalie with highest TOI > 0 = starter
- **Result**: 25 starting goalies captured today across 13 games, all 32 teams resolved

### [FIXED 2026-03-26] Daily Faceoff goalie start → wrong status
- **Cause**: `classify_status()` returned `"Active"` for goalie start news
- **Fix**: Returns `"Starting Goalie"` for goalie start category

### [FIXED 2026-03-26] Player accuracy recording 0 players updated
- **Cause 1**: API abbreviation mapping converting NJD→N.J etc. — home team not found → nhl_game_id = None → skip
- **Cause 2**: Player name matching only matched exact full names; NHL API returns abbreviated names ("M. Tkachuk")
- **Cause 3**: Players missing from boxscore (scratches) were skipped, leaving ActualGoals=NULL forever
- **Fix**: Removed abbreviation mapping; added 3-tier name matching (exact → abbreviated → last name); scratches recorded as 0

### [FIXED 2026-03-26] Players missing from DB
- **Cause**: `Players` table was populated from a static Excel file; new signings/trades since then were absent
- **Fix**: `add_missing_players.py` — inserted 61 missing players from NHL API rosters (including Barkov, Cernak, Kopitar etc.)
- **Also**: `fix_mangled_names.py` — fixed 801 bio records; `fix_bad_jersey_matches.py` — nulled 18 bad jersey matches

### [FIXED 2026-03-26] Jacob Markstrom name mangled
- **Stored as**: `Markstrm` (missing 'o') — didn't match NHL API "J. Markstrom"
- **Fix**: Direct UPDATE to `Markstrom`

### [FIXED 2026-03-26] Anze Kopitar first name mangled
- **Stored as**: `Ane Kopitar` — didn't match NHL API "A. Kopitar"
- **Fix**: Direct UPDATE to `Anze`

### [FIXED 2026-03-26] Model accuracy only showing 15 predictions
- **Cause**: Old predictions had `Season = NULL`; query filtered `WHERE Season = '2025-26'`
- **Fix**: Updated all 504 old Predictions rows to set Season from linked Games table

### [FIXED 2026-03-26] WinnerTeamID mismatch on GameID 2009
- BOS 10-2 NYR on 2026-01-10 had WinnerTeamID pointing to NYR — corrected to BOS

---

## FK Constraint Notes
Foreign keys that block new data:
- `GameStats.GameID` → game row must exist in `Games` before stats can be inserted
- `GameStats.TeamID` → team must exist in `Teams`
- `PlayerGameStatus.PlayerID` → player must exist in `Players`
- `PlayerGameStatus.GameID` → game must exist in `Games`
- `Predictions.GameID` → game must be in `Games`

If scraping fails with FK violation, check:
1. Is the game already in `Games`?
2. Is the team abbreviation correct? (DB uses NHL standard: NJD, SJS, TBL, LAK, VGK)

---

## Model Performance (as of 2026-03-26)
- CV accuracy (team model): 60.7% ±2.0%
- Season predictions: 519 total, 506 resolved
- Correct: 242 / Wrong: 264 → 47.8% actual accuracy
- Gap vs CV expected: old predictions used earlier model version; new predictions should trend toward 60%+
- Player accuracy (2-day sample): goal 28.6% [>=20% threshold], point 47.8% [>=40% threshold]

---

## Team Model v2 (2026-11-30) — early-season / low-confidence fix

**Problem**: 2026-27 live accuracy slid from ~65% to ~59%, mostly on <55% picks.
**Diagnosis** (walk-forward replay of the exact v1 code, every game predicted
from earlier games only): v1 put 49% of 2026-27 games under 55% confidence and
its log-loss (0.6905) was *worse than plain Elo* (0.6763). The RF/GB ensemble
was overfitting season-to-date stats built from 5-15 games (home/road splits,
GF/GA, record); November was its worst month (53.4%).

**Changes** (`pit_features.py`, `team_model.py`):
- Season-to-date points%, goal diff and shot share are shrunk toward the team's
  prior-season level (10 pseudo-games) -> stable from opening night.
- Shot share (SF / (SF+SA)) from `GameStats.Shots`: season-to-date + last-10.
- Exponentially-weighted goal diff / shot share that carries across seasons.
- Elo retuned: K 6 -> 8, between-season regression 0.30 -> 0.50.
- b2b derived from rest days (same in training and live).
- Winner model = L2 logistic regression (C=0.02) on 10 features
  (`WINNER_FEATURES`); isotonic calibration removed (LR is already calibrated).
- Score / OT models unchanged (they still use the full feature table).

**Walk-forward results** (weekly retrain; 2023-24 used as warm-up history):

| Season | v1 | v2 |
|---|---|---|
| 2024-25 | 59.1% | 59.3% |
| 2025-26 | 52.5% | 55.0% |
| 2026-27 (to 11-29) | 57.0% | 58.1% |
| All (n=3054), log-loss | 56.0%, 0.6790 | 57.3%, 0.6711 |

Tiers (all 3 seasons): v1 <55% 51.6% (61% of games) / 55-65% 59.7% / >=65% 67.3%;
v2 <55% 50.9% (31% of games) / 55-65% 55.2% / >=65% 69.9% (23% of games).

**Caveats**
- The gain depends on `GameStats.Shots`. With no shots v2 is *worse* than v1.
  Training now prints shot coverage per season; keep it >= 90%.
- <55% picks are coin flips by definition (a calibrated 52% pick wins ~52%).
  v2 improves accuracy by moving games OUT of that tier, not by making that
  tier itself more accurate.
- Tried and rejected (no measurable gain): starting-goalie save% (actual or
  projected starter), shootout-adjusted goals, venue splits, recency weighting,
  gradient-boosted trees.
- After the first v2 retrain, update the hardcoded "57.8%" holdout figure in
  `web/server.py`, `web/static/app.js` and `app.py`.
- `load_games` now also reads 2023-24 if present; backfilling that season
  into `Games`/`GameStats` gives Elo and the priors a warm start (small gain
  in testing: 2025-26 +0.1 pt, 2026-27 +0.7 pt).

---

## Data Quality Monitor (2026-12-01) — `audit_data.py`

Compares MotherDuck with the NHL API and reports / repairs gaps. Report-only by
default; `--apply` fixes then re-checks; `--log` writes `DataQualityLog`
(RunAt, Season, CheckName, Found, Remaining, Applied). Exit code 1 = issues remain.
Runs nightly in `pipeline_results.bat` (last 14 days) -> `logs\data_audit_latest.txt`.

| Check | Auto-fix |
|---|---|
| missing_game / null_score / wrong_score / wrong_winner / ot_so_flag | Games insert/update from NHL API |
| missing_gamestats / wrong_shots | GameStats insert (NHL boxscore totals) / Shots update |
| wrong_b2b | bulk update |
| missing_player_log | `scrape_playergamelog.py --season` |
| player_goals_mismatch (unmatched players were skipped) | `scrape_playergamelog.py --game <id> --force --auto-add` |
| missing_goalie_stats | `scrape_playergamelog.py --season --goalies-only` |
| duplicate_game / duplicate_gamestats | report only (needs a human) |

First run after merging (full history, then fix):
    python audit_data.py                      # report all seasons
    python audit_data.py --apply --log        # repair

### [FIXED 2026-12-01] Nightly player game logs never ran
- `pipeline_results.bat` / `pipeline_1am.bat` called `scrape_player_gamelogs.py --backfill`;
  the script is `scrape_playergamelog.py` and has no `--backfill` flag -> step failed nightly.
- `fix_pending_predictions.py` is also called by both pipelines but is not in the repo
  (local-only?). Team predictions are resolved by `train_and_predict.py` step 2 anyway.

### [FIXED 2026-12-01] Data correctness
- `seed_season.py` never corrected a WRONG score (only NULL ones) -> the audit fixes these.
- `update_calculated_fields.py` only ever wrote TRUE b2b flags, so a stale TRUE was never
  cleared -> now writes TRUE/FALSE in one bulk UPDATE per season.

### Schema additions (added automatically, idempotent)
- `Games.ShootoutFlag` BOOLEAN — `OvertimeFlag` = went past regulation (OT or SO),
  `ShootoutFlag` = decided by shootout. Set by `seed_season.py` and the audit.
- `PlayerGameLog` goalie columns: IsGoalie, GoalieStarter, ShotsAgainst, Saves,
  GoalsAgainst, EvenStrengthGoalsAgainst, PowerPlayGoalsAgainst,
  ShorthandedGoalsAgainst, Decision. Filled by `scrape_playergamelog.py`;
  backfill old games with `--goalies-only` (the audit does this).

---

## Player Accuracy Notes
- `PlayerPredictions` only has data from 2026-03-25 onwards (model newly generating these)
- Scratched players (not in boxscore) are recorded as 0 goals/assists/points
- `update_player_accuracy.py` now covers full season (2025-10-01 onwards, LIMIT 300)
- Daily Faceoff is primary source for lineup status and goalie starts
- NHL API boxscore is secondary source (via `scrape_nhl_lineups.py`) for confirmed dressed players
