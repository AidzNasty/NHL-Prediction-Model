"""
fix_pending_predictions.py
---------------------------
One-time fix: resolves old Predictions rows that used PredictedWinnerTeamID
(integer) instead of PredictedWinner (string).

These rows have ActualWinner IS NULL and PredictedWinner IS NULL, but
PredictedWinnerTeamID IS NOT NULL — so train_and_predict.py skips them.

This script:
1. Fills PredictedWinner from PredictedWinnerTeamID + Teams join
2. Fills ActualWinner from Games scores + Teams join (for completed games)
3. Sets MLCorrect and ActualOutcomeCorrect

Run once:
    python fix_pending_predictions.py
"""

import os
import duckdb
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("MOTHERDUCK_TOKEN")
DB    = os.getenv("MOTHERDUCK_DB", "my_db")

print(f"Connecting to MotherDuck: {DB}...")
con = duckdb.connect(f"md:{DB}?motherduck_token={TOKEN}")
print("Connected!\n")

# -- Step 1: Fill PredictedWinner where it's NULL but TeamID is set ----
print("Step 1: Filling PredictedWinner from PredictedWinnerTeamID...")
result = con.execute("""
    UPDATE Predictions
    SET PredictedWinner = t.TeamName
    FROM Teams t
    WHERE Predictions.PredictedWinnerTeamID = t.TeamID
      AND Predictions.PredictedWinner IS NULL
      AND Predictions.PredictedWinnerTeamID IS NOT NULL
""")
filled = con.execute("""
    SELECT COUNT(*) FROM Predictions WHERE PredictedWinner IS NOT NULL
""").fetchone()[0]
print(f"  PredictedWinner now populated: {filled} rows\n")

# -- Step 2: Resolve completed games -----------------------------------
print("Step 2: Resolving completed games (ActualWinner IS NULL)...")

pending = con.execute("""
    SELECT p.PredictionID, p.PredictedWinner,
           g.HomeScore, g.AwayScore, g.OvertimeFlag,
           th.TeamName AS HomeName, ta.TeamName AS AwayName
    FROM Predictions p
    JOIN Games  g  ON p.GameID       = g.GameID
    JOIN Teams  th ON g.HomeTeamID   = th.TeamID
    JOIN Teams  ta ON g.AwayTeamID   = ta.TeamID
    WHERE p.ActualWinner IS NULL
      AND p.PredictedWinner IS NOT NULL
      AND g.HomeScore IS NOT NULL
      AND g.AwayScore IS NOT NULL
""").fetchall()

print(f"  Eligible to resolve: {len(pending)}")

updated = 0
correct = 0
wrong   = 0

for pred_id, pred_winner, home_score, away_score, ot_flag, home_name, away_name in pending:
    actual_home  = int(home_score)
    actual_away  = int(away_score)
    actual_winner = home_name if actual_home > actual_away else away_name
    actual_ot    = bool(ot_flag) if ot_flag is not None else False
    ml_correct   = 1 if pred_winner == actual_winner else 0

    con.execute("""
        UPDATE Predictions SET
            ActualWinner         = ?,
            ActualHomeScore      = ?,
            ActualAwayScore      = ?,
            ActualOT             = ?,
            MLCorrect            = ?,
            ActualOutcomeCorrect = ?
        WHERE PredictionID = ?
    """, [actual_winner, actual_home, actual_away,
          actual_ot, ml_correct, bool(ml_correct), pred_id])

    updated += 1
    if ml_correct:
        correct += 1
    else:
        wrong += 1

print(f"  Resolved:  {updated}")
print(f"  Correct:   {correct}")
print(f"  Wrong:     {wrong}")
if updated > 0:
    print(f"  Accuracy:  {correct/updated*100:.1f}%")

# -- Summary -----------------------------------------------------------
print()
r = con.execute("""
    SELECT
        COUNT(*)                                            AS total,
        SUM(CASE WHEN ActualWinner IS NOT NULL THEN 1 END) AS resolved,
        SUM(CASE WHEN ActualWinner IS NULL THEN 1 END)     AS still_pending,
        SUM(CASE WHEN MLCorrect = 1 THEN 1 END)            AS correct,
        SUM(CASE WHEN MLCorrect = 0 THEN 1 END)            AS wrong
    FROM Predictions
""").fetchone()

print("=" * 45)
print(f"  Total predictions:  {r[0]}")
print(f"  Resolved:           {r[1]}")
print(f"  Still pending:      {r[2]}  (future games)")
print(f"  Correct:            {r[3]}")
print(f"  Wrong:              {r[4]}")
if r[3] and r[4] and (r[3] + r[4]) > 0:
    print(f"  Accuracy:           {r[3]/(r[3]+r[4])*100:.1f}%")
print("=" * 45)

con.close()
print("\nDone!")
