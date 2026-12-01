"""
audit_data.py
--------------
READ-ONLY data audit: compares MotherDuck against the NHL API and reports
what is missing or wrong for the team model. Writes nothing.

Checks, per season:
  1. Seasons present in Games (the model can use 2023-24 .. 2026-27)
  2. NHL games missing from Games (matched by date + home + away abbrev)
  3. Final games whose score in Games is NULL or differs from the NHL
  4. Shots in GameStats (the v2 model's shot-share features need these):
     completed games with no GameStats row, or NULL/0 Shots
  5. PlayerGameLog: completed games with no player rows (player props)
  6. Back-to-back flags never computed (NULL)

Usage:
    python audit_data.py                      # all seasons in the DB
    python audit_data.py --season 2026-27
    python audit_data.py --list 25            # show up to 25 examples per issue
"""

import argparse
import time
from datetime import date, timedelta

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0"}
MODEL_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]
GAME_TYPES = {2: "Regular Season", 3: "Playoffs"}


def nhl_finals(start, end):
    """Every final NHL regular/playoff game between two dates (score endpoint,
    one request per day)."""
    rows = []
    d = start
    while d <= end:
        js = None
        for attempt in range(4):
            try:
                r = requests.get(f"https://api-web.nhle.com/v1/score/{d.isoformat()}",
                                 headers=HEADERS, timeout=20)
                if r.status_code == 200:
                    js = r.json()
                    break
            except requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        for g in (js or {}).get("games", []):
            if g.get("gameDate") != d.isoformat() or g.get("gameType") not in GAME_TYPES:
                continue
            if g.get("gameState") not in ("OFF", "FINAL"):
                continue
            rows.append({
                "date": d.isoformat(),
                "home": g["homeTeam"]["abbrev"], "away": g["awayTeam"]["abbrev"],
                "home_score": g["homeTeam"].get("score"),
                "away_score": g["awayTeam"].get("score"),
                "home_sog": g["homeTeam"].get("sog"), "away_sog": g["awayTeam"].get("sog"),
            })
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def show(df, n, cols):
    if len(df):
        print(df[cols].head(n).to_string(index=False))
        if len(df) > n:
            print(f"      ... and {len(df) - n} more")


def audit(con, seasons=None, n_list=10):
    tables = {t.lower() for (t,) in con.execute("SHOW TABLES").fetchall()}
    have = con.execute("""
        SELECT Season, COUNT(*) AS n, COUNT(HomeScore) AS scored,
               MIN(GameDate) AS first, MAX(GameDate) AS last
        FROM Games WHERE GameType <> 'Preseason'
        GROUP BY Season ORDER BY Season
    """).df()
    print("\n== 1. Seasons in Games (non-preseason) ==")
    print(have.to_string(index=False))
    missing_seasons = [s for s in MODEL_SEASONS if s not in set(have["Season"])]
    if missing_seasons:
        print(f"  Not in DB: {', '.join(missing_seasons)}  "
              "(2023-24 is optional: it only gives Elo/priors a warm start)")

    seasons = seasons or [s for s in have["Season"] if s in MODEL_SEASONS]
    teams = con.execute("SELECT TeamID, Abbreviation FROM Teams").df()
    abbr = dict(zip(teams["TeamID"], teams["Abbreviation"].str.upper()))
    summary = []

    for season in seasons:
        print(f"\n{'=' * 64}\nSEASON {season}\n{'=' * 64}")
        y0 = int(season[:4])
        start = date(y0, 9, 20)
        end = min(date(y0 + 1, 6, 30), date.today() - timedelta(days=1))
        print(f"  Fetching NHL results {start} -> {end} ...")
        nhl = nhl_finals(start, end)

        db = con.execute(f"""
            SELECT GameID, CAST(GameDate AS DATE) AS GameDate, HomeTeamID, AwayTeamID,
                   HomeScore, AwayScore, HomeIsBackToBack, AwayIsBackToBack
            FROM Games WHERE Season = '{season}' AND GameType <> 'Preseason'
        """).df()
        db["date"] = pd.to_datetime(db["GameDate"]).dt.strftime("%Y-%m-%d")
        db["home"] = db["HomeTeamID"].map(abbr)
        db["away"] = db["AwayTeamID"].map(abbr)

        m = nhl.merge(db, on=["date", "home", "away"], how="left", indicator=True)

        # 2. missing games
        miss = m[m["_merge"] == "left_only"]
        print(f"\n  2. NHL final games missing from Games: {len(miss)} of {len(nhl)}")
        show(miss, n_list, ["date", "away", "home", "away_score", "home_score"])

        # 3. scores
        both = m[m["_merge"] == "both"].copy()
        both["GameID"] = both["GameID"].astype("int64")
        null_sc = both[both["HomeScore"].isna() | both["AwayScore"].isna()]
        bad_sc = both[both["HomeScore"].notna() & (
            (both["HomeScore"] != both["home_score"]) | (both["AwayScore"] != both["away_score"]))]
        print(f"\n  3. Final games with NULL score in DB: {len(null_sc)}   "
              f"score mismatches vs NHL: {len(bad_sc)}")
        show(null_sc, n_list, ["GameID", "date", "away", "home", "away_score", "home_score"])
        show(bad_sc, n_list, ["GameID", "date", "away", "home", "AwayScore", "HomeScore",
                              "away_score", "home_score"])

        # 4. shots
        ids = ",".join(str(int(x)) for x in both["GameID"]) or "-1"
        if "gamestats" in tables:
            gs = con.execute(f"""
                SELECT GameID, TeamID, MAX(Shots) AS Shots FROM GameStats
                WHERE GameID IN ({ids}) GROUP BY GameID, TeamID
            """).df()
        else:
            gs = pd.DataFrame(columns=["GameID", "TeamID", "Shots"])
        for side in ("Home", "Away"):
            both = both.merge(gs.rename(columns={"TeamID": f"{side}TeamID",
                                                 "Shots": f"{side}Shots"}),
                              on=["GameID", f"{side}TeamID"], how="left")
        no_shots = both[(both["HomeShots"].fillna(0) <= 0) | (both["AwayShots"].fillna(0) <= 0)]
        cov = 1 - len(no_shots) / len(both) if len(both) else 0.0
        print(f"\n  4. Completed games missing Shots in GameStats: {len(no_shots)} "
              f"of {len(both)}  -> shot coverage {cov:.0%}"
              f"{'' if cov >= 0.9 else '   <-- LOW: v2 model needs >= 90%'}")
        show(no_shots, n_list, ["GameID", "date", "away", "home", "AwayShots", "HomeShots"])

        # 5. player logs
        if "playergamelog" in tables:
            pl = {int(x) for (x,) in con.execute(
                f"SELECT DISTINCT GameID FROM PlayerGameLog WHERE GameID IN ({ids})").fetchall()}
            no_pl = both[~both["GameID"].astype(int).isin(pl)]
            print(f"\n  5. Completed games with no PlayerGameLog rows: {len(no_pl)} of {len(both)}")
            show(no_pl, n_list, ["GameID", "date", "away", "home"])
        else:
            no_pl = []
            print("\n  5. PlayerGameLog table not found")

        # 6. b2b flags
        null_b2b = int((db["HomeIsBackToBack"].isna() | db["AwayIsBackToBack"].isna()).sum())
        print(f"\n  6. Games with NULL back-to-back flags: {null_b2b} of {len(db)}"
              "  (v2 team model derives b2b from rest days; this affects the "
              "player model and dashboard only)")

        summary.append({"season": season, "nhl_finals": len(nhl), "missing_games": len(miss),
                        "null_scores": len(null_sc), "score_mismatch": len(bad_sc),
                        "shot_coverage": f"{cov:.0%}", "no_player_logs": len(no_pl),
                        "null_b2b": null_b2b})

    print(f"\n{'=' * 64}\nSUMMARY\n{'=' * 64}")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nFixes: missing games / scores -> seed_season.py (and fix_missing_scores.py);"
          "\n       missing shots -> scrape_gamestats.py --season <season>;"
          "\n       missing player logs -> scrape_playergamelog.py --season <season>;"
          "\n       NULL b2b -> update_calculated_fields.py")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="season, e.g. 2026-27 (repeatable)")
    ap.add_argument("--list", type=int, default=10, help="examples shown per issue")
    args = ap.parse_args()
    from db_connection import get_connection
    con = get_connection()
    try:
        audit(con, args.season, args.list)
    finally:
        con.close()


if __name__ == "__main__":
    main()
