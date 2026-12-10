"""
audit_data.py
--------------
Data-quality monitor + repair for the MotherDuck database.

Compares Games / GameStats / PlayerGameLog against the NHL API and reports
every missing or wrongly stored value. By default it is READ-ONLY.
With --apply it fixes what it safely can, re-checks, and reports what is
left. With --log every run is recorded in a DataQualityLog table.

Checks (per season)                          Fix with --apply
  missing_game        NHL final not in Games   insert the game (+score, OT/SO)
  duplicate_game      same date/home/away x2   report only (needs a human)
  null_score          final game, score NULL   update score/winner/OT/SO
  wrong_score         score != NHL             update score/winner/OT/SO
  wrong_winner        WinnerTeamID vs score    update WinnerTeamID
  ot_so_flag          OvertimeFlag/Shootout-   update both flags (adds the
                      Flag missing or wrong     ShootoutFlag column if needed)
  missing_gamestats   no GameStats row          insert row from NHL boxscore
  wrong_shots         Shots NULL/0 or != NHL    update Shots
  duplicate_gamestats >1 row per game+team      report only
  missing_player_log  no PlayerGameLog rows     scrape_playergamelog.py --season
  player_goals_mismatch  team's logged goals    scrape_playergamelog.py --game
                      != score (unmatched       <id> --force --auto-add
                      players were skipped)
  short_player_log    fewer rows than players  scrape_playergamelog.py --game
                      who dressed (boxscore)    <id> --force --auto-add
  missing_goalie_stats   no goalie stats        scrape_playergamelog.py
                                                 --season --goalies-only
  wrong_b2b           back-to-back flags wrong  bulk update

Usage:
    python audit_data.py                          # report, all model seasons
    python audit_data.py --season 2026-27         # one season (repeatable)
    python audit_data.py --season 2026-27 --apply --log   # whole season
    python audit_data.py --season 2026-27 --days 14 --apply --log   # nightly
    python audit_data.py --list 25                # more examples per issue

Exit code: 0 = clean (after fixes), 1 = issues remain. Writes nothing
unless --apply or --log is given.
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd
import requests

from db_connection import ensure_columns

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
HEADERS = {"User-Agent": "Mozilla/5.0"}
MODEL_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]
NHL_GAME_TYPES = {2: "Regular Season", 3: "Playoffs"}
REPORT_ONLY = {"duplicate_game", "duplicate_gamestats"}
CHECK_ORDER = ["missing_game", "duplicate_game", "null_score", "wrong_score",
               "wrong_winner", "ot_so_flag", "missing_gamestats", "wrong_shots",
               "duplicate_gamestats", "missing_player_log", "player_goals_mismatch",
               "short_player_log", "missing_goalie_stats", "wrong_b2b"]


# ── NHL API ───────────────────────────────────────────────────
def _get_json(url):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    print(f"  [WARN] NHL API failed: {url}")
    return None


def nhl_finals(start, end):
    """Every final NHL regular/playoff game between two dates (score
    endpoint, one request per day)."""
    rows = []
    d = start
    while d <= end:
        js = _get_json(f"https://api-web.nhle.com/v1/score/{d.isoformat()}") or {}
        for g in js.get("games", []):
            if g.get("gameDate") != d.isoformat() or g.get("gameType") not in NHL_GAME_TYPES:
                continue
            if g.get("gameState") not in ("OFF", "FINAL"):
                continue
            last_pt = (g.get("gameOutcome") or {}).get("lastPeriodType", "REG")
            rows.append({
                "nhl_id": g["id"], "date": d.isoformat(),
                "game_type": NHL_GAME_TYPES[g["gameType"]],
                "home": g["homeTeam"]["abbrev"], "away": g["awayTeam"]["abbrev"],
                "home_score": g["homeTeam"].get("score"),
                "away_score": g["awayTeam"].get("score"),
                "home_sog": g["homeTeam"].get("sog"), "away_sog": g["awayTeam"].get("sog"),
                "nhl_ot": last_pt in ("OT", "SO"), "nhl_so": last_pt == "SO",
            })
        d += timedelta(days=1)
    return pd.DataFrame(rows, columns=[
        "nhl_id", "date", "game_type", "home", "away", "home_score", "away_score",
        "home_sog", "away_sog", "nhl_ot", "nhl_so"])


def nhl_team_totals(nhl_id):
    """{abbrev: {shots, hits, pp_goals, pim, blocks, giveaways, takeaways}}
    summed from the NHL boxscore (used to insert missing GameStats rows)."""
    js = _get_json(f"https://api-web.nhle.com/v1/gamecenter/{nhl_id}/boxscore")
    if not js:
        return None
    out = {}
    for side in ("homeTeam", "awayTeam"):
        team = js[side]
        pbg = js.get("playerByGameStats", {}).get(side, {})
        skaters = pbg.get("forwards", []) + pbg.get("defense", [])
        tot = lambda k, ps: sum(int(p.get(k, 0) or 0) for p in ps)
        out[team["abbrev"]] = {
            "shots": team.get("sog"),
            "hits": tot("hits", skaters),
            "pp_goals": tot("powerPlayGoals", skaters),
            "pim": tot("pim", skaters + pbg.get("goalies", [])),
            "blocks": tot("blockedShots", skaters),
            "giveaways": tot("giveaways", skaters),
            "takeaways": tot("takeaways", skaters),
        }
    return out


# ── Checks ────────────────────────────────────────────────────
def _columns(con, table):
    return {r[0].lower() for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE lower(table_name) = lower(?)", [table]).fetchall()}


def _tables(con):
    return {t.lower() for (t,) in con.execute("SHOW TABLES").fetchall()}


def _ids_sql(ids):
    return ",".join(str(int(x)) for x in ids) or "-1"


def run_checks(con, season, nhl, abbr, window=None):
    """Returns {check_name: DataFrame of offending rows}."""
    gcols = _columns(con, "Games")
    so_col = "ShootoutFlag" if "shootoutflag" in gcols else "CAST(NULL AS BOOLEAN)"
    allg = con.execute(f"""
        SELECT GameID, CAST(GameDate AS DATE) AS GameDate, GameType,
               HomeTeamID, AwayTeamID, HomeScore, AwayScore, WinnerTeamID,
               OvertimeFlag, {so_col} AS ShootoutFlag,
               HomeIsBackToBack, AwayIsBackToBack
        FROM Games WHERE Season = '{season}'
    """).df()
    allg["date"] = pd.to_datetime(allg["GameDate"]).dt.strftime("%Y-%m-%d")
    allg["home"] = allg["HomeTeamID"].map(abbr)
    allg["away"] = allg["AwayTeamID"].map(abbr)
    db = allg[allg["GameType"] != "Preseason"].copy()
    if window is not None:
        db = db[(db["date"] >= window[0]) & (db["date"] <= window[1])]

    res = {}
    m = nhl.merge(db, on=["date", "home", "away"], how="left", indicator=True)
    res["missing_game"] = m[m["_merge"] == "left_only"].copy()

    dup = db.groupby(["date", "home", "away"]).filter(lambda x: len(x) > 1)
    res["duplicate_game"] = dup.copy()

    both = m[m["_merge"] == "both"].drop_duplicates(["date", "home", "away"]).copy()
    both["GameID"] = both["GameID"].astype("int64")
    res["null_score"] = both[both["HomeScore"].isna() | both["AwayScore"].isna()].copy()
    scored = both[both["HomeScore"].notna() & both["AwayScore"].notna()]
    res["wrong_score"] = scored[(scored["HomeScore"] != scored["home_score"])
                                | (scored["AwayScore"] != scored["away_score"])].copy()

    s = db[db["HomeScore"].notna() & db["AwayScore"].notna()].reset_index(drop=True)
    home_won = (s["HomeScore"].astype("int64") > s["AwayScore"].astype("int64")).to_numpy()
    s["ExpectedWinnerTeamID"] = [int(h) if w else int(a) for h, a, w in
                                 zip(s["HomeTeamID"], s["AwayTeamID"], home_won)]
    win = pd.to_numeric(s["WinnerTeamID"], errors="coerce")
    res["wrong_winner"] = s[win.isna().to_numpy()
                            | (win.fillna(-1).to_numpy() != s["ExpectedWinnerTeamID"].to_numpy())].copy()

    ot_bad = both["OvertimeFlag"].isna() | (both["OvertimeFlag"].astype("boolean") != both["nhl_ot"])
    so_bad = both["ShootoutFlag"].isna() | (both["ShootoutFlag"].astype("boolean") != both["nhl_so"])
    res["ot_so_flag"] = both[ot_bad | so_bad].copy()

    # GameStats
    ids = _ids_sql(both["GameID"])
    gs = con.execute(f"""
        SELECT GameID, TeamID, COUNT(*) AS n, MAX(Shots) AS Shots
        FROM GameStats WHERE GameID IN ({ids}) GROUP BY GameID, TeamID
    """).df() if "gamestats" in _tables(con) else pd.DataFrame(
        columns=["GameID", "TeamID", "n", "Shots"])
    side_rows = []
    for side in ("home", "away"):
        part = both[["GameID", "nhl_id", "date", "home", "away", f"{side.title()}TeamID",
                     f"{side}_sog"]].rename(columns={f"{side.title()}TeamID": "TeamID",
                                                     f"{side}_sog": "nhl_sog"})
        part["side"] = side
        side_rows.append(part)
    sides = pd.concat(side_rows, ignore_index=True)
    sides = sides.merge(gs, on=["GameID", "TeamID"], how="left")
    res["missing_gamestats"] = sides[sides["n"].isna()].copy()
    have = sides[sides["n"].notna()]
    res["wrong_shots"] = have[have["Shots"].isna() | (have["Shots"].fillna(0) <= 0)
                              | (have["nhl_sog"].notna() & (have["Shots"] != have["nhl_sog"]))].copy()
    res["duplicate_gamestats"] = have[have["n"] > 1].copy()

    # PlayerGameLog
    if "playergamelog" in _tables(con):
        pcols = _columns(con, "PlayerGameLog")
        sa = "ShotsAgainst" if "shotsagainst" in pcols else "CAST(NULL AS INTEGER)"
        pl = con.execute(f"""
            SELECT GameID, TeamID, COUNT(*) AS rows, SUM(Goals) AS goals,
                   COUNT({sa}) AS goalie_rows
            FROM PlayerGameLog WHERE GameID IN ({ids}) GROUP BY GameID, TeamID
        """).df()
        logged = set(pl["GameID"].astype("int64"))
        res["missing_player_log"] = both[~both["GameID"].isin(logged)].copy()
        sides2 = sides.merge(both[["GameID", "home_score", "away_score", "nhl_so"]],
                             on="GameID").merge(pl, on=["GameID", "TeamID"], how="left")
        sides2 = sides2[sides2["GameID"].isin(logged)]
        team_score = sides2["home_score"].where(sides2["side"] == "home", sides2["away_score"])
        opp_score = sides2["away_score"].where(sides2["side"] == "home", sides2["home_score"])
        # a shootout winner's final score includes one goal no skater is credited with
        sides2["expected_goals"] = team_score - ((sides2["nhl_so"]) & (team_score > opp_score)).astype(int)
        bad = sides2[sides2["goals"].fillna(0) != sides2["expected_goals"]]
        res["player_goals_mismatch"] = both[both["GameID"].isin(set(bad["GameID"]))].merge(
            bad.groupby("GameID")[["goals", "expected_goals"]].sum().reset_index(), on="GameID")
        # A full lineup is 20 rows; only team-games below that are checked against
        # the boxscore (teams sometimes really dress 19), so this stays cheap.
        short = sides2[sides2["rows"].fillna(0) < 20].copy()
        dressed = []
        for r in short.itertuples():
            js = _get_json(f"https://api-web.nhle.com/v1/gamecenter/{r.nhl_id}/boxscore") or {}
            pbg = js.get("playerByGameStats", {}).get(f"{r.side}Team", {})
            dressed.append(sum(len(pbg.get(g, [])) for g in ("forwards", "defense", "goalies"))
                           if pbg else None)
        short["box_players"] = dressed
        res["short_player_log"] = short[short["box_players"].notna()
                                        & (short["rows"].fillna(0) < short["box_players"])].copy()
        g_ok = set(pl.loc[pl["goalie_rows"] > 0, "GameID"].astype("int64"))
        res["missing_goalie_stats"] = both[both["GameID"].isin(logged)
                                           & ~both["GameID"].isin(g_ok)].copy()
    else:
        for k in ("missing_player_log", "player_goals_mismatch", "short_player_log",
                  "missing_goalie_stats"):
            res[k] = pd.DataFrame()

    # Back-to-back (same rule as update_calculated_fields.py)
    played = set(zip(allg["HomeTeamID"], allg["date"])) | set(zip(allg["AwayTeamID"], allg["date"]))
    prev = (pd.to_datetime(db["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    db["exp_home_b2b"] = [(t, d) in played for t, d in zip(db["HomeTeamID"], prev)]
    db["exp_away_b2b"] = [(t, d) in played for t, d in zip(db["AwayTeamID"], prev)]
    res["wrong_b2b"] = db[(db["HomeIsBackToBack"].astype("boolean") != db["exp_home_b2b"]).fillna(True)
                          | (db["AwayIsBackToBack"].astype("boolean") != db["exp_away_b2b"]).fillna(True)].copy()
    return res


# ── Fixes ─────────────────────────────────────────────────────
def _scraper(args_list, local_db):
    cmd = [sys.executable, os.path.join(HERE, "scrape_playergamelog.py")] + args_list
    if local_db:
        cmd += ["--local-db", local_db]
    print(f"    $ {' '.join(os.path.basename(c) if c.endswith('.py') else c for c in cmd[1:])}")
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    tail = [ln for ln in (r.stdout or "").splitlines() if ln.strip()][-4:]
    for ln in tail:
        print(f"      {ln}")
    if r.returncode != 0:
        print(f"      [scraper exit {r.returncode}] {(r.stderr or '').strip()[-300:]}")
    return r.returncode == 0


def apply_fixes(con, connect, season, res, by_abbrev, local_db, recheck):
    """Fix what can be fixed safely. Returns the (possibly reopened) connection."""
    ensure_columns(con, "Games", [("ShootoutFlag", "BOOLEAN")])

    # 1. Games: insert missing, then scores / winner / OT-SO flags
    mg = res["missing_game"]
    if len(mg):
        next_id = con.execute("SELECT COALESCE(MAX(GameID), 0) FROM Games").fetchone()[0]
        for r in mg.itertuples(index=False):
            h, a = by_abbrev.get(r.home), by_abbrev.get(r.away)
            if not h or not a:
                print(f"    [skip] unknown team in {r.away}@{r.home}")
                continue
            next_id += 1
            con.execute("""
                INSERT INTO Games (GameID, HomeTeamID, AwayTeamID, GameDate, Season, GameType,
                                   HomeScore, AwayScore, WinnerTeamID, OvertimeFlag, ShootoutFlag)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [next_id, h, a, r.date, season, r.game_type, int(r.home_score),
                  int(r.away_score), h if r.home_score > r.away_score else a,
                  bool(r.nhl_ot), bool(r.nhl_so)])
        print(f"    inserted {len(mg)} missing games")

    fix_rows = pd.concat([res["null_score"], res["wrong_score"], res["ot_so_flag"]])
    if len(fix_rows):
        fix_rows = fix_rows.drop_duplicates("GameID")
        for r in fix_rows.itertuples(index=False):
            con.execute("""
                UPDATE Games SET HomeScore = ?, AwayScore = ?, WinnerTeamID = ?,
                                 OvertimeFlag = ?, ShootoutFlag = ?
                WHERE GameID = ?
            """, [int(r.home_score), int(r.away_score),
                  int(r.HomeTeamID if r.home_score > r.away_score else r.AwayTeamID),
                  bool(r.nhl_ot), bool(r.nhl_so), int(r.GameID)])
        print(f"    corrected score/winner/OT-SO on {len(fix_rows)} games")

    # Re-check after the game fixes: later stages must see inserted games.
    res = recheck(con)
    ww = res["wrong_winner"]
    for r in ww.itertuples(index=False):
        con.execute("UPDATE Games SET WinnerTeamID = ? WHERE GameID = ?",
                    [int(r.ExpectedWinnerTeamID), int(r.GameID)])
    if len(ww):
        print(f"    corrected WinnerTeamID on {len(ww)} games")

    # 2. GameStats
    mgs = res["missing_gamestats"]
    if len(mgs):
        next_stat = con.execute("SELECT COALESCE(MAX(StatID), 0) FROM GameStats").fetchone()[0]
        done = 0
        for nhl_id, grp in mgs.groupby("nhl_id"):
            tot = nhl_team_totals(nhl_id)
            if not tot:
                continue
            for r in grp.itertuples(index=False):
                t = tot.get(r.home if r.side == "home" else r.away)
                if not t:
                    continue
                next_stat += 1
                # same positional layout as scrape_gamestats.py
                con.execute("INSERT INTO GameStats VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                    next_stat, int(r.GameID), int(r.TeamID), t["shots"], t["hits"],
                    t["pp_goals"], t["pim"], None, t["blocks"], t["giveaways"], t["takeaways"]])
                done += 1
            time.sleep(0.3)
        print(f"    inserted {done} missing GameStats rows (NHL boxscore)")

    ws = res["wrong_shots"]
    ws = ws[ws["nhl_sog"].notna()]
    for r in ws.itertuples(index=False):
        con.execute("UPDATE GameStats SET Shots = ? WHERE GameID = ? AND TeamID = ?",
                    [int(r.nhl_sog), int(r.GameID), int(r.TeamID)])
    if len(ws):
        print(f"    corrected Shots on {len(ws)} team-games")

    # 3. Back-to-back flags (bulk). Recomputed AFTER game inserts: a missing
    #    game makes the neighbouring games' flags look wrong until it exists.
    wb = res["wrong_b2b"]
    if len(wb):
        b2b_df = wb[["GameID", "exp_home_b2b", "exp_away_b2b"]].astype(
            {"GameID": "int64", "exp_home_b2b": bool, "exp_away_b2b": bool})
        con.register("b2b_fix", b2b_df)
        con.execute("""
            UPDATE Games SET HomeIsBackToBack = b.exp_home_b2b, AwayIsBackToBack = b.exp_away_b2b
            FROM b2b_fix b WHERE Games.GameID = b.GameID
        """)
        con.unregister("b2b_fix")
        print(f"    corrected back-to-back flags on {len(wb)} games")

    # 4. Player logs (scraper owns name matching) — close our connection first
    #    so a local DuckDB file is not locked while the scraper runs.
    def run_jobs(con, jobs):
        if not jobs:
            return con
        con.close()
        for j in jobs:
            _scraper(j, local_db)
        return connect()

    if len(res["missing_player_log"]):
        con = run_jobs(con, [["--season", season]])
        res = recheck(con)
    redo = set(res["player_goals_mismatch"].get("GameID", pd.Series(dtype=int))) \
         | set(res["short_player_log"].get("GameID", pd.Series(dtype=int)))
    jobs = [["--game", str(int(g)), "--force", "--auto-add"] for g in sorted(redo)]
    if len(res["missing_goalie_stats"]):
        jobs.append(["--season", season, "--goalies-only"])
    return run_jobs(con, jobs)


# ── Reporting / logging ──────────────────────────────────────
SHOW_COLS = {
    "missing_game": ["date", "away", "home", "away_score", "home_score"],
    "duplicate_game": ["GameID", "date", "away", "home"],
    "null_score": ["GameID", "date", "away", "home", "away_score", "home_score"],
    "wrong_score": ["GameID", "date", "away", "home", "AwayScore", "HomeScore",
                    "away_score", "home_score"],
    "wrong_winner": ["GameID", "date", "away", "home", "WinnerTeamID", "ExpectedWinnerTeamID"],
    "ot_so_flag": ["GameID", "date", "away", "home", "OvertimeFlag", "ShootoutFlag",
                   "nhl_ot", "nhl_so"],
    "missing_gamestats": ["GameID", "date", "away", "home", "side"],
    "wrong_shots": ["GameID", "date", "away", "home", "side", "Shots", "nhl_sog"],
    "duplicate_gamestats": ["GameID", "date", "away", "home", "side", "n"],
    "missing_player_log": ["GameID", "date", "away", "home"],
    "player_goals_mismatch": ["GameID", "date", "away", "home", "goals", "expected_goals"],
    "short_player_log": ["GameID", "date", "away", "home", "side", "rows", "box_players"],
    "missing_goalie_stats": ["GameID", "date", "away", "home"],
    "wrong_b2b": ["GameID", "date", "away", "home", "HomeIsBackToBack", "exp_home_b2b",
                  "AwayIsBackToBack", "exp_away_b2b"],
}


def print_report(res, n_list):
    for name in CHECK_ORDER:
        df = res.get(name, pd.DataFrame())
        tag = "  (report only)" if name in REPORT_ONLY else ""
        print(f"  {name:22} {len(df):5}{tag}")
        if len(df) and n_list:
            cols = [c for c in SHOW_COLS[name] if c in df.columns]
            txt = df[cols].head(n_list).to_string(index=False)
            print("      " + txt.replace("\n", "\n      "))
            if len(df) > n_list:
                print(f"      ... and {len(df) - n_list} more")


def write_log(con, season, found, remaining, applied):
    con.execute("""
        CREATE TABLE IF NOT EXISTS DataQualityLog (
            RunAt TIMESTAMP, Season VARCHAR, CheckName VARCHAR,
            Found INTEGER, Remaining INTEGER, Applied BOOLEAN)
    """)
    now = datetime.now()
    for name in CHECK_ORDER:
        con.execute("INSERT INTO DataQualityLog VALUES (?, ?, ?, ?, ?, ?)",
                    [now, season, name, len(found.get(name, [])),
                     len(remaining.get(name, [])), applied])


# ── Main ─────────────────────────────────────────────────────
def audit(connect, seasons=None, n_list=10, apply=False, log=False, local_db=None, days=None):
    con = connect()
    have = con.execute("""
        SELECT Season, COUNT(*) AS games, COUNT(HomeScore) AS scored,
               MIN(GameDate) AS first, MAX(GameDate) AS last
        FROM Games WHERE GameType <> 'Preseason'
        GROUP BY Season ORDER BY Season
    """).df()
    print("\n== Seasons in Games (non-preseason) ==")
    print(have.to_string(index=False))
    absent = [s for s in MODEL_SEASONS if s not in set(have["Season"])]
    if absent:
        print(f"  Not in DB: {', '.join(absent)}  (2023-24 is optional: it only gives "
              "Elo/priors a warm start; seed with seed_season.py --season 2023-24)")

    seasons = seasons or [s for s in have["Season"] if s in MODEL_SEASONS]
    teams = con.execute("SELECT TeamID, Abbreviation FROM Teams").df()
    abbr = dict(zip(teams["TeamID"], teams["Abbreviation"].str.upper()))
    by_abbrev = {v: k for k, v in abbr.items()}
    summary, remaining_total = [], 0

    for season in seasons:
        print(f"\n{'=' * 64}\nSEASON {season}\n{'=' * 64}")
        y0 = int(season[:4])
        start, end = date(y0, 9, 20), min(date(y0 + 1, 6, 30), date.today() - timedelta(days=1))
        if days:
            start = max(start, date.today() - timedelta(days=days))
        if start > end:
            print("  (no dates to check in this window)")
            continue
        window = (start.isoformat(), end.isoformat())
        print(f"  Fetching NHL results {start} -> {end} ...")
        nhl = nhl_finals(start, end)
        print(f"  NHL final games: {len(nhl)}\n")

        found = run_checks(con, season, nhl, abbr, window)
        print_report(found, n_list)
        remaining = found
        if apply and any(len(found[k]) for k in CHECK_ORDER if k not in REPORT_ONLY):
            print(f"\n  Applying fixes for {season}...")
            con = apply_fixes(con, connect, season, found, by_abbrev, local_db,
                              lambda c: run_checks(c, season, nhl, abbr, window))
            remaining = run_checks(con, season, nhl, abbr, window)
            print(f"\n  After fixes:")
            print_report(remaining, min(n_list, 5))
        if log:
            write_log(con, season, found, remaining, apply)
        left = sum(len(remaining[k]) for k in CHECK_ORDER)
        remaining_total += left
        row = {"season": season}
        for k in CHECK_ORDER:
            row[k] = (f"{len(found[k])}->{len(remaining[k])}" if apply else len(found[k]))
        summary.append(row)

    print(f"\n{'=' * 64}\nSUMMARY{'  (found->remaining)' if apply else ''}\n{'=' * 64}")
    print(pd.DataFrame(summary).set_index("season").T.to_string())
    if not apply and remaining_total:
        print("\nRe-run with --apply to fix (duplicates are report-only).")
    con.close()
    return remaining_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="season, e.g. 2026-27 (repeatable)")
    ap.add_argument("--list", type=int, default=10, help="examples shown per issue")
    ap.add_argument("--apply", action="store_true", help="fix what can be fixed, then re-check")
    ap.add_argument("--log", action="store_true", help="record results in DataQualityLog")
    ap.add_argument("--days", type=int, default=None,
                    help="only check games from the last N days (fast nightly run)")
    ap.add_argument("--local-db", dest="local_db", default=None,
                    help="use a local DuckDB file instead of MotherDuck (testing)")
    args = ap.parse_args()

    if args.local_db:
        connect = lambda: duckdb.connect(args.local_db)
    else:
        from db_connection import get_connection
        connect = get_connection
    left = audit(connect, args.season, args.list, args.apply, args.log, args.local_db, args.days)
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
