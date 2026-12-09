"""
playoff_logic.py — playoff bracket, series odds and playoff race.

Shared by the Streamlit app (app.py) and the Flask site (web/server.py) so the
Playoffs page works the same in both. Rules are summarized in
web/PLAYOFF_RULES.md.
"""

import pandas as pd
import requests

PLAYOFF_SEASONS = {"2025-26": "2026 Playoffs", "2026-27": "2027 Playoffs"}
DEFAULT_PLAYOFF_SEASON = "2025-26"   # switch to "2026-27" once the 2027 playoffs start
RACE_SEASON = "2026-27"              # season whose live standings feed the playoff race
GAMES_PER_SEASON = 84                # 2026-27 schedule (was 82 through 2025-26)

ROUND_NAMES = {1: "First Round", 2: "Second Round", 3: "Conference Final", 4: "Stanley Cup Final"}

# NHL standings clinch letters (clinchIndicator in the NHL API standings feed)
CLINCH_LEGEND = {
    "p": "Clinched Presidents' Trophy", "z": "Clinched conference",
    "y": "Clinched division", "x": "Clinched playoff spot", "e": "Eliminated",
}


# ── Series odds ───────────────────────────────────────────────
def series_win_prob(wins_a, wins_b, game_num, p_home, p_away):
    """P(home-ice team wins the series). It hosts games 1, 2, 5 and 7."""
    if wins_a >= 4:
        return 1.0
    if wins_b >= 4:
        return 0.0
    a_at_home = game_num in (1, 2, 5, 7)
    p = p_home if a_at_home else p_away
    return (p * series_win_prob(wins_a + 1, wins_b, game_num + 1, p_home, p_away) +
            (1 - p) * series_win_prob(wins_a, wins_b + 1, game_num + 1, p_home, p_away))


def series_odds(hi_s, opp_s, hi_wins=0, opp_wins=0):
    """P(home-ice team wins) from points % and shot share (xGF%, else goal share)."""
    if hi_wins >= 4 or opp_wins >= 4:
        return 1.0 if hi_wins >= 4 else 0.0
    HOME_ICE_BONUS = 0.04
    adj = (hi_s["pt_pct"] - opp_s["pt_pct"]) * 0.25 + (hi_s["share"] - opp_s["share"]) * 0.15
    adj = max(-0.20, min(0.20, adj))
    p_home = min(0.82, max(0.18, 0.5 + adj + HOME_ICE_BONUS))
    p_away = min(0.82, max(0.18, 0.5 + adj - HOME_ICE_BONUS))
    return series_win_prob(hi_wins, opp_wins, hi_wins + opp_wins + 1, p_home, p_away)


# ── Bracket from the Games table ──────────────────────────────
def playoff_games_sql(season):
    return f"""
        SELECT g.GameID, g.GameDate,
            t1.TeamName AS Away, t1.TeamID AS AwayID,
            t2.TeamName AS Home, t2.TeamID AS HomeID,
            g.AwayScore, g.HomeScore,
            t3.TeamName AS Winner, t3.TeamID AS WinnerID, g.OvertimeFlag,
            LEAST(t1.TeamID, t2.TeamID) AS T1ID, GREATEST(t1.TeamID, t2.TeamID) AS T2ID
        FROM Games g
        JOIN Teams t1 ON g.AwayTeamID = t1.TeamID
        JOIN Teams t2 ON g.HomeTeamID = t2.TeamID
        LEFT JOIN Teams t3 ON g.WinnerTeamID = t3.TeamID
        WHERE g.GameType = 'Playoffs' AND g.Season = '{season}'
        ORDER BY g.GameDate
    """


def strength_sql(season):
    return f"""
        SELECT ts.TeamID, t.Conference, ts.Point_Pct, ts.xGF_Pct, ts.GF, ts.GA
        FROM TeamStandings ts JOIN Teams t ON ts.TeamID = t.TeamID
        WHERE ts.Season = '{season}'
    """


def team_strength(df):
    """{TeamID: {conf, pt_pct, share}} from strength_sql() rows."""
    strength = {}
    for _, r in df.iterrows():
        if pd.notna(r["xGF_Pct"]):
            share = float(r["xGF_Pct"]) / 100
        elif pd.notna(r["GF"]) and pd.notna(r["GA"]) and (r["GF"] + r["GA"]):
            share = float(r["GF"]) / float(r["GF"] + r["GA"])
        else:
            share = 0.5
        strength[int(r["TeamID"])] = {"conf": r["Conference"], "share": share,
                                      "pt_pct": float(r["Point_Pct"]) if pd.notna(r["Point_Pct"]) else 0.5}
    return strength


def build_bracket(playoff_df, strength):
    """Every playoff series grouped by round: [{round, name, series: [...]}]. [] if none."""
    if playoff_df is None or playoff_df.empty:
        return []
    series_map = {}
    for _, game in playoff_df.iterrows():
        series_map.setdefault((int(game["T1ID"]), int(game["T2ID"])), []).append(game)

    # A series' round = 1 + the latest round either team already played.
    team_round = {}
    series_list = []
    for _, games in sorted(series_map.items(), key=lambda kv: min(g["GameDate"] for g in kv[1])):
        gs = sorted(games, key=lambda g: g["GameDate"])
        g1 = gs[0]
        hi_id, opp_id = int(g1["HomeID"]), int(g1["AwayID"])
        rnd = 1 + max(team_round.get(hi_id, 0), team_round.get(opp_id, 0))
        team_round[hi_id] = team_round[opp_id] = rnd
        hi_wins = sum(1 for g in gs if pd.notna(g["WinnerID"]) and int(g["WinnerID"]) == hi_id)
        opp_wins = sum(1 for g in gs if pd.notna(g["WinnerID"]) and int(g["WinnerID"]) == opp_id)
        default = {"pt_pct": 0.5, "share": 0.5, "conf": None}
        hi_s, opp_s = strength.get(hi_id, default), strength.get(opp_id, default)
        wp = series_odds(hi_s, opp_s, hi_wins, opp_wins)

        game_log = []
        for i, g in enumerate(gs, 1):
            played = pd.notna(g["HomeScore"])
            game_log.append({
                "game": f"G{i}", "date": str(g["GameDate"])[:10], "away": g["Away"], "home": g["Home"],
                "score": (f"{int(g['AwayScore'])}–{int(g['HomeScore'])}{' (OT)' if g['OvertimeFlag'] else ''}"
                          if played else "—"),
                "winner": (g["Winner"] or "—") if played else "Pending",
            })
        over = hi_wins == 4 or opp_wins == 4
        series_list.append({
            "round": rnd,
            "conf": hi_s["conf"] if hi_s["conf"] == opp_s["conf"] else "Final",
            "home_ice_name": g1["Home"], "opp_name": g1["Away"],
            "hi_wins": hi_wins, "opp_wins": opp_wins,
            "win_prob_hi": round(wp, 4), "win_prob_opp": round(1 - wp, 4),
            "series_over": over,
            "winner": (g1["Home"] if hi_wins == 4 else g1["Away"]) if over else None,
            "games": game_log,
        })

    rounds = []
    for rnd in sorted({s["round"] for s in series_list}):
        ss = sorted((s for s in series_list if s["round"] == rnd), key=lambda s: str(s["conf"]))
        rounds.append({"round": rnd, "name": ROUND_NAMES.get(rnd, f"Round {rnd}"), "series": ss})
    return rounds


# ── Playoff race from the live NHL standings ──────────────────
def fetch_standings():
    r = requests.get("https://api-web.nhle.com/v1/standings/now", timeout=15)
    r.raise_for_status()
    return r.json()["standings"]


def build_race(feed, games_per_season=GAMES_PER_SEASON):
    """Current playoff picture from the NHL standings feed.

    The feed's divisionSequence / wildcardSequence already apply the NHL
    tiebreakers, and clinchIndicator carries the official clinch letters, so
    neither is recomputed here. Format: top 3 in each division + 2 wild cards per
    conference; the division winner with the better record plays WC2, the other
    plays WC1; 2nd vs 3rd in each division.
    """
    rows = []
    for t in feed:
        gp, pts = t["gamesPlayed"], t["points"]
        left = max(games_per_season - gp, 0)
        gf, ga = t["goalFor"], t["goalAgainst"]
        rows.append({
            "team": t["teamName"]["default"], "abbr": t["teamAbbrev"]["default"],
            "conf": t["conferenceName"], "div": t["divisionName"],
            "div_rank": t["divisionSequence"], "conf_rank": t["conferenceSequence"],
            "wc_rank": t["wildcardSequence"],
            "gp": gp, "w": t["wins"], "l": t["losses"], "otl": t["otLosses"], "pts": pts,
            "pt_pct": round(t["pointPctg"] * 100, 1), "rw": t["regulationWins"],
            "row": t["regulationPlusOtWins"], "gd": t["goalDifferential"],
            "l10": f"{t['l10Wins']}-{t['l10Losses']}-{t['l10OtLosses']}",
            "streak": f"{t.get('streakCode', '')}{t.get('streakCount', '')}",
            "clinch": t.get("clinchIndicator"),
            "games_left": left, "max_pts": pts + 2 * left,
            "_strength": {"pt_pct": t["pointPctg"], "share": gf / (gf + ga) if gf + ga else 0.5},
        })

    def matchup(hi, opp, label):
        p = series_odds(hi["_strength"], opp["_strength"])
        return {"label": label, "hi": hi["team"], "hi_seed": hi["seed"], "opp": opp["team"],
                "opp_seed": opp["seed"], "win_prob_hi": round(p, 4), "win_prob_opp": round(1 - p, 4)}

    def public(r):
        return {k: v for k, v in r.items() if not k.startswith("_")}

    conferences = []
    for conf in ("Eastern", "Western"):
        ct = [r for r in rows if r["conf"] == conf]
        for r in ct:
            if r["div_rank"] <= 3:
                r["seed"], r["in"] = f"{r['div'][0]}{r['div_rank']}", True
            elif r["wc_rank"] in (1, 2):
                r["seed"], r["in"] = f"WC{r['wc_rank']}", True
            else:
                r["seed"], r["in"] = "", False
        wild = sorted((r for r in ct if r["div_rank"] > 3), key=lambda r: r["wc_rank"])
        wc = {r["wc_rank"]: r for r in wild}
        # Points vs the cut line: WC holders vs the first team out, chasers vs WC2
        for r in wild:
            ref = wc.get(3) if r["in"] else wc.get(2)
            r["vs_line"] = r["pts"] - ref["pts"] if ref else None

        winners = sorted((r for r in ct if r["div_rank"] == 1), key=lambda r: r["conf_rank"])
        bracket = []
        for i, w in enumerate(winners):
            opp = wc.get(2 if i == 0 else 1)
            div = [r for r in ct if r["div"] == w["div"]]
            second = next((r for r in div if r["div_rank"] == 2), None)
            third = next((r for r in div if r["div_rank"] == 3), None)
            pairs = []
            if opp:
                pairs.append(matchup(w, opp, f"{w['div']} winner vs wild card"))
            if second and third:
                pairs.append(matchup(second, third, f"{w['div']} 2 vs 3"))
            bracket.append({"division": w["div"], "series": pairs})

        conferences.append({
            "name": conf,
            "bracket": bracket,
            "divisions": [{"name": d, "teams": [public(r) for r in sorted(
                (r for r in ct if r["div"] == d and r["div_rank"] <= 3), key=lambda r: r["div_rank"])]}
                for d in sorted({r["div"] for r in ct})],
            "wildcard": [public(r) for r in wild],
        })
    return {"as_of": feed[0].get("date") if feed else None,
            "games_per_season": games_per_season, "conferences": conferences}
