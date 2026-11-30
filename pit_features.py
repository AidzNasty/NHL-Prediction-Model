"""
pit_features.py
----------------
Point-in-time (leak-free) team features for NHL game prediction.

Every feature for a given game is computed using ONLY games that were
completed STRICTLY BEFORE that game's date. This eliminates the target
leakage in the old model, which described every game — October through
April — with a single end-of-season TeamStandings snapshot.

Data reality (verified against MotherDuck 2026-07):
  - TeamStandings holds only season-FINAL aggregates (no date column),
    so advanced stats (CF%, xGF%, HDCF%, PDO ...) CANNOT be made
    point-in-time and are intentionally excluded here.
  - GameStats is box score only, but it has per-team Shots, which we use
    for shot share (a stable, Corsi-like strength signal). Missing shot
    rows are tolerated: a team's shot features simply lean on its prior.

v2 (2026-11) — fixing the early-season / low-confidence collapse:
  Walk-forward analysis showed the v1 model was worst in Oct–Dec and on
  <55% picks. Its season-to-date stats (record, GF/GA, home/road splits)
  are computed from a handful of games, and the tree ensemble overfit that
  noise. v2 adds:
    * SHRINKAGE: season-to-date points%, goal diff and shot share are
      blended with the team's PRIOR-season level (known before the season,
      so leak-free) using SHRINK_GAMES pseudo-games. Day 1 = last season,
      game 40 = mostly this season.
    * SHOT SHARE: SF / (SF + SA) — season-to-date (shrunk) and last-10.
    * EXPONENTIALLY-WEIGHTED FORM that carries ACROSS seasons (half-life
      EW_HALFLIFE games) for goal diff and shot share, so there is no
      reset-to-zero on opening night.
    * Elo retuned (K 6 -> 8, between-season regression 0.30 -> 0.50).
    * b2b is derived from rest days (identically in training and live),
      not the Games.*IsBackToBack columns, which are not populated for
      every season.
  All v1 feature columns are still produced (diagnostics + score/OT models
  use them); the winner model uses the compact WINNER_FEATURES subset.

Public API:
  load_games(con)                 -> chronological completed-games DataFrame
  build_feature_table(games_df)   -> (X, meta) leak-free feature table
  compute_live_elo(games_df)      -> live state usable for TODAY's games
  build_live_feature_row(...)     -> ONE feature dict for an upcoming game
  WINNER_FEATURES                 -> columns used by the winner model

Run directly for a sanity check:
    python pit_features.py
"""

from collections import deque, defaultdict
import numpy as np
import pandas as pd

# ── Elo configuration ─────────────────────────────────────────
ELO_BASE          = 1500.0
ELO_K             = 8.0     # per-game update (walk-forward tuned)
ELO_HOME_ADV      = 50.0    # ~ home-ice edge in Elo points
ELO_SEASON_REGRESS= 0.50    # fraction pulled back to mean between seasons
ELO_MOV           = True    # margin-of-victory multiplier (538-style)

ROLL_WINDOW       = 10

# ── v2 stabilisation configuration ────────────────────────────
SHRINK_GAMES      = 10.0    # pseudo-games of prior-season weight
PRIOR_CARRY       = 0.67    # prior-season level is regressed 1/3 to the mean
EW_HALFLIFE       = 10.0    # games; exponentially-weighted form across seasons
LEAGUE_GF         = 3.05

# Compact, low-noise feature set for the winner (home win prob) model.
# Selected by walk-forward validation on 2024-25 .. 2026-27.
WINNER_FEATURES = [
    "elo_diff",
    "rest_diff", "b2b_diff",
    "shr_pts_pct_diff", "shr_goal_diff_diff", "shr_shot_share_diff",
    "ew_goal_diff_diff", "ew_shot_share_diff",
    "roll10_goal_diff_diff", "roll10_shot_share_diff",
]


def load_games(con):
    """
    All completed games (regular + playoff) in strict chronological order.
    Playoffs included for Elo continuity but flagged. Shots come from
    GameStats when present (NULL otherwise).
    """
    df = con.execute("""
        WITH shots AS (
            SELECT GameID, TeamID, MAX(Shots) AS Shots
            FROM GameStats
            GROUP BY GameID, TeamID
        )
        SELECT
            g.GameID,
            g.Season,
            g.GameDate,
            g.HomeTeamID,
            g.AwayTeamID,
            g.HomeScore,
            g.AwayScore,
            COALESCE(g.OvertimeFlag, FALSE)     AS OvertimeFlag,
            COALESCE(g.HomeIsBackToBack, FALSE) AS HomeIsBackToBack,
            COALESCE(g.AwayIsBackToBack, FALSE) AS AwayIsBackToBack,
            CASE WHEN g.GameType = 'Playoffs' THEN 1 ELSE 0 END AS IsPlayoff,
            hs.Shots AS HomeShots,
            aws.Shots AS AwayShots
        FROM Games g
        LEFT JOIN shots hs  ON hs.GameID  = g.GameID AND hs.TeamID  = g.HomeTeamID
        LEFT JOIN shots aws ON aws.GameID = g.GameID AND aws.TeamID = g.AwayTeamID
        WHERE g.HomeScore IS NOT NULL
          AND g.AwayScore IS NOT NULL
          AND g.Season IN ('2023-24', '2024-25', '2025-26', '2026-27')
          AND g.GameType <> 'Preseason'
        ORDER BY g.GameDate ASC, g.GameID ASC
    """).df()
    df["GameDate"] = pd.to_datetime(df["GameDate"])
    return df


def _valid_shots(sf, sa):
    """True when both teams' shot counts look like a real box score."""
    try:
        sf, sa = float(sf), float(sa)
    except (TypeError, ValueError):
        return False
    return np.isfinite(sf) and np.isfinite(sa) and sf > 0 and sa > 0


# ── Per-team running accumulators ─────────────────────────────
class _TeamAcc:
    """Season-to-date + rolling accumulators for one team."""
    __slots__ = ("gp", "wins", "otl", "gf", "ga",
                 "home_gp", "home_w", "away_gp", "away_w",
                 "roll_win", "roll_gd", "roll_ss",
                 "sf", "sa", "shot_gp", "last_date", "prior")

    def __init__(self, prior=None):
        self.gp = 0
        self.wins = 0      # total wins (incl. OT/SO)
        self.otl = 0       # overtime/shootout losses (worth 1 pt)
        self.gf = 0
        self.ga = 0
        self.home_gp = 0
        self.home_w = 0
        self.away_gp = 0
        self.away_w = 0
        self.roll_win = deque(maxlen=ROLL_WINDOW)
        self.roll_gd  = deque(maxlen=ROLL_WINDOW)
        self.roll_ss  = deque(maxlen=ROLL_WINDOW)
        self.sf = 0.0
        self.sa = 0.0
        self.shot_gp = 0
        self.last_date = None
        # prior-season level (pts_pct, goal_diff_pg, shot_share)
        self.prior = prior or {"pts_pct": 0.5, "goal_diff": 0.0, "shot_share": 0.5}

    # -- raw season-to-date snapshot BEFORE the current game is applied --
    def points_pct(self):
        if self.gp == 0:
            return 0.5
        return (2 * self.wins + self.otl) / (2 * self.gp)

    def win_pct(self):
        return self.wins / self.gp if self.gp else 0.5

    def gf_pg(self):
        return self.gf / self.gp if self.gp else 3.0

    def ga_pg(self):
        return self.ga / self.gp if self.gp else 3.0

    def goal_diff_pg(self):
        return (self.gf - self.ga) / self.gp if self.gp else 0.0

    def home_win_pct(self):
        return self.home_w / self.home_gp if self.home_gp else 0.5

    def away_win_pct(self):
        return self.away_w / self.away_gp if self.away_gp else 0.5

    def roll_win_pct(self):
        return float(np.mean(self.roll_win)) if self.roll_win else 0.5

    def roll_goal_diff(self):
        return float(np.mean(self.roll_gd)) if self.roll_gd else 0.0

    def roll_shot_share(self):
        return float(np.mean(self.roll_ss)) if self.roll_ss else 0.5

    def shot_share(self):
        return self.sf / (self.sf + self.sa) if self.shot_gp else 0.5

    # -- shrunk toward prior season (stable early in the year) --
    def shr_points_pct(self):
        pts = 2 * self.wins + self.otl
        return (pts / 2 + SHRINK_GAMES * self.prior["pts_pct"]) / (self.gp + SHRINK_GAMES)

    def shr_goal_diff(self):
        return ((self.gf - self.ga) + SHRINK_GAMES * self.prior["goal_diff"]) / (self.gp + SHRINK_GAMES)

    def shr_shot_share(self):
        return ((self.shot_share() * self.shot_gp) + SHRINK_GAMES * self.prior["shot_share"]) \
            / (self.shot_gp + SHRINK_GAMES)

    def rest_days(self, game_date):
        if self.last_date is None:
            return 3.0  # neutral season-opener rest
        d = (game_date - self.last_date).days
        return float(min(d, 14))  # cap long breaks

    def final_level(self):
        """Season-end level, regressed toward the mean -> next season's prior."""
        if self.gp == 0:
            return None
        ss = self.shot_share() if self.shot_gp else 0.5
        return {
            "pts_pct":    0.5 + PRIOR_CARRY * (self.points_pct() - 0.5),
            "goal_diff":  PRIOR_CARRY * self.goal_diff_pg(),
            "shot_share": 0.5 + PRIOR_CARRY * (ss - 0.5),
        }

    # -- update AFTER recording features --
    def update(self, is_home, gf, ga, won, ot_loss, game_date, sf=None, sa=None):
        self.gp += 1
        self.gf += gf
        self.ga += ga
        if won:
            self.wins += 1
        if ot_loss:
            self.otl += 1
        if is_home:
            self.home_gp += 1
            if won:
                self.home_w += 1
        else:
            self.away_gp += 1
            if won:
                self.away_w += 1
        self.roll_win.append(1 if won else 0)
        self.roll_gd.append(gf - ga)
        if _valid_shots(sf, sa):
            self.sf += float(sf)
            self.sa += float(sa)
            self.shot_gp += 1
            self.roll_ss.append(float(sf) / (float(sf) + float(sa)))
        self.last_date = game_date


class _EWForm:
    """Exponentially-weighted per-team form that carries across seasons."""
    __slots__ = ("gd", "ss")
    ALPHA = 1 - 0.5 ** (1 / EW_HALFLIFE)

    def __init__(self):
        self.gd = 0.0
        self.ss = 0.5

    def update(self, gf, ga, sf=None, sa=None):
        a = self.ALPHA
        self.gd += a * ((gf - ga) - self.gd)
        if _valid_shots(sf, sa):
            self.ss += a * (float(sf) / (float(sf) + float(sa)) - self.ss)


# ── Elo helpers ───────────────────────────────────────────────
def _elo_expected(r_home, r_away):
    """Expected home win prob including home-ice advantage."""
    return 1.0 / (1.0 + 10 ** (-((r_home + ELO_HOME_ADV) - r_away) / 400.0))

def _mov_multiplier(goal_margin, elo_diff):
    """FiveThirtyEight-style margin-of-victory multiplier (dampened)."""
    if not ELO_MOV:
        return 1.0
    margin = max(abs(goal_margin), 1)
    return np.log(margin + 1.0) * (2.2 / ((elo_diff * 0.001) + 2.2))


# ── League state: one chronological engine for train AND serve ─
class _LeagueState:
    """
    Holds Elo, per-(season, team) accumulators, cross-season EW form and
    prior-season levels. `snapshot()` reads features BEFORE a game;
    `apply()` folds the game's result in. Training and live prediction
    both drive this same object, so their features cannot drift apart.
    """

    def __init__(self):
        self.elo = defaultdict(lambda: ELO_BASE)
        self.accs = {}                         # (season, team_id) -> _TeamAcc
        self.ew = defaultdict(_EWForm)         # team_id -> _EWForm
        self.priors = {}                       # season -> {team_id: level}
        self.cur_season = None

    def _roll_season(self, season):
        if season == self.cur_season:
            return
        if self.cur_season is not None:
            for t in list(self.elo.keys()):
                self.elo[t] = ELO_BASE + (1 - ELO_SEASON_REGRESS) * (self.elo[t] - ELO_BASE)
            levels = {}
            for (s, t), acc in self.accs.items():
                if s == self.cur_season:
                    lvl = acc.final_level()
                    if lvl is not None:
                        levels[t] = lvl
            self.priors[season] = levels
        self.cur_season = season

    def acc(self, season, team_id):
        key = (season, int(team_id))
        if key not in self.accs:
            prior = self.priors.get(season, {}).get(int(team_id))
            self.accs[key] = _TeamAcc(prior)
        return self.accs[key]

    def snapshot(self, season, home_id, away_id, game_date, is_playoff):
        self._roll_season(season)
        return snapshot_features(
            self.acc(season, home_id), self.acc(season, away_id),
            self.elo[int(home_id)], self.elo[int(away_id)],
            self.ew[int(home_id)], self.ew[int(away_id)],
            game_date, is_playoff,
        )

    def apply(self, season, home_id, away_id, hs, as_, ot, game_date,
              home_shots=None, away_shots=None):
        self._roll_season(season)
        home_id, away_id = int(home_id), int(away_id)
        home_win = hs > as_
        r_home, r_away = self.elo[home_id], self.elo[away_id]
        exp = _elo_expected(r_home, r_away)

        home_acc = self.acc(season, home_id)
        away_acc = self.acc(season, away_id)
        home_acc.update(True,  hs, as_, home_win,      ot and not home_win, game_date,
                        home_shots, away_shots)
        away_acc.update(False, as_, hs, (not home_win), ot and home_win,     game_date,
                        away_shots, home_shots)
        self.ew[home_id].update(hs, as_, home_shots, away_shots)
        self.ew[away_id].update(as_, hs, away_shots, home_shots)

        mult  = _mov_multiplier(hs - as_, abs(r_home - r_away))
        delta = ELO_K * mult * ((1.0 if home_win else 0.0) - exp)
        self.elo[home_id] = r_home + delta
        self.elo[away_id] = r_away - delta


# ── Shared feature snapshot ───────────────────────────────────
# Single source of truth used by BOTH training (build_feature_table)
# and live prediction (build_live_feature_row).
def snapshot_features(home_acc, away_acc, r_home, r_away, home_ew, away_ew,
                      game_date, is_playoff):
    elo_home_prob = _elo_expected(r_home, r_away)
    h_rest = home_acc.rest_days(game_date)
    a_rest = away_acc.rest_days(game_date)
    h_b2b = 1 if h_rest == 1 else 0
    a_b2b = 1 if a_rest == 1 else 0
    return {
        # Elo
        "home_elo":            r_home,
        "away_elo":            r_away,
        "elo_diff":            r_home - r_away,
        "elo_home_prob":       elo_home_prob,
        # Season-to-date strength (raw)
        "home_pts_pct":        home_acc.points_pct(),
        "away_pts_pct":        away_acc.points_pct(),
        "pts_pct_diff":        home_acc.points_pct() - away_acc.points_pct(),
        "home_win_pct":        home_acc.win_pct(),
        "away_win_pct":        away_acc.win_pct(),
        # Scoring (raw)
        "home_gf_pg":          home_acc.gf_pg(),
        "home_ga_pg":          home_acc.ga_pg(),
        "away_gf_pg":          away_acc.gf_pg(),
        "away_ga_pg":          away_acc.ga_pg(),
        "home_goal_diff_pg":   home_acc.goal_diff_pg(),
        "away_goal_diff_pg":   away_acc.goal_diff_pg(),
        "goal_diff_pg_diff":   home_acc.goal_diff_pg() - away_acc.goal_diff_pg(),
        # Matchup-specific offense/defense edges
        "home_off_vs_away_def": home_acc.gf_pg() - away_acc.ga_pg(),
        "away_off_vs_home_def": away_acc.gf_pg() - home_acc.ga_pg(),
        # Venue splits (home team's home record vs away team's road record)
        "home_home_win_pct":   home_acc.home_win_pct(),
        "away_away_win_pct":   away_acc.away_win_pct(),
        "venue_split_diff":    home_acc.home_win_pct() - away_acc.away_win_pct(),
        # Rolling last-10 form
        "home_roll10_win_pct": home_acc.roll_win_pct(),
        "away_roll10_win_pct": away_acc.roll_win_pct(),
        "roll10_win_pct_diff": home_acc.roll_win_pct() - away_acc.roll_win_pct(),
        "home_roll10_goal_diff": home_acc.roll_goal_diff(),
        "away_roll10_goal_diff": away_acc.roll_goal_diff(),
        "roll10_goal_diff_diff": home_acc.roll_goal_diff() - away_acc.roll_goal_diff(),
        # v2: shot share (season-to-date raw + last-10)
        "home_shot_share":     home_acc.shot_share(),
        "away_shot_share":     away_acc.shot_share(),
        "roll10_shot_share_diff": home_acc.roll_shot_share() - away_acc.roll_shot_share(),
        # v2: shrunk toward prior season (stable early season)
        "home_shr_pts_pct":    home_acc.shr_points_pct(),
        "away_shr_pts_pct":    away_acc.shr_points_pct(),
        "shr_pts_pct_diff":    home_acc.shr_points_pct() - away_acc.shr_points_pct(),
        "shr_goal_diff_diff":  home_acc.shr_goal_diff() - away_acc.shr_goal_diff(),
        "shr_shot_share_diff": home_acc.shr_shot_share() - away_acc.shr_shot_share(),
        # v2: exponentially-weighted form (carries across seasons)
        "ew_goal_diff_diff":   home_ew.gd - away_ew.gd,
        "ew_shot_share_diff":  home_ew.ss - away_ew.ss,
        # Rest / fatigue (b2b derived from rest days -> identical train/serve)
        "home_rest_days":      h_rest,
        "away_rest_days":      a_rest,
        "rest_diff":           h_rest - a_rest,
        "home_is_b2b":         h_b2b,
        "away_is_b2b":         a_b2b,
        "b2b_diff":            h_b2b - a_b2b,
        # Sample-size / early-season context
        "home_gp":             home_acc.gp,
        "away_gp":             away_acc.gp,
        "min_gp":              min(home_acc.gp, away_acc.gp),
        "is_playoff":          int(is_playoff),
    }


def _shots(g, col):
    v = getattr(g, col, None)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def build_feature_table(games_df):
    """
    Single chronological pass. For each game, snapshot leak-free features
    (state BEFORE the game), then update the league state with the result.

    Returns:
        X    : DataFrame of features (one row per game, same order as input)
        meta : DataFrame with GameID, GameDate, Season, IsPlayoff,
               home/away ids, and y_home_win target
    """
    state = _LeagueState()
    rows, meta_rows = [], []

    for g in games_df.itertuples(index=False):
        hs, as_ = int(g.HomeScore), int(g.AwayScore)
        ot = bool(g.OvertimeFlag)
        rows.append(state.snapshot(g.Season, g.HomeTeamID, g.AwayTeamID,
                                   g.GameDate, int(g.IsPlayoff)))
        meta_rows.append({
            "GameID":    int(g.GameID),
            "GameDate":  g.GameDate,
            "Season":    g.Season,
            "IsPlayoff": int(g.IsPlayoff),
            "HomeTeamID": int(g.HomeTeamID),
            "AwayTeamID": int(g.AwayTeamID),
            "HomeScore": hs,
            "AwayScore": as_,
            "OvertimeFlag": int(ot),
            "y_home_win": int(hs > as_),
        })
        state.apply(g.Season, g.HomeTeamID, g.AwayTeamID, hs, as_, ot, g.GameDate,
                    _shots(g, "HomeShots"), _shots(g, "AwayShots"))

    X = pd.DataFrame(rows).astype(float)
    meta = pd.DataFrame(meta_rows)
    return X, meta


def compute_live_elo(games_df):
    """
    Process all completed games and return the live league state for
    predicting TODAY's games: (state, state.accs, current_season).
    (Name kept for backward compatibility.)
    """
    state = _LeagueState()
    for g in games_df.itertuples(index=False):
        state.apply(g.Season, g.HomeTeamID, g.AwayTeamID,
                    int(g.HomeScore), int(g.AwayScore), bool(g.OvertimeFlag),
                    g.GameDate, _shots(g, "HomeShots"), _shots(g, "AwayShots"))
    return state, state.accs, state.cur_season


def build_live_feature_row(state, accs, season, home_id, away_id, game_date,
                           home_b2b=False, away_b2b=False, is_playoff=False):
    """
    Build ONE feature dict for an upcoming game from the live state returned
    by compute_live_elo(). Uses the same snapshot path as training.

    home_b2b / away_b2b are accepted for interface compatibility; b2b is
    derived from rest days so it matches how training rows were built.
    If `season` is a new season not yet seen in results (opening night),
    the state rolls over (Elo regression + prior-season levels) first.
    """
    gdate = pd.to_datetime(game_date)
    return state.snapshot(season, home_id, away_id, gdate, is_playoff)


# ── Sanity check ──────────────────────────────────────────────
if __name__ == "__main__":
    from db_features import get_connection
    print("Connecting to MotherDuck...")
    con = get_connection()
    games = load_games(con)
    print(f"  Loaded {len(games)} completed games "
          f"({games['GameDate'].min().date()} -> {games['GameDate'].max().date()})")
    cov = games.groupby("Season").apply(
        lambda d: (d["HomeShots"].notna() & d["AwayShots"].notna()).mean())
    print("  Shot coverage (GameStats) by season:")
    for s, v in cov.items():
        print(f"    {s}: {v:.0%}")

    X, meta = build_feature_table(games)
    print(f"  Built feature table: {X.shape[0]} rows x {X.shape[1]} features")
    print(f"  Home win rate (target): {meta['y_home_win'].mean():.3f}")

    reg = meta[meta["IsPlayoff"] == 0]
    reg_X = X.loc[reg.index]
    elo_pick_home = (reg_X["elo_home_prob"] >= 0.5).astype(int)
    elo_acc = (elo_pick_home.values == reg["y_home_win"].values).mean()
    print(f"\n  Leak-free baselines (regular season):")
    print(f"    Always-home : {reg['y_home_win'].mean():.3f}")
    print(f"    Elo pick    : {elo_acc:.3f}")

    state, accs, season = compute_live_elo(games)
    teams = con.execute("SELECT TeamID, TeamName FROM Teams").df().set_index("TeamID")["TeamName"].to_dict()
    ranked = sorted(state.elo.items(), key=lambda kv: kv[1], reverse=True)
    print(f"\n  Top 5 Elo (through {season}):")
    for tid, r in ranked[:5]:
        print(f"    {teams.get(tid, tid):24} {r:.0f}")
    print(f"  Bottom 5 Elo:")
    for tid, r in ranked[-5:]:
        print(f"    {teams.get(tid, tid):24} {r:.0f}")
    con.close()
    print("\nDONE")
