"""
app.py — NHL Prediction Model Dashboard
Run: streamlit run app.py
"""

import os
import html
import pickle
import duckdb
import pandas as pd
import numpy as np
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

import playoff_logic as pl

load_dotenv()

# Game dates are stored in Eastern time; the host server runs on UTC,
# which rolls over to tomorrow at 8 PM ET.
def today_et():
    return datetime.now(ZoneInfo("America/New_York")).date()

# Support both local .env and Streamlit Cloud secrets
def get_token():
    # Try Streamlit secrets first (deployed)
    try:
        return st.secrets["MOTHERDUCK_TOKEN"], st.secrets.get("MOTHERDUCK_DB", "my_db")
    except:
        pass
    # Fall back to .env (local)
    return os.getenv("MOTHERDUCK_TOKEN"), os.getenv("MOTHERDUCK_DB", "my_db")

TOKEN, DB = get_token()

# -- Page config -----------------------------------------------
st.set_page_config(
    page_title="NHL Predictions",
    page_icon="🏒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500;600&display=swap');

:root {
    --cyan:  #00B4D8;
    --dark:  #0A0E1A;
    --card:  #111827;
    --border:#1F2937;
    --text:  #F9FAFB;
    --muted: #9CA3AF;
}

.stApp { background-color: var(--dark); color: var(--text); }

section[data-testid="stSidebar"] label p { color: #E5E7EB !important; }
div[data-testid="stCaptionContainer"] { color: #9CA3AF !important; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1628 0%, #0A0E1A 100%);
    border-right: 1px solid var(--border);
}

h1 { font-family: 'Bebas Neue', cursive !important;
     color: #00B4D8 !important; font-size: 2.8rem !important;
     letter-spacing: 3px !important; }
h2 { font-family: 'Bebas Neue', cursive !important;
     color: #F9FAFB !important; font-size: 1.6rem !important; }
h3 { font-family: 'Bebas Neue', cursive !important;
     color: #9CA3AF !important; font-size: 1.2rem !important; }

div[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 16px;
}
div[data-testid="stMetricValue"] { color: #00B4D8 !important; font-family: 'Bebas Neue', cursive !important; font-size: 2rem !important; }
div[data-testid="stMetricLabel"] { color: #9CA3AF !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 1px; }

div[data-testid="stDataFrame"] { background: #111827; border-radius: 8px; }

.stRadio > label { color: #9CA3AF !important; }
.stSelectbox > label { color: #9CA3AF !important; }

/* Selectbox selected value — target baseweb select directly */
[data-baseweb="select"] * { color: #000000 !important; }
[data-baseweb="select"] input { color: #000000 !important; }
/* Dropdown options list */
[data-baseweb="menu"] * { color: #000000 !important; }
[data-baseweb="popover"] * { color: #000000 !important; }

/* ── Today: summary, slate, game cards ── */
.today-summary { display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px; color:#9CA3AF; font-size:14px; margin:4px 0 12px; }
.today-summary b { color:#F9FAFB; }
.slate { width:100%; border-collapse:collapse; background:#111827; border:1px solid #1F2937; border-radius:12px; margin-bottom:22px; font-size:14px; }
.slate th { text-align:left; font-size:11px; font-weight:500; text-transform:uppercase; letter-spacing:1px; color:#6B7280; padding:10px 12px; border:0; border-bottom:1px solid #1F2937; }
.slate td { padding:10px 12px; border:0; border-bottom:1px solid #1F2937; white-space:nowrap; }
.slate tr:last-child td { border-bottom:0; }
.slate tbody tr:hover { background:rgba(0,180,216,0.08); }
.slate a { color:#F9FAFB !important; text-decoration:none !important; }
.slate .t { color:#9CA3AF; font-family:monospace; font-size:12.5px; }
.slate .pk { font-family:'Bebas Neue',cursive; font-size:20px; letter-spacing:1px; }
.slate .pk small { font-family:monospace; font-size:12px; color:#9CA3AF; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; vertical-align:0; }
.tier { font-size:11.5px; font-weight:600; padding:3px 9px; border-radius:999px; white-space:nowrap; }
.tier.high { background:rgba(16,185,129,0.16); color:#6EE7B7; }
.tier.med  { background:rgba(245,158,11,0.16); color:#FCD34D; }
.tier.low  { background:rgba(156,163,175,0.14); color:#9CA3AF; }
.gc-when { display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px; color:#9CA3AF; font-size:13px; }
.gc-badge { font-size:11px; padding:3px 10px; border-radius:999px; border:1px solid rgba(245,158,11,0.4); color:#FCD34D; margin-left:6px; }
.gc-teams { display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:12px; margin:16px 0 12px; text-align:center; }
.gc-team { padding:12px 8px; border-radius:10px; border:1px solid transparent; }
.gc-team .sc { color:#F9FAFB; }
.gc-team .nm { font-weight:600; font-size:15px; }
.gc-team .meta { font-size:12px; color:#6B7280; }
.gc-team .sc { font-family:'Bebas Neue',cursive; font-size:52px; line-height:1; }
.gc-at { font-size:11px; text-transform:uppercase; letter-spacing:1px; color:#6B7280; line-height:1.5; }
.w { color:#10B981; } .l { color:#EF4444; }
.pick-line { font-size:15px; color:#9CA3AF; }
.pick-line b { color:#F9FAFB; }
.split { display:flex; height:10px; border-radius:999px; overflow:hidden; margin:8px 0 4px; background:#1F2937; }
.split span + span { border-left:2px solid #0A0E1A; }
.split-lbl { display:flex; justify-content:space-between; font-size:12px; color:#9CA3AF; }
.edges-t { font-size:11px; text-transform:uppercase; letter-spacing:1px; color:#9CA3AF; margin:16px 0 2px; }
.edge { display:flex; align-items:center; gap:10px; padding:8px 0; border-top:1px solid #1F2937; font-size:14px; }
.edge .tx { flex:1; min-width:0; }
.edge .dt { color:#6B7280; font-size:12.5px; }
.etag { font-size:11.5px; font-weight:600; padding:2px 10px; border-radius:999px; white-space:nowrap; border:1px solid; }
.etag.even { color:#9CA3AF; border-color:#374151; }
.result { margin-top:12px; padding:10px 14px; border-radius:10px; font-size:13px; }
.result.ok { background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.4); color:#A7F3D0; }
.result.bad { background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.4); color:#FECACA; }

/* ── Playoffs ── */
.champ { border:1px solid; border-radius:12px; padding:14px 18px; font-size:17px; margin-bottom:6px; }
.sr-head { display:flex; justify-content:space-between; color:#9CA3AF; font-size:13px; margin-bottom:6px; }
.sr { display:flex; align-items:center; gap:8px; padding:6px 0; font-size:15px; }
.sr .nm { flex:1; font-weight:500; }
.sr .od { font-family:monospace; font-size:12.5px; color:#9CA3AF; }
.sr .wn { font-family:'Bebas Neue',cursive; font-size:28px; min-width:20px; text-align:right; }
.sr.lost { opacity:.55; }
.seed { font-family:monospace; font-size:11px; color:#6B7280; min-width:32px; }
.race-x { display:grid; gap:6px; font-size:13.5px; color:#9CA3AF; background:#111827; border:1px solid #1F2937; border-radius:10px; padding:12px 16px; margin-bottom:8px; }
.race-x b { color:#F9FAFB; }
.clinch { display:inline-block; font-family:monospace; font-size:11px; font-weight:600; color:#00B4D8; border:1px solid rgba(0,180,216,0.5); border-radius:5px; padding:0 5px; margin-left:6px; }
.sub-t { font-size:12px; text-transform:uppercase; letter-spacing:1.2px; color:#9CA3AF; margin:18px 0 8px; }
.rt { width:100%; border-collapse:collapse; font-size:13px; background:#111827; border:1px solid #1F2937; border-radius:10px; overflow:hidden; }
.rt th { text-align:left; color:#9CA3AF; font-size:11px; text-transform:uppercase; letter-spacing:.8px; padding:9px 10px; border-bottom:1px solid #374151; }
.rt td { padding:8px 10px; border-bottom:1px solid #1F2937; white-space:nowrap; }
.rt .n { text-align:right; font-family:monospace; }
.rt tr.out td { color:#9CA3AF; }
.rt tr.cut td { border-top:2px dashed #EF4444; }
.rt-wrap { overflow-x:auto; }

@media (max-width: 700px) {
  .slate .cf { display:none; }
  .slate td, .slate th { padding:9px 7px; }
  .gc-team .sc { font-size:40px; }
}
</style>
""", unsafe_allow_html=True)

# -- Team colours + small HTML helpers for the cards ------------
TEAM_COLORS = {
    'Anaheim Ducks': ('#F47A38', '#B9975B'), 'Boston Bruins': ('#FCB514', '#111111'),
    'Buffalo Sabres': ('#2F6FE0', '#FCB514'), 'Calgary Flames': ('#F0453E', '#F1BE48'),
    'Carolina Hurricanes': ('#E1213A', '#7B99AC'), 'Chicago Blackhawks': ('#E51A38', '#FF671B'),
    'Colorado Avalanche': ('#A23A57', '#4C90C4'), 'Columbus Blue Jackets': ('#2E5FA3', '#E1213A'),
    'Dallas Stars': ('#1AA85A', '#8F8F8C'), 'Detroit Red Wings': ('#E23140', '#D8DBE0'),
    'Edmonton Oilers': ('#FF580A', '#2F6FE0'), 'Florida Panthers': ('#E03A3E', '#B9975B'),
    'Los Angeles Kings': ('#B0B7BC', '#E2E4E6'), 'Minnesota Wild': ('#1EA362', '#C8324A'),
    'Montreal Canadiens': ('#E11B38', '#2F6FE0'), 'Montréal Canadiens': ('#E11B38', '#2F6FE0'),
    'Nashville Predators': ('#FFB81C', '#2F6FE0'), 'New Jersey Devils': ('#E23140', '#D8DBE0'),
    'New York Islanders': ('#F26722', '#2F6FE0'), 'New York Rangers': ('#2A6FE0', '#E1213A'),
    'Ottawa Senators': ('#E1213A', '#C69214'), 'Philadelphia Flyers': ('#FA4616', '#D8DBE0'),
    'Pittsburgh Penguins': ('#FCB514', '#D8DBE0'), 'San Jose Sharks': ('#10C4C4', '#E57200'),
    'Seattle Kraken': ('#6BD3E0', '#99D9D9'), 'St. Louis Blues': ('#3A78E0', '#FCB514'),
    'St Louis Blues': ('#3A78E0', '#FCB514'), 'Tampa Bay Lightning': ('#3A78E0', '#D8DBE0'),
    'Toronto Maple Leafs': ('#2C7FE0', '#D8DBE0'), 'Vancouver Canucks': ('#2F7FE0', '#10A85A'),
    'Vegas Golden Knights': ('#D4AF57', '#8C9196'), 'Washington Capitals': ('#E1213A', '#2F6FE0'),
    'Winnipeg Jets': ('#2A6FE0', '#8C9196'), 'Utah Hockey Club': ('#6CACE4', '#8C9196'),
    'Utah Mammoth': ('#6CACE4', '#8C9196'), 'Arizona Coyotes': ('#8C2633', '#DDCBA4'),
}

def team_color(name):
    return TEAM_COLORS.get(name, ('#00B4D8', '#3B82F6'))[0]

def match_colors(a, b):
    """Colours for two teams side by side; if the primaries clash (DET/NJD reds)
    the second team switches to its secondary colour."""
    ca = team_color(a)
    pb, sb = TEAM_COLORS.get(b, ('#3B82F6', '#00B4D8'))
    rgb = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    dist = sum((x - y) ** 2 for x, y in zip(rgb(ca), rgb(pb))) ** 0.5
    return ca, (sb if dist < 90 else pb)

esc = lambda s: html.escape(str(s if s is not None else ""))
dot = lambda color: f"<span class='dot' style='background:{color}'></span>"

def conf_tier(c):
    """Plain-language confidence tiers (same cut-offs as Model Accuracy)."""
    return ("Strong pick", "high") if c >= 65 else ("Lean", "med") if c >= 55 else ("Toss-up", "low")

def show_html(markup):
    # st.markdown treats indented lines as code blocks, so strip indentation first
    st.markdown("\n".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)

# -- DB Connection ---------------------------------------------
def get_con():
    return duckdb.connect(f"md:{DB}?motherduck_token={TOKEN}")

@st.cache_data(ttl=300)
def q(sql):
    try:
        con = get_con()
        result = con.execute(sql).df()
        con.close()
        return result
    except Exception as e:
        st.error(f"DB error: {e}")
        return pd.DataFrame()

# Check if ActualGoals column exists in PlayerPredictions
def has_actual_cols():
    try:
        con = get_con()
        cols = [r[0].lower() for r in con.execute("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'PlayerPredictions'
        """).fetchall()]
        con.close()
        return "actualgoals" in cols
    except:
        return False

HAS_ACTUALS = has_actual_cols()

# Data health: latest audit_data.py run (DataQualityLog), current season
HEALTH_LABELS = {
    "missing_game": "Games missing", "duplicate_game": "Duplicate games",
    "null_score": "Blank scores", "wrong_score": "Wrong scores",
    "wrong_winner": "Wrong winner", "ot_so_flag": "OT/shootout flags",
    "missing_gamestats": "Box scores missing", "wrong_shots": "Shot counts",
    "duplicate_gamestats": "Duplicate box scores", "missing_player_log": "Player logs missing",
    "player_goals_mismatch": "Player goals != score", "short_player_log": "Short lineups", "missing_goalie_stats": "Goalie stats missing",
    "wrong_b2b": "Back-to-back flags",
}

@st.cache_data(ttl=120)
def data_health(season="2026-27"):
    """Returns (status, detail, issues_df). status: clean|issues|stale|never_run|error."""
    try:
        con = get_con()
        exists = con.execute("SELECT COUNT(*) FROM information_schema.tables "
                             "WHERE lower(table_name) = 'dataqualitylog'").fetchone()[0]
        if not exists:
            con.close()
            return "never_run", "Run audit_data.py --apply --log", pd.DataFrame()
        df = con.execute(f"""
            SELECT RunAt, CheckName, Found, Remaining, Applied FROM DataQualityLog
            WHERE Season = '{season}'
              AND RunAt = (SELECT MAX(RunAt) FROM DataQualityLog WHERE Season = '{season}')
        """).df()
        con.close()
    except Exception:
        return "error", "Health check unavailable", pd.DataFrame()
    if df.empty:
        return "never_run", "Run audit_data.py --apply --log", pd.DataFrame()
    run_at = pd.Timestamp(df["RunAt"].iloc[0])
    age_h = (datetime.now() - run_at.to_pydatetime()).total_seconds() / 3600
    remaining = int(df["Remaining"].sum())
    fixed = int(df["Found"].sum()) - remaining if bool(df["Applied"].iloc[0]) else 0
    when = f"checked {age_h:.0f}h ago" if age_h >= 1 else "checked <1h ago"
    issues = df[df["Remaining"] > 0].assign(Check=lambda d: d["CheckName"].map(HEALTH_LABELS))
    issues = issues[["Check", "Remaining"]].sort_values("Remaining", ascending=False)
    if age_h > 36:
        return "stale", f"Last check {age_h/24:.1f} days ago - nightly audit not running", issues
    if remaining:
        return "issues", f"{when.capitalize()} · {fixed} auto-fixed", issues
    return "clean", f"{when.capitalize()} · {fixed} auto-fixed", issues

@st.cache_data(ttl=300)
def get_all_streaks():
    """Returns {TeamID: streak_int} for current season. +5=W5, -3=L3."""
    try:
        con = get_con()
        rows = con.execute("""
            SELECT TeamID, result FROM (
                SELECT HomeTeamID AS TeamID,
                       CASE WHEN WinnerTeamID = HomeTeamID THEN 1 ELSE -1 END AS result,
                       GameDate
                FROM Games WHERE HomeScore IS NOT NULL AND Season = '2026-27' AND GameType <> 'Preseason'
                UNION ALL
                SELECT AwayTeamID,
                       CASE WHEN WinnerTeamID = AwayTeamID THEN 1 ELSE -1 END,
                       GameDate
                FROM Games WHERE HomeScore IS NOT NULL AND Season = '2026-27' AND GameType <> 'Preseason'
            ) ORDER BY TeamID, GameDate DESC
        """).df()
        con.close()
        streaks = {}
        for team_id, grp in rows.groupby("TeamID"):
            results = grp["result"].tolist()
            if not results:
                streaks[int(team_id)] = 0
                continue
            first = results[0]
            count = 0
            for r in results:
                if r == first:
                    count += 1
                else:
                    break
            streaks[int(team_id)] = first * count
        return streaks
    except:
        return {}

def fmt_streak(n):
    """Format numeric streak as W5 or L3."""
    if n > 0:
        return f"W{n}"
    elif n < 0:
        return f"L{abs(n)}"
    return "—"

@st.cache_data(ttl=600)
def holdout_accuracy():
    """Holdout accuracy (%) from the last retrain: ModelMetrics table, else the local .pkl."""
    try:
        con = get_con()
        row = con.execute("SELECT HoldoutAccuracy FROM ModelMetrics ORDER BY TrainedAt DESC LIMIT 1").fetchone()
        con.close()
        if row:
            return float(row[0]) * 100
    except Exception:
        pass   # table appears after the first retrain that writes it
    try:
        with open("nhl_team_model.pkl", "rb") as f:
            return float(pickle.load(f)["cv_mean"]) * 100
    except Exception:
        return None

def holdout_str():
    h = holdout_accuracy()
    return f"{h:.1f}%" if h is not None else "—"

@st.cache_data(ttl=600)
def start_times(day):
    """{(away_abbr, home_abbr): (startTimeUTC, venue)} from the NHL schedule; {} if unreachable."""
    try:
        week = requests.get(f"https://api-web.nhle.com/v1/schedule/{day}", timeout=15).json()["gameWeek"]
    except Exception:
        return {}
    out = {}
    for d in week:
        if d.get("date") != str(day):
            continue
        for g in d.get("games", []):
            out[(g["awayTeam"]["abbrev"], g["homeTeam"]["abbrev"])] = (
                g.get("startTimeUTC"), (g.get("venue") or {}).get("default"))
    return out

def puck_drop(utc):
    if not isinstance(utc, str) or not utc:
        return "TBD"
    t = datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
    return t.strftime("%I:%M %p").lstrip("0") + " ET"

@st.cache_data(ttl=900)
def playoff_race():
    return pl.build_race(pl.fetch_standings())

# -- Sidebar ---------------------------------------------------
with st.sidebar:
    st.markdown("# 🏒 NHL PREDICTIONS")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["Today's Games", "Player Props", "Playoffs", "Team Stats", "Hot & Cold Streaks", "Model Accuracy", "Stats Guide"],
        captions=["Tonight's picks", "Goal and point chances", "Bracket and playoff race", "Season stats",
                  "Last 10 games", "How often the model is right", "What each stat means"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    try:
        _con = get_con()
        info = _con.execute("""
            SELECT
                MAX(PredictionDate)                                        AS last_run,
                COUNT(*)                                                   AS total,
                SUM(CASE WHEN ActualWinner IS NOT NULL THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN MLCorrect = 1 THEN 1 ELSE 0 END)            AS correct
            FROM Predictions WHERE Season = '2026-27'
        """).fetchone()
        _con.close()
        last_run, total, completed, correct = info
        acc = f"{correct/completed*100:.1f}%" if completed and completed > 0 else "—"
        st.markdown(f"""
        **Model Status**
        - Last run: `{str(last_run)[:10] if last_run else '—'}`
        - Season accuracy: `{acc}`
        - Predictions: `{total or 0}`
        """)
    except:
        st.markdown("*Model info unavailable*")

    st.markdown("---")
    st.caption(f"Data: NHL API, Natural Stat Trick, Hockey Reference\nModel: point-in-time team + player models\nHoldout accuracy: {holdout_str()}")

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — TODAY'S GAMES
# ═══════════════════════════════════════════════════════════════
if page == "Today's Games":
    st.title("TODAY'S GAMES")
    today = today_et()
    st.caption(today.strftime("%A, %B %d, %Y"))
    streaks = get_all_streaks()

    preds = q(f"""
        SELECT
            p.PredictionID, p.GameID,
            p.HomeTeamID, p.AwayTeamID,
            ht.TeamName  AS HomeTeam,
            awt.TeamName AS AwayTeam,
            ht.Abbreviation  AS HomeAbbr,
            awt.Abbreviation AS AwayAbbr,
            p.PredictedWinner,
            COALESCE(p.PredictedHomeScore, 0) AS PredictedHomeScore,
            COALESCE(p.PredictedAwayScore, 0) AS PredictedAwayScore,
            COALESCE(p.ModelConfidencePct, 50) AS Confidence,
            p.PredictedOT,
            COALESCE(p.HomeIceDifferential, 0)  AS HomeIce,
            COALESCE(p.xGFDifferential, 0)       AS xGFDiff,
            COALESCE(p.GSAXDifferential, 0)      AS GSAXDiff,
            COALESCE(p.HomeIsBackToBack, FALSE)  AS HomB2B,
            COALESCE(p.AwayIsBackToBack, FALSE)  AS AwayB2B,
            p.ActualWinner,
            p.ActualHomeScore,
            p.ActualAwayScore,
            p.MLCorrect
        FROM Predictions p
        JOIN Teams ht  ON p.HomeTeamID = ht.TeamID
        JOIN Teams awt ON p.AwayTeamID = awt.TeamID
        JOIN Games g   ON g.GameID = p.GameID
        WHERE CAST(g.GameDate AS DATE) = '{today}'
          AND p.PredictedWinner IS NOT NULL
        ORDER BY p.PredictionID
    """)

    if preds.empty:
        st.info("No predictions for today. Run `train_and_predict.py` to generate.")
    else:
        times = start_times(str(today))
        preds["StartUTC"] = [times.get((a, h), (None, None))[0] for a, h in zip(preds["AwayAbbr"], preds["HomeAbbr"])]
        preds["Venue"] = [times.get((a, h), (None, None))[1] for a, h in zip(preds["AwayAbbr"], preds["HomeAbbr"])]
        preds = preds.sort_values("StartUTC", na_position="last")

        # Summary line + season record
        rec = q("""
            SELECT SUM(CASE WHEN ActualWinner IS NOT NULL THEN 1 ELSE 0 END) AS completed,
                   SUM(CASE WHEN MLCorrect = 1 THEN 1 ELSE 0 END) AS correct
            FROM Predictions WHERE Season = '2026-27'
        """)
        n = len(preds)
        rec_txt = ""
        if not rec.empty and rec.iloc[0]["completed"]:
            done, right = int(rec.iloc[0]["completed"]), int(rec.iloc[0]["correct"] or 0)
            rec_txt = f"<span>Model this season: <b>{right / done * 100:.1f}%</b> correct ({right}–{done - right})</span>"
        show_html(f"<div class='today-summary'><span><b>{n}</b> game{'s' if n != 1 else ''} on the slate</span>{rec_txt}</div>")

        # Slate: one row per game, click to jump to its card
        abbr = lambda p, team: p["HomeAbbr"] if team == p["HomeTeam"] else p["AwayAbbr"]
        rows = ["<table class='slate'><thead><tr><th>Puck drop</th><th>Matchup</th><th>Pick</th><th class='cf'>Win chance</th></tr></thead><tbody>"]
        for _, p in preds.iterrows():
            conf = float(p["Confidence"])
            tier, tcls = conf_tier(conf)
            done = ""
            if p["ActualWinner"] is not None and str(p["ActualWinner"]) not in ("nan", "None", ""):
                done = " ✅" if str(p["ActualWinner"]) == str(p["PredictedWinner"]) else " ❌"
            rows.append(
                f"<tr><td class='t'>{esc(puck_drop(p['StartUTC']))}</td>"
                f"<td><a href='#g{int(p['GameID'])}' target='_self'>{dot(team_color(p['AwayTeam']))}{esc(p['AwayAbbr'])} "
                f"<span style='color:#6B7280'>@</span> {dot(team_color(p['HomeTeam']))}{esc(p['HomeAbbr'])}</a></td>"
                f"<td class='pk'>{esc(abbr(p, p['PredictedWinner']))} <small>{conf:.0f}%</small></td>"
                f"<td class='cf'><span class='tier {tcls}'>{tier}</span>{done}</td></tr>")
        rows.append("</tbody></table>")
        show_html("".join(rows))

        for _, pred in preds.iterrows():
            home, away = str(pred["HomeTeam"]), str(pred["AwayTeam"])
            winner = str(pred["PredictedWinner"])
            conf = float(pred["Confidence"])
            game_id = int(pred["GameID"])
            home_b2b, away_b2b = bool(pred["HomB2B"]), bool(pred["AwayB2B"])
            hc, ac = match_colors(home, away)
            home_p = conf if winner == home else 100 - conf
            tier, tcls = conf_tier(conf)

            # "What's behind the pick" — the model's stored diagnostics in plain language:
            # xGFDiff = goal-diff-per-game edge, GSAXDiff = Elo edge / 100,
            # HomeIce = (home W% at home - away W% on the road) x 6
            def side(v, even):
                return None if abs(v) < even else (home if v > 0 else away)
            xgf, elo, hi = float(pred["xGFDiff"]), float(pred["GSAXDiff"]), float(pred["HomeIce"])
            edges = [("📈", "Better goal differential this season", f"{abs(xgf):+.2f} goals per game", side(xgf, 0.15)),
                     ("⚖️", "Stronger overall team rating", f"Elo edge {abs(elo) * 100:.0f}", side(elo, 0.1))]
            if home_b2b != away_b2b:
                tired = home if home_b2b else away
                edges.append(("🔋", f"{tired} played last night", "second game of a back-to-back",
                              away if tired == home else home))
            edges.append(("🏠", "Home and road records", f"{home} at home vs {away} on the road", side(hi, 0.3)))
            edge_html = "".join(
                f"<div class='edge'><span>{ic}</span><span class='tx'>{esc(t)} <span class='dt'>· {esc(d)}</span></span>"
                + (f"<span class='etag' style='color:{hc if team == home else ac};border-color:{hc if team == home else ac}'>{esc(abbr(pred, team))} edge</span>"
                   if team else "<span class='etag even'>Even</span>") + "</div>"
                for ic, t, d, team in edges)

            badges = "".join(f"<span class='gc-badge'>{esc(t)} on back-to-back</span>"
                             for t, b in ((pred["HomeAbbr"], home_b2b), (pred["AwayAbbr"], away_b2b)) if b)
            if bool(pred["PredictedOT"]):
                badges += "<span class='gc-badge' style='color:#9CA3AF;border-color:#374151'>⏱ OT likely</span>"

            def team_block(name, score, color, where, strk):
                pick = name == winner
                s_cls = "w" if strk.startswith("W") else "l" if strk.startswith("L") else ""
                box = f"border-color:{color};background:{color}1F" if pick else ""
                return (f"<div class='gc-team' style='{box}'>"
                        f"<div class='nm'>{esc(name)}{f' <span style=color:{color}>✓</span>' if pick else ''}</div>"
                        f"<div class='meta'>{where} · <span class='{s_cls}'>{esc(strk)}</span> streak</div>"
                        f"<div class='sc' style='{f'color:{color}' if pick else ''}'>{score}</div></div>")

            result = ""
            actual_w = pred["ActualWinner"]
            if actual_w is not None and str(actual_w) not in ("nan", "None", ""):
                ok = str(actual_w) == winner
                result = (f"<div class='result {'ok' if ok else 'bad'}'>{'✅ Correct' if ok else '❌ Missed'} · "
                          f"Final: {esc(away)} {int(pred['ActualAwayScore'] or 0)} — "
                          f"{int(pred['ActualHomeScore'] or 0)} {esc(home)}</div>")

            venue = f" · {esc(pred['Venue'])}" if pred["Venue"] else ""
            with st.container(border=True):
                show_html(f"""
                <div id="g{game_id}"></div>
                <div class='gc-when'><span>🕖 {esc(puck_drop(pred['StartUTC']))}{venue}</span><span>{badges}</span></div>
                <div class='gc-teams'>
                {team_block(away, int(pred['PredictedAwayScore']), ac, 'Away', fmt_streak(streaks.get(int(pred['AwayTeamID']), 0)))}
                <div class='gc-at'>predicted<br>score</div>
                {team_block(home, int(pred['PredictedHomeScore']), hc, 'Home', fmt_streak(streaks.get(int(pred['HomeTeamID']), 0)))}
                </div>
                <div class='pick-line'><b>Pick: {esc(winner)}</b> — wins about {round(conf / 10)} times in 10 <span class='tier {tcls}'>{tier}</span></div>
                <div class='split'><span style='width:{100 - home_p:.0f}%;background:{ac}'></span><span style='width:{home_p:.0f}%;background:{hc}'></span></div>
                <div class='split-lbl'><span>{esc(pred['AwayAbbr'])} {100 - home_p:.0f}%</span><span>{esc(pred['HomeAbbr'])} {home_p:.0f}%</span></div>
                <div class='edges-t'>What's behind the pick</div>{edge_html}
                {result}
                """)

                # Player predictions (collapsed)
                player_df = q(f"""
                    SELECT
                        pl.FirstName || ' ' || pl.LastName AS Player,
                        pl.Position AS Pos,
                        pp.GoalProbability   AS G,
                        pp.AssistProbability AS A,
                        pp.PointProbability  AS P,
                        pp.IsHome
                    FROM PlayerPredictions pp
                    JOIN Players pl ON pp.PlayerID = pl.PlayerID
                    WHERE pp.GameID = {game_id}
                    ORDER BY pp.PointProbability DESC
                    LIMIT 12
                """)
                if not player_df.empty:
                    with st.expander(f"Show player projections ({len(player_df)})"):
                        col_a, col_h = st.columns(2)
                        for col, label, is_home in ((col_a, f"✈ {away}", False), (col_h, f"🏠 {home}", True)):
                            with col:
                                st.caption(label)
                                for _, p in player_df[player_df["IsHome"] == is_home].head(6).iterrows():
                                    st.markdown(
                                        f"**{p['Player']}** `{p['Pos']}`  "
                                        f"🔴 G:{float(p['G'] or 0):.0%}  🔵 A:{float(p['A'] or 0):.0%}  🟢 P:{float(p['P'] or 0):.0%}"
                                    )

# ═══════════════════════════════════════════════════════════════
# PAGE 2 — PLAYER PROPS
# ═══════════════════════════════════════════════════════════════
elif page == "Player Props":
    st.title("PLAYER PROPS")
    today = today_et()
    st.caption(f"Projections for {today.strftime('%B %d, %Y')}")

    # Build query based on whether actuals columns exist
    actual_cols = ", pp.ActualGoals, pp.ActualAssists, pp.ActualPoints" if HAS_ACTUALS else ""

    players = q(f"""
        SELECT
            pl.FirstName || ' ' || pl.LastName AS Player,
            pl.Position                        AS Pos,
            t.TeamName                         AS Team,
            pp.GoalProbability                 AS Goal_Prob,
            pp.AssistProbability               AS Assist_Prob,
            pp.PointProbability                AS Point_Prob,
            pp.IsHome
            {actual_cols}
        FROM PlayerPredictions pp
        JOIN Players pl ON pp.PlayerID = pl.PlayerID
        JOIN Teams t    ON pl.TeamID   = t.TeamID
        JOIN Games g    ON g.GameID    = pp.GameID
        WHERE CAST(g.GameDate AS DATE) = '{today}'
        ORDER BY pp.PointProbability DESC
    """)

    if players.empty:
        st.info("No player projections for today.")
    else:
        # Filters
        name_f = st.text_input("Player", placeholder="Search a player")
        col1, col2, col3 = st.columns(3)
        with col1:
            teams = ["All Teams"] + sorted(players["Team"].unique().tolist())
            team_f = st.selectbox("Team", teams)
        with col2:
            pos_opts = ["All Positions"] + sorted(players["Pos"].dropna().unique().tolist())
            pos_f = st.selectbox("Position", pos_opts)
        with col3:
            min_p = st.slider("Min Point Probability", 0, 80, 20, 5)

        df = players.copy()
        if team_f != "All Teams":
            df = df[df["Team"] == team_f]
        if pos_f != "All Positions":
            df = df[df["Pos"] == pos_f]
        df = df[df["Point_Prob"] >= min_p / 100]
        if name_f.strip():
            df = df[df["Player"].str.contains(name_f.strip(), case=False, regex=False)]

        st.markdown(f"**{len(df)} players** matching filters")
        st.divider()

        # Format display
        disp = df.copy()
        disp["Goal %"]   = disp["Goal_Prob"].apply(lambda x: f"{float(x):.0%}" if pd.notna(x) else "—")
        disp["Assist %"] = disp["Assist_Prob"].apply(lambda x: f"{float(x):.0%}" if pd.notna(x) else "—")
        disp["Point %"]  = disp["Point_Prob"].apply(lambda x: f"{float(x):.0%}" if pd.notna(x) else "—")
        disp["Location"] = disp["IsHome"].apply(lambda x: "🏠 Home" if x else "✈ Away")

        show = ["Player", "Pos", "Team", "Location", "Goal %", "Assist %", "Point %"]

        if HAS_ACTUALS and "ActualPoints" in disp.columns:
            disp["Actual"] = disp["ActualPoints"].apply(
                lambda x: f"{int(x)} pts" if pd.notna(x) else "—"
            )
            show.append("Actual")

        st.dataframe(disp[show], use_container_width=True, hide_index=True)

        # Chart
        st.markdown("### TOP 20 BY POINT PROBABILITY")
        top20 = df.head(20).copy()
        fig = go.Figure()
        fig.add_bar(x=top20["Player"], y=top20["Goal_Prob"],   name="Goal",   marker_color="#EF4444")
        fig.add_bar(x=top20["Player"], y=top20["Assist_Prob"], name="Assist", marker_color="#3B82F6")
        fig.update_layout(
            barmode="stack",
            paper_bgcolor="#0A0E1A", plot_bgcolor="#111827",
            font=dict(color="#F9FAFB"),
            legend=dict(bgcolor="#111827"),
            xaxis=dict(tickangle=45, gridcolor="#1F2937"),
            yaxis=dict(gridcolor="#1F2937", tickformat=".0%", title="Probability"),
            height=420, margin=dict(t=20, b=120),
        )
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 3 — MODEL ACCURACY
# ═══════════════════════════════════════════════════════════════
elif page == "Model Accuracy":
    st.title("MODEL ACCURACY")

    try:
        _con2 = get_con()
        stats = _con2.execute("""
            SELECT
                COUNT(*)                                                AS total,
                SUM(CASE WHEN ActualWinner IS NOT NULL THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN MLCorrect = 1             THEN 1 ELSE 0 END) AS correct,
                SUM(CASE WHEN ModelConfidencePct >= 65
                     AND MLCorrect = 1             THEN 1 ELSE 0 END)  AS high_c,
                SUM(CASE WHEN ModelConfidencePct >= 65
                     AND ActualWinner IS NOT NULL  THEN 1 ELSE 0 END)  AS high_t,
                SUM(CASE WHEN ModelConfidencePct BETWEEN 55 AND 64.9
                     AND MLCorrect = 1             THEN 1 ELSE 0 END)  AS med_c,
                SUM(CASE WHEN ModelConfidencePct BETWEEN 55 AND 64.9
                     AND ActualWinner IS NOT NULL  THEN 1 ELSE 0 END)  AS med_t,
                SUM(CASE WHEN ModelConfidencePct < 55
                     AND MLCorrect = 1             THEN 1 ELSE 0 END)  AS low_c,
                SUM(CASE WHEN ModelConfidencePct < 55
                     AND ActualWinner IS NOT NULL  THEN 1 ELSE 0 END)  AS low_t
            FROM Predictions
            WHERE Season = '2026-27' AND PredictedWinner IS NOT NULL
        """).fetchone()
        _con2.close()

        total     = int(stats[0] or 0)
        completed = int(stats[1] or 0)
        correct   = int(stats[2] or 0)
        acc       = correct / completed * 100 if completed > 0 else 0.0
        high_c, high_t = int(stats[3] or 0), int(stats[4] or 0)
        med_c,  med_t  = int(stats[5] or 0), int(stats[6] or 0)
        low_c,  low_t  = int(stats[7] or 0), int(stats[8] or 0)

        holdout = holdout_accuracy()

        # Metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Season Accuracy", f"{acc:.1f}%" if completed > 0 else "—")
        c1.caption(f"{correct} right, {completed - correct} wrong")
        c2.metric("Holdout Accuracy", holdout_str())
        c2.caption("Tested on games the model never trained on")
        c3.metric("Total Predictions", total)
        c3.caption(f"{total - completed} still to be played")

        st.divider()

        # Accuracy by tier
        st.markdown("### DOES CONFIDENCE MEAN ANYTHING?")
        st.caption("If the model is calibrated, strong picks should win more often than toss-ups.")
        tiers = [
            {"Tier": "Strong pick (65%+)", "Acc": high_c/high_t*100 if high_t > 0 else 0, "N": high_t},
            {"Tier": "Lean (55-65%)",      "Acc": med_c/med_t*100  if med_t  > 0 else 0, "N": med_t},
            {"Tier": "Toss-up (<55%)",     "Acc": low_c/low_t*100  if low_t  > 0 else 0, "N": low_t},
        ]
        tier_df = pd.DataFrame(tiers)
        fig2 = px.bar(
            tier_df, x="Tier", y="Acc",
            text=tier_df.apply(
                lambda r: f"{r['Acc']:.1f}% ({int(r['N'])} games)" if r["N"] > 0 else "No data",
                axis=1
            ),
            color="Acc",
            color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
            range_color=[45, 75],
        )
        fig2.add_hline(y=50, line_dash="dot",  line_color="#6B7280", annotation_text="Coin flip")
        if holdout:
            fig2.add_hline(y=holdout, line_dash="dash", line_color="#00B4D8", annotation_text="Holdout baseline")
        fig2.update_layout(
            paper_bgcolor="#0A0E1A", plot_bgcolor="#111827",
            font=dict(color="#F9FAFB"),
            yaxis=dict(range=[0, 85], gridcolor="#1F2937", title="Accuracy %"),
            xaxis=dict(gridcolor="#1F2937"),
            height=320, margin=dict(t=20),
            coloraxis_showscale=False,
            showlegend=False,
        )
        fig2.update_traces(textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)

        # Recent predictions
        st.markdown("### RECENT PREDICTIONS")
        recent = q("""
            SELECT
                CAST(p.PredictionDate AS DATE)                              AS Date,
                awt.TeamName                                                AS Away,
                ht.TeamName                                                 AS Home,
                p.PredictedWinner                                           AS Predicted,
                ROUND(COALESCE(p.ModelConfidencePct, 0), 1)                AS "Conf %",
                p.ActualWinner                                              AS Actual,
                CASE WHEN p.ActualWinner IS NULL THEN 'Pending'
                     WHEN p.MLCorrect = 1        THEN '✅ Correct'
                     ELSE '❌ Wrong' END                                    AS Result
            FROM Predictions p
            JOIN Teams ht  ON p.HomeTeamID = ht.TeamID
            JOIN Teams awt ON p.AwayTeamID = awt.TeamID
            WHERE p.Season = '2026-27' AND p.PredictedWinner IS NOT NULL
            ORDER BY p.PredictionDate DESC
            LIMIT 25
        """)
        if not recent.empty:
            st.dataframe(recent, use_container_width=True, hide_index=True)

        # Rolling accuracy (only if we have completed games)
        if completed >= 5:
            st.markdown("### ROLLING 10-GAME ACCURACY")
            rolling = q("""
                SELECT CAST(PredictionDate AS DATE) AS Date, MLCorrect
                FROM Predictions
                WHERE Season = '2026-27' AND ActualWinner IS NOT NULL
                  AND MLCorrect IS NOT NULL
                ORDER BY PredictionDate
            """)
            if len(rolling) >= 5:
                rolling["Rolling"] = rolling["MLCorrect"].rolling(10, min_periods=1).mean() * 100
                fig3 = px.line(rolling, x="Date", y="Rolling", line_shape="spline")
                if holdout:
                    fig3.add_hline(y=holdout, line_dash="dash", line_color="#00B4D8",
                                   annotation_text=f"Holdout {holdout:.1f}%")
                fig3.add_hline(y=50, line_dash="dot", line_color="#6B7280",
                               annotation_text="Coin flip")
                fig3.update_traces(line_color="#00B4D8", line_width=2)
                fig3.update_layout(
                    paper_bgcolor="#0A0E1A", plot_bgcolor="#111827",
                    font=dict(color="#F9FAFB"),
                    yaxis=dict(range=[30, 90], gridcolor="#1F2937", title="Accuracy %"),
                    xaxis=dict(gridcolor="#1F2937"),
                    height=320, margin=dict(t=20),
                )
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info(f"Rolling accuracy chart will appear once {max(0, 5-completed)} more games complete.")

        # Data quality (for the model's maintainer) — tucked away at the bottom
        h_status, h_detail, h_issues = data_health()
        h_value = {"clean": "clean", "stale": "check is stale", "never_run": "not checked yet",
                   "error": "unavailable"}.get(h_status) or f"{int(h_issues['Remaining'].sum())} open issues"
        with st.expander(f"Data quality · {h_value}"):
            st.caption(h_detail)
            if not h_issues.empty:
                st.dataframe(h_issues, hide_index=True, use_container_width=True)
                st.caption("See logs/data_audit_latest.txt; duplicates need a manual fix.")

    except Exception as e:
        st.error(f"Error: {e}")

# ═══════════════════════════════════════════════════════════════
# PAGE 4 — TEAM STATS
# ═══════════════════════════════════════════════════════════════
elif page == "Team Stats":
    st.title("TEAM STATS")

    season = st.selectbox("Season", ["2026-27", "2025-26", "2024-25"])

    teams_df = q(f"""
        WITH game_goals AS (
            SELECT TeamID,
                   SUM(GF)        AS total_GF,
                   SUM(GA)        AS total_GA,
                   COUNT(*)       AS total_GP
            FROM (
                SELECT HomeTeamID AS TeamID, HomeScore AS GF, AwayScore AS GA
                FROM Games
                WHERE Season = '{season}' AND HomeScore IS NOT NULL AND GameType <> 'Preseason'
                UNION ALL
                SELECT AwayTeamID AS TeamID, AwayScore AS GF, HomeScore AS GA
                FROM Games
                WHERE Season = '{season}' AND AwayScore IS NOT NULL AND GameType <> 'Preseason'
            )
            GROUP BY TeamID
        )
        SELECT
            t.TeamName                                          AS Team,
            ts.GP, ts.W, ts.L, ts.OTL, ts.Points,
            ROUND(ts.Point_Pct * 100, 1)                       AS "Point%",
            ROUND(ts.CF_Pct,   1)                              AS "CF%",
            ROUND(ts.FF_Pct,   1)                              AS "FF%",
            ROUND(ts.xGF_Pct,  1)                              AS "xGF%",
            ROUND(ts.HDCF_Pct, 1)                              AS "HDCF%",
            ROUND(CASE WHEN ts.PDO < 2 THEN ts.PDO * 100 ELSE ts.PDO END, 1) AS PDO,  -- NHL API stores a ratio
            ROUND(ts.SV_Pct,   2)                              AS "SV%",
            ROUND(ts.SH_Pct,   1)                              AS "SH%",
            ROUND(gg.total_GF * 1.0 / NULLIF(gg.total_GP, 0), 2) AS "GF/G",
            ROUND(gg.total_GA * 1.0 / NULLIF(gg.total_GP, 0), 2) AS "GA/G",
            ROUND(ts.HomeWinPct * 100, 1)                     AS "Home W%",
            ROUND(ts.AwayWinPct * 100, 1)                     AS "Away W%",
            ROUND(ts.Team_FaceoffWinPct, 1)                   AS "FO%",
            (ts.GF - ts.GA)                                   AS "Goal Diff"
        FROM TeamStandings ts
        JOIN Teams t ON ts.TeamID = t.TeamID
        LEFT JOIN game_goals gg ON ts.TeamID = gg.TeamID
        WHERE ts.Season = '{season}' AND ts.GP > 0
        ORDER BY ts.Points DESC
    """)

    if teams_df.empty:
        st.info("No team stats available.")
    else:
        view = st.radio(
            "View",
            ["Standings", "Possession", "Scoring", "Home/Away"],
            horizontal=True
        )

        cols_map = {
            "Standings":  ["Team", "GP", "W", "L", "OTL", "Points", "Point%", "Goal Diff"],
            "Possession": ["Team", "CF%", "FF%", "xGF%", "HDCF%", "PDO"],
            "Scoring":    ["Team", "GF/G", "GA/G", "SH%", "SV%", "FO%"],
            "Home/Away":  ["Team", "Home W%", "Away W%", "GF/G", "GA/G"],
        }

        # Hide stats with no data this season (xGF%/HDCF% etc. aren't available for 2026-27)
        shown = [c for c in cols_map[view] if teams_df[c].notna().any()]
        missing = [c for c in cols_map[view] if c not in shown]
        if missing:
            st.caption(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not available for {season}.")
        st.dataframe(
            teams_df[shown],
            use_container_width=True,
            hide_index=True,
            height=580,
        )

    if not teams_df.empty and teams_df["xGF%"].notna().any() and teams_df["HDCF%"].notna().any():
        # Scatter plot
        st.markdown("### xGF% vs HDCF% — POSSESSION QUALITY")
        fig4 = px.scatter(
            teams_df, x="xGF%", y="HDCF%",
            text="Team", color="Points",
            color_continuous_scale="Blues",
            size="Points",
            hover_data=["GP", "W", "Points"],
        )
        fig4.add_vline(x=50, line_dash="dash", line_color="#374151")
        fig4.add_hline(y=50, line_dash="dash", line_color="#374151")
        fig4.update_traces(textposition="top center", textfont_size=9)
        fig4.update_layout(
            paper_bgcolor="#0A0E1A", plot_bgcolor="#111827",
            font=dict(color="#F9FAFB"),
            xaxis=dict(title="xGF%", gridcolor="#1F2937"),
            yaxis=dict(title="HDCF%", gridcolor="#1F2937"),
            height=520, margin=dict(t=20),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig4, use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 5 — HOT & COLD STREAKS
# ═══════════════════════════════════════════════════════════════
elif page == "Hot & Cold Streaks":
    st.title("HOT & COLD STREAKS")
    st.caption("Team and player performance over the last 10 games")

    streak_tab, player_tab = st.tabs(["Team Streaks", "Player Streaks"])

    with streak_tab:
        all_streaks = get_all_streaks()
        teams_streak = q("""
            WITH team_games AS (
                SELECT
                    TeamID, GameDate, WinnerTeamID, OvertimeFlag,
                    CASE WHEN TeamID = HomeTeamID THEN HomeScore ELSE AwayScore END AS GF,
                    CASE WHEN TeamID = HomeTeamID THEN AwayScore ELSE HomeScore END AS GA,
                    ROW_NUMBER() OVER (PARTITION BY TeamID ORDER BY GameDate DESC) AS rn
                FROM (
                    SELECT HomeTeamID AS TeamID, GameDate, HomeScore, AwayScore,
                           WinnerTeamID, OvertimeFlag, HomeTeamID, AwayTeamID
                    FROM Games WHERE Season = '2026-27' AND HomeScore IS NOT NULL AND GameType <> 'Preseason'
                    UNION ALL
                    SELECT AwayTeamID AS TeamID, GameDate, HomeScore, AwayScore,
                           WinnerTeamID, OvertimeFlag, HomeTeamID, AwayTeamID
                    FROM Games WHERE Season = '2026-27' AND AwayScore IS NOT NULL AND GameType <> 'Preseason'
                )
            ),
            last10 AS (
                SELECT
                    TeamID,
                    COUNT(*) AS GP10,
                    SUM(CASE WHEN WinnerTeamID = TeamID THEN 1 ELSE 0 END) AS W10,
                    SUM(CASE WHEN WinnerTeamID != TeamID AND OvertimeFlag = TRUE THEN 1 ELSE 0 END) AS OTL10,
                    SUM(CASE WHEN WinnerTeamID != TeamID AND (OvertimeFlag = FALSE OR OvertimeFlag IS NULL) THEN 1 ELSE 0 END) AS L10,
                    ROUND(AVG(GF), 2) AS GF_avg,
                    ROUND(AVG(GA), 2) AS GA_avg,
                    MAX(GameDate) AS LastGame
                FROM team_games
                WHERE rn <= 10
                GROUP BY TeamID
            )
            SELECT
                t.TeamID,
                t.TeamName AS Team,
                l.W10, l.OTL10, l.L10,
                l.GF_avg AS "GF/G (L10)",
                l.GA_avg AS "GA/G (L10)",
                (ts.GF - ts.GA) AS "Goal Diff",
                CAST(l.LastGame AS DATE) AS "Last Game"
            FROM last10 l
            JOIN Teams t ON l.TeamID = t.TeamID
            JOIN TeamStandings ts ON ts.TeamID = t.TeamID AND ts.Season = '2026-27'
            ORDER BY l.W10 DESC, l.OTL10 DESC
        """)

        if teams_streak.empty:
            st.info("No team streak data available.")
        else:
            def l10_tier(w):
                if w >= 8:   return "🔥 On Fire"
                elif w >= 6: return "🟢 Hot"
                elif w == 5: return "🟡 Average"
                elif w == 4: return "🟠 Cool"
                else:        return "🧊 Cold"

            teams_streak["Streak"] = teams_streak["TeamID"].apply(
                lambda tid: fmt_streak(all_streaks.get(int(tid), 0))
            )
            teams_streak["Form (L10)"] = teams_streak["W10"].apply(l10_tier)
            teams_streak["Record (L10)"] = teams_streak.apply(
                lambda r: f"{int(r['W10'])}-{int(r['L10'])}-{int(r['OTL10'])}", axis=1
            )

            # Summary metrics
            hottest = teams_streak.iloc[0]
            coldest = teams_streak.iloc[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Hottest Team", hottest["Team"],
                      f"{fmt_streak(all_streaks.get(int(hottest['TeamID']), 0))} | {int(hottest['W10'])}-{int(hottest['L10'])}-{int(hottest['OTL10'])} L10")
            c2.metric("Coldest Team", coldest["Team"],
                      f"{fmt_streak(all_streaks.get(int(coldest['TeamID']), 0))} | {int(coldest['W10'])}-{int(coldest['L10'])}-{int(coldest['OTL10'])} L10")
            c3.metric("League Avg Wins (L10)", f"{teams_streak['W10'].mean():.1f}")

            st.divider()

            # Filter by tier
            tier_filter = st.selectbox(
                "Filter by streak",
                ["All Teams", "🔥 On Fire (8-10W)", "🟢 Hot (6-7W)", "🟡 Average (5W)", "🟠 Cool (4W)", "🧊 Cold (0-3W)"]
            )

            df_show = teams_streak.copy()
            if "On Fire" in tier_filter:
                df_show = df_show[df_show["W10"] >= 8]
            elif "Hot" in tier_filter:
                df_show = df_show[df_show["W10"].between(6, 7)]
            elif "Average" in tier_filter:
                df_show = df_show[df_show["W10"] == 5]
            elif "Cool" in tier_filter:
                df_show = df_show[df_show["W10"] == 4]
            elif "Cold" in tier_filter:
                df_show = df_show[df_show["W10"] <= 3]

            st.dataframe(
                df_show[["Team", "Streak", "Form (L10)", "Record (L10)", "Goal Diff", "GF/G (L10)", "GA/G (L10)", "Last Game"]],
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            # Bar chart — wins in last 10
            st.markdown("### WINS IN LAST 10 GAMES")
            fig_streak = px.bar(
                teams_streak.sort_values("W10", ascending=True),
                x="W10", y="Team",
                orientation="h",
                color="W10",
                color_continuous_scale=["#3B82F6", "#F59E0B", "#10B981", "#EF4444"],
                range_color=[0, 10],
                text="Record (L10)",
            )
            fig_streak.add_vline(x=5, line_dash="dash", line_color="#6B7280",
                                 annotation_text="Average")
            fig_streak.update_layout(
                paper_bgcolor="#0A0E1A", plot_bgcolor="#111827",
                font=dict(color="#F9FAFB"),
                xaxis=dict(range=[0, 10], gridcolor="#1F2937", title="Wins"),
                yaxis=dict(gridcolor="#1F2937", title=""),
                height=820, margin=dict(t=20, l=160),
                coloraxis_showscale=False,
                showlegend=False,
            )
            fig_streak.update_traces(textposition="outside")
            st.plotly_chart(fig_streak, use_container_width=True)

    with player_tab:
        st.markdown("### PLAYER STREAKS — LAST 10 GAMES")

        pcol1, pcol2 = st.columns(2)
        pos_filter = pcol1.selectbox("Position", ["All Skaters", "Forwards", "Defense", "Goalies"], key="pos_streak")
        team_list = q("SELECT TeamName FROM Teams ORDER BY TeamName")
        team_options = ["All Teams"] + team_list["TeamName"].tolist()
        team_filter = pcol2.selectbox("Team", team_options, key="team_streak")

        pos_clause = ""
        if pos_filter == "Forwards":
            pos_clause = "AND pl.Position IN ('C','LW','RW','F')"
        elif pos_filter == "Defense":
            pos_clause = "AND pl.Position IN ('D')"
        elif pos_filter == "Goalies":
            pos_clause = "AND pl.Position IN ('G')"
        else:
            pos_clause = "AND pl.Position NOT IN ('G')"

        team_clause = ""
        if team_filter != "All Teams":
            team_clause = f"AND t.TeamName = '{team_filter}'"

        player_streaks = q(f"""
            WITH ranked AS (
                SELECT
                    gl.PlayerID,
                    gl.Goals, gl.Assists, gl.Points,
                    gl.PlusMinus, gl.Shots, gl.TOI,
                    ROW_NUMBER() OVER (PARTITION BY gl.PlayerID ORDER BY gl.GameDate DESC) AS rn
                FROM PlayerGameLog gl
                JOIN Players pl ON gl.PlayerID = pl.PlayerID
                JOIN Teams t    ON pl.TeamID   = t.TeamID
                WHERE gl.Season = '2026-27'
                  {pos_clause}
                  {team_clause}
            )
            SELECT
                pl.FirstName || ' ' || pl.LastName          AS Player,
                pl.Position                                  AS Pos,
                t.TeamName                                   AS Team,
                COUNT(*)                                     AS "GP (L10)",
                SUM(r.Goals)                                 AS G,
                SUM(r.Assists)                               AS A,
                SUM(r.Points)                                AS PTS,
                ROUND(SUM(r.Points) * 1.0 / COUNT(*), 2)    AS "Pts/G",
                SUM(r.PlusMinus)                             AS "+/-",
                SUM(r.Shots)                                 AS SOG,
                ROUND(AVG(r.Goals) * 1.0, 2)                AS "G/G"
            FROM ranked r
            JOIN Players pl ON r.PlayerID = pl.PlayerID
            JOIN Teams t    ON pl.TeamID  = t.TeamID
            WHERE r.rn <= 10
              {pos_clause}
              {team_clause}
            GROUP BY pl.PlayerID, pl.FirstName, pl.LastName, pl.Position, t.TeamName
            HAVING COUNT(*) >= 5
            ORDER BY SUM(r.Points) DESC
            LIMIT 100
        """)

        if player_streaks.empty:
            st.info("No player gamelog data found for the selected filters.")
        else:
            def player_tier(pts):
                if pts >= 12:  return "🔥 On Fire"
                elif pts >= 8: return "🟢 Hot"
                elif pts >= 5: return "🟡 Average"
                elif pts >= 3: return "🟠 Cool"
                else:          return "🧊 Cold"

            player_streaks["Streak"] = player_streaks["PTS"].apply(player_tier)

            # Summary metrics
            if not player_streaks.empty:
                top = player_streaks.iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric("Hottest Skater", top["Player"], f"{int(top['G'])}G {int(top['A'])}A {int(top['PTS'])}PTS last 10")
                c2.metric("Avg Pts/G (L10)", f"{player_streaks['Pts/G'].mean():.2f}")
                c3.metric("Players Shown", len(player_streaks))

            st.divider()

            st.dataframe(
                player_streaks[["Player", "Pos", "Team", "Streak", "GP (L10)", "G", "A", "PTS", "Pts/G", "+/-", "SOG"]],
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            # Bar chart — top 25 by points in last 10
            st.markdown("### TOP 25 SKATERS — POINTS IN LAST 10 GAMES")
            top25 = player_streaks.head(25).copy()
            top25["Label"] = top25["Player"] + " (" + top25["Team"].str[:3] + ")"

            fig_p = px.bar(
                top25.sort_values("PTS", ascending=True),
                x="PTS", y="Label",
                orientation="h",
                color="PTS",
                color_continuous_scale=["#3B82F6", "#F59E0B", "#10B981", "#EF4444"],
                text="PTS",
            )
            fig_p.update_layout(
                paper_bgcolor="#0A0E1A", plot_bgcolor="#111827",
                font=dict(color="#F9FAFB"),
                xaxis=dict(gridcolor="#1F2937", title="Points"),
                yaxis=dict(gridcolor="#1F2937", title=""),
                height=700, margin=dict(t=20, l=200),
                coloraxis_showscale=False,
            )
            fig_p.update_traces(textposition="outside")
            st.plotly_chart(fig_p, use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 6 — STATS GUIDE
# ═══════════════════════════════════════════════════════════════
elif page == "Stats Guide":
    st.title("STATS GUIDE")
    st.caption("Definitions for every stat used in this model and dashboard")

    tab1, tab2, tab3 = st.tabs(["Possession & Shot Quality", "Goalie & Shooting", "Model Inputs"])

    with tab1:
        st.markdown("### Possession & Shot Quality Stats")
        st.markdown("*All possession stats are measured at 5-on-5 unless noted. Source: Natural Stat Trick.*")
        st.divider()

        stats = [
            ("CF% — Corsi For Percentage",
             "The percentage of all shot attempts (goals, shots on goal, missed shots, and blocked shots) taken by a team while that team is on the ice at 5-on-5.",
             "CF% = Shot Attempts For / (Shot Attempts For + Shot Attempts Against)",
             "A CF% above 50% means the team generates more shot attempts than they allow. It is the broadest measure of puck possession. League average is 50%."),

            ("FF% — Fenwick For Percentage",
             "Same as CF% but excludes blocked shots. Unblocked shot attempts (goals + shots on goal + missed shots) are considered a better proxy for shot quality than raw Corsi because blocked shots are partly a function of the opposing team's defense.",
             "FF% = Unblocked Attempts For / (Unblocked Attempts For + Unblocked Attempts Against)",
             "Generally tracks closely with CF%, but teams with shot-blocking defenses will show a bigger gap between their opponents' CF% and FF%."),

            ("xGF% — Expected Goals For Percentage",
             "The percentage of expected goals generated by a team, where each shot is weighted by its probability of being a goal based on shot type, location, and game situation.",
             "xGF% = xGoals For / (xGoals For + xGoals Against)",
             "This is the most predictive of the possession stats. A team can out-Corsi their opponent but still lose in xGF% if their shots come from bad angles. xGF% above 50% signals genuine shot-quality dominance. (Shown here as team context — the game model uses point-in-time Elo and goal-based form rather than season-aggregate xGF%.)"),

            ("HDCF% — High-Danger Corsi For Percentage",
             "Corsi percentage restricted to only 'high-danger' shot attempts — shots from the slot and the area directly in front of the net, roughly within 20 feet of center ice.",
             "HDCF% = High-Danger Attempts For / (High-Danger Attempts For + High-Danger Attempts Against)",
             "High-danger chances convert to goals at a much higher rate than perimeter shots. A team dominating HDCF% is generating the most dangerous looks in the game. Pairs with xGF% to tell the full possession story."),

            ("PDO",
             "The sum of a team's 5-on-5 save percentage and shooting percentage. Named after a user on the old Hockey's Future forums.",
             "PDO = SV% + SH%  (e.g. 0.923 + 0.080 = 1.003, displayed as 100.3)",
             "PDO regresses strongly toward 100 over a full season. Teams above 102 are likely getting lucky; teams below 98 are likely due for better results. It is used in the model as a luck/sustainability signal."),
        ]

        for name, what, formula, interpretation in stats:
            with st.expander(name, expanded=False):
                st.markdown(f"**What it measures:** {what}")
                st.code(formula, language=None)
                st.markdown(f"**How to read it:** {interpretation}")

    with tab2:
        st.markdown("### Goalie & Shooting Stats")
        st.divider()

        stats2 = [
            ("SV% — Save Percentage",
             "The fraction of shots on goal that a goalie stops.",
             "SV% = Saves / Shots On Goal Against  (e.g. 0.921 = 92.1%)",
             "League average is typically around 0.906–0.912. A full-season SV% above 0.920 is elite. In this dashboard, SV% is shown as a percentage (e.g. 92.1)."),

            ("SH% — Shooting Percentage",
             "The percentage of shots on goal that become goals for the team's skaters.",
             "SH% = Goals / Shots On Goal  (e.g. 10.5 means 10.5%)",
             "League average is roughly 8–10%. Like PDO, team-level SH% regresses toward the mean. Sustained high SH% usually indicates elite skaters or good puck luck."),

            ("GSAX — Goals Saved Above Expected",
             "How many more goals a goalie prevented compared to what an average goalie would have allowed given the same shot profile. Accounts for shot location, type, and danger level.",
             "GSAX = Expected Goals Against - Actual Goals Against",
             "Positive GSAX = goalie outperformed expectations; negative = underperformed. A full-season GSAX of +10 or more is an elite performance. (Shown here as team context — per-game goalie data isn't captured yet, so the game model doesn't use GSAX directly.)"),

            ("GF/G — Goals For Per Game",
             "Average number of goals scored per game across all situations (including power play and shorthanded).",
             "GF/G = Total Goals For / Games Played",
             "Reflects overall offensive output. Top teams typically sit above 3.5 GF/G. Pair with GA/G to assess net goal differential."),

            ("GA/G — Goals Against Per Game",
             "Average number of goals allowed per game.",
             "GA/G = Total Goals Against / Games Played",
             "Elite defenses/goaltending combinations allow under 2.5 GA/G. A team's GF/G minus GA/G gives their goal differential, one of the strongest predictors of playoff success."),

            ("FO% — Faceoff Win Percentage",
             "The percentage of faceoffs won by the team.",
             "FO% = Faceoffs Won / Total Faceoffs",
             "League average is 50%. Winning faceoffs gives a team possession to start shifts — especially valuable in the defensive zone and on draws after icing. Effect on outcome is modest but real."),
        ]

        for name, what, formula, interpretation in stats2:
            with st.expander(name, expanded=False):
                st.markdown(f"**What it measures:** {what}")
                st.code(formula, language=None)
                st.markdown(f"**How to read it:** {interpretation}")

    with tab3:
        st.markdown("### Model-Specific Inputs")
        st.caption("These are the differential metrics the model uses to compare the two teams in a given matchup.")
        st.divider()

        stats3 = [
            ("Goal Differential / Game",
             "The difference between the two teams' season-to-date goal differential per game, computed point-in-time (only games before the matchup).",
             "Goal Diff/GP = Home (GF-GA)/game - Away (GF-GA)/game",
             "Positive = home team has outscored opponents by more this season. One of the highest-weight features in the model."),

            ("Elo Edge",
             "The gap in the two teams' Elo ratings. Elo updates game-by-game (with home-ice and margin-of-victory) and carries across seasons, so it is fully leak-free.",
             "Elo Edge = Home Elo - Away Elo (before home-ice adjustment)",
             "Positive = home team is the stronger side by Elo. Elo and its win probability are the model's most important features."),

            ("HomeIce Differential",
             "A composite home-ice advantage score combining the home team's point-in-time home win rate and the away team's road win rate.",
             "HomeIce Diff = (Home home-W% - Away road-W%) x 6",
             "Some teams have significantly stronger home-ice advantage than others (e.g. loud arenas, altitude). This feature adjusts the model's baseline for each matchup."),

            ("Back-to-Back Flag",
             "Whether the home or away team is playing their second game in two nights.",
             "B2B = 1 if team played a game the previous calendar day, else 0",
             "Playing B2B meaningfully reduces win probability, especially for the team that also traveled. The model applies separate B2B penalties for home and away teams."),

            ("Model Confidence %",
             "The ensemble model's estimated probability that the predicted winner actually wins, expressed as a percentage.",
             "Confidence = max(P(home win), P(away win)) from the RF + GB ensemble",
             "65%+ = Strong pick. 55-65% = Lean. Under 55% = Toss-up. Model Accuracy shows how often each tier is right."),
        ]

        for name, what, formula, interpretation in stats3:
            with st.expander(name, expanded=False):
                st.markdown(f"**What it measures:** {what}")
                st.code(formula, language=None)
                st.markdown(f"**How to read it:** {interpretation}")

        st.divider()
        st.markdown("### Data Sources")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            **NHL Official API**
            - Schedules, scores & standings
            - Shot attempts (CF%), PDO
            - Player & goalie game logs, lineups
            """)
        with col2:
            st.markdown("""
            **Natural Stat Trick**
            - xGF%, HDCF%, GSAX
            - 2024-25 and 2025-26 seasons
            - Not available for 2026-27
            """)
        with col3:
            st.markdown("""
            **Hockey Reference**
            - Historical game stats
            - Team standings
            - Season-level aggregates
            """)

# ═══════════════════════════════════════════════════════════════
# PAGE — PLAYOFFS
# ═══════════════════════════════════════════════════════════════
elif page == "Playoffs":
    st.title("PLAYOFFS")
    seasons = list(pl.PLAYOFF_SEASONS)
    season = st.selectbox("Season", seasons, index=seasons.index(pl.DEFAULT_PLAYOFF_SEASON),
                          format_func=lambda s: pl.PLAYOFF_SEASONS[s])
    label = pl.PLAYOFF_SEASONS[season]
    rounds = pl.build_bracket(q(pl.playoff_games_sql(season)), pl.team_strength(q(pl.strength_sql(season))))

    def series_side(name, color, wins, prob, over, won, seed=""):
        state = ("won" if won else "lost") if over else ""
        odds = "" if over or prob is None else f"<span class='od'>{prob * 100:.0f}%</span>"
        wins_html = "" if wins is None else f"<span class='wn'>{wins}</span>"
        seed_html = f"<span class='seed'>{esc(seed)}</span>" if seed else ""
        won_style = f" style='color:{color}'" if state == "won" else ""
        wins_html = wins_html.replace("class='wn'", f"class='wn'{won_style}")
        return (f"<div class='sr {state}'>{seed_html}{dot(color)}"
                f"<span class='nm'{won_style}>{esc(name)}</span>{odds}{wins_html}</div>")

    def split_bar(p_hi, hc, oc):
        return (f"<div class='split'><span style='width:{p_hi * 100:.0f}%;background:{hc}'></span>"
                f"<span style='width:{(1 - p_hi) * 100:.0f}%;background:{oc}'></span></div>")

    if rounds:
        # ── Bracket and results ──
        final = next((r for r in rounds if r["round"] == 4), None)
        champ = final["series"][0]["winner"] if final and final["series"] else None
        live = any(not s["series_over"] for r in rounds for s in r["series"])
        st.markdown(f"## {label.upper()}")
        st.caption(f"{champ} won the Stanley Cup" if champ else
                   "Live series tracker with series-win odds" if live else "Results by round")
        if champ:
            show_html(f"<div class='champ' style='border-color:{team_color(champ)};background:{team_color(champ)}1F'>🏆 <b>{esc(champ)}</b> — Stanley Cup champions</div>")

        for r in reversed(rounds):
            st.markdown(f"### {r['name'].upper()}")
            cols = st.columns(2)
            for i, s in enumerate(r["series"]):
                hi, opp = s["home_ice_name"], s["opp_name"]
                hc, oc = match_colors(hi, opp)
                hw, ow = s["hi_wins"], s["opp_wins"]
                if s["series_over"]:
                    lead = f"🏆 {s['winner']} wins {max(hw, ow)}–{min(hw, ow)}"
                elif hw != ow:
                    lead = f"{hi if hw > ow else opp} leads {max(hw, ow)}–{min(hw, ow)}"
                else:
                    lead = f"Series tied {hw}–{ow}"
                conf_tag = "" if s["conf"] == "Final" else esc(s["conf"])
                with cols[i % 2].container(border=True):
                    show_html(
                        f"<div class='sr-head'><span>{esc(lead)}</span><span>{conf_tag}</span></div>"
                        + series_side(hi, hc, hw, s["win_prob_hi"], s["series_over"], s["winner"] == hi)
                        + series_side(opp, oc, ow, s["win_prob_opp"], s["series_over"], s["winner"] == opp)
                        + ("" if s["series_over"] else split_bar(s["win_prob_hi"], hc, oc)))
                    with st.expander(f"Game log ({len(s['games'])})"):
                        st.dataframe(pd.DataFrame(s["games"]).rename(columns=str.title),
                                     use_container_width=True, hide_index=True)
        st.caption("Series odds use regular-season points % and shot share, plus home ice (≈+4% per home game).")

    elif season == pl.RACE_SEASON:
        # ── Playoff race: "if the playoffs started today" ──
        st.markdown(f"## {label.upper()}")
        try:
            race = playoff_race()
        except Exception as e:
            st.error(f"NHL standings unavailable right now ({e}). Try again in a few minutes.")
            st.stop()
        as_of = (datetime.strptime(race["as_of"], "%Y-%m-%d").strftime("%B %d").replace(" 0", " ")
                 if race["as_of"] else "today")
        st.caption(f"Playoff race through {as_of} — the bracket below is who'd play if the season ended today")
        legend = " · ".join(f"<span class='clinch'>{k}</span> {esc(v)}" for k, v in pl.CLINCH_LEGEND.items())
        show_html(f"""<div class='race-x'>
            <div><b>How teams get in:</b> the top 3 in each division, plus 2 wild cards per conference (the next-best point totals).</div>
            <div><b>Ties</b> are broken by points %, then regulation wins, regulation + OT wins, total wins, head-to-head, goal differential, and goals for.</div>
            <div><b>Clinch marks:</b> {legend}. They appear as teams lock up spots (or get eliminated) late in the season.</div>
            </div>""")

        def race_table(rows, wild):
            head = ("<tr><th></th><th>Team</th><th class='n'>GP</th><th class='n'>PTS</th><th class='n'>P%</th>"
                    "<th class='n'>RW</th><th class='n'>GD</th><th class='n'>L10</th>"
                    + ("<th class='n'>vs line</th>" if wild else "") + "<th class='n'>Left</th></tr>")
            body = []
            for i, r in enumerate(rows):
                cls = ("in" if r["in"] else "out") + (" cut" if wild and i == 2 else "")
                clinch = f"<span class='clinch' title='{esc(pl.CLINCH_LEGEND.get(r['clinch'], ''))}'>{esc(r['clinch'])}</span>" if r["clinch"] else ""
                line = "—" if r.get("vs_line") is None else f"{r['vs_line']:+d}"
                line_cls = "w" if (r.get("vs_line") or 0) > 0 else "l" if (r.get("vs_line") or 0) < 0 else ""
                body.append(
                    f"<tr class='{cls}'><td class='seed'>{esc(r['seed'])}</td>"
                    f"<td>{dot(team_color(r['team']))}{esc(r['team'])}{clinch}</td>"
                    f"<td class='n'>{r['gp']}</td><td class='n'><b>{r['pts']}</b></td><td class='n'>{r['pt_pct']}</td>"
                    f"<td class='n'>{r['rw']}</td><td class='n'>{r['gd']:+d}</td><td class='n'>{esc(r['l10'])}</td>"
                    + (f"<td class='n {line_cls}'>{line}</td>" if wild else "")
                    + f"<td class='n'>{r['games_left']}</td></tr>")
            return f"<div class='rt-wrap'><table class='rt'><thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>"

        for c in race["conferences"]:
            st.markdown(f"## {c['name'].upper()} CONFERENCE")
            show_html("<div class='sub-t'>If the playoffs started today</div>")
            matchups = [m for b in c["bracket"] for m in b["series"]]
            cols = st.columns(2)
            for i, m in enumerate(matchups):
                hc, oc = match_colors(m["hi"], m["opp"])
                fav = m["hi"] if m["win_prob_hi"] >= 0.5 else m["opp"]
                with cols[i % 2].container(border=True):
                    show_html(
                        f"<div class='sr-head'><span>{esc(m['label'])}</span><span>{esc(m['hi_seed'])} has home ice</span></div>"
                        + series_side(m["hi"], hc, None, m["win_prob_hi"], False, False, m["hi_seed"])
                        + series_side(m["opp"], oc, None, m["win_prob_opp"], False, False, m["opp_seed"])
                        + split_bar(m["win_prob_hi"], hc, oc)
                        + f"<div class='split-lbl'><span>Projected series winner: <b>{esc(fav)}</b></span></div>")
            show_html("<div class='sub-t'>Division leaders</div>")
            cols = st.columns(2)
            for i, d in enumerate(c["divisions"]):
                with cols[i % 2]:
                    st.markdown(f"**{d['name']}**")
                    show_html(race_table(d["teams"], False))
            show_html("<div class='sub-t'>Wild card race</div>" + race_table(c["wildcard"], True))
            st.caption("Dashed line = playoff cut-off. \"vs line\" is points ahead of the first team out "
                       "(wild-card holders) or behind the last wild card (everyone chasing).")
    else:
        st.markdown(f"## {label.upper()}")
        st.info(f"No {label} data yet.")
