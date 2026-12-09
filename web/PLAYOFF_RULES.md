# NHL playoff format and standings rules

Reference for the Playoffs page (`/api/playoffs` in `server.py`). Collected
December 2026. NHL.com's rules pages were returning error pages, so the format
and tiebreakers below come from Wikipedia ("Stanley Cup playoffs" and
"Season structure of the NHL", the latter edited 5 Dec 2026). Re-check against
NHL.com once it loads.

## 2026-27 season
- 84-game regular season (was 82). `GAMES_PER_SEASON` in `server.py`.
- No playoff format change found.

## Who qualifies (16 teams, 8 per conference)
- Top 3 in each division qualify.
- 2 wild cards per conference: the next 2 best point totals among everyone
  else in the conference, regardless of division.

## First round pairings (per conference)
- The division winner with the better record plays WC2.
- The other division winner plays WC1.
- 2nd vs 3rd in each division.
- Bracket is fixed (no reseeding). The division-bracket winners meet in round 2,
  then the conference final, then the Stanley Cup Final.

## Home ice
- Rounds 1–2: the higher seed.
- Conference final and Final: the better regular-season record (tiebreakers below).
- Best-of-7, 2-2-1-1-1: the home-ice team hosts games 1, 2, 5 and 7.

## Standings tiebreakers (teams tied on points)
1. Fewer games played (i.e. higher points %; only matters mid-season)
2. Regulation wins (RW)
3. Regulation + overtime wins (ROW, no shootouts)
4. Total wins
5. Head-to-head points (odd home game excluded when home games are unequal)
6. Goal differential
7. Goals for

Sources disagree slightly on step 1. The site does not compute tiebreakers
itself: the NHL standings feed (`api-web.nhle.com/v1/standings/now`) already
ranks teams with `divisionSequence`, `conferenceSequence` and
`wildcardSequence`.

## Clinch letters
Shown when the feed's `clinchIndicator` is set (they appear late in the season):

| Letter | Meaning |
|---|---|
| x | Clinched playoff spot |
| y | Clinched division |
| z | Clinched conference |
| p | Clinched Presidents' Trophy (best record) |
| e | Eliminated |

These letters follow NHL.com's standings legend. The fetch couldn't confirm
them, so check the legend once the first teams clinch in March–April 2027. If
the feed sends a letter not in this table, the page shows the raw letter.

## Switching the site to the 2027 playoffs
When 2026-27 playoff games are loaded into `Games` (GameType = 'Playoffs'), the
2027 option on the Playoffs page shows the real bracket on its own. To make it
the default, set `DEFAULT_PLAYOFF_SEASON` in `playoff_logic.py` (used by both `app.py` and `web/server.py`).
