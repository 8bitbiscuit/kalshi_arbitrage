# CS2 player-prop model: plan and how to run it

Goal: for each current "Maps 1-2 Kills" / "Maps 1-2 Headshots" line (PrizePicks, Underdog, Sleeper,
optionally every book PickFinder tracks), predict whether the player goes over or under, using a
gradient-boosted decision trees trained on CS2 match history.

```
bo3.gg API ──history.py──▶ data/maps.csv ──model.py train──▶ data/model_*.joblib
                                                              │
DFS / PickFinder ──lines.py──▶ data/lines.csv ──model.py predict──▶ data/picks.csv
                         └──▶ data/lines_history.csv ─┐
PickFinder history ──pickfinder.py──▶ data/prop_history.csv ─┴─model.py backtest──▶ data/backtest.csv
```

## Run it

```bash
pip install -r cs2props/requirements.txt
python -m cs2props.history          # first run about 1 hour (all of CS2); later runs take a minute
python -m cs2props.model train      # prints honest test metrics, saves the two models
python -m cs2props.model compare    # gradient boosting vs a single decision tree on the same test data
python -m cs2props.lines            # current lines from PrizePicks, Underdog, Sleeper (no login)
python -m cs2props.model predict    # prints and saves picks, best edge first
python -m cs2props.pickfinder history            # past lines + results from PickFinder (your login)
python -m cs2props.model backtest                # grade the model on them (or: backtest data/lines_history.csv)
python -m pytest cs2props -q        # self-checks (leakage, probabilities, name matching, end to end)
```

Daily: `history` then `lines` then `predict`. Retrain weekly or after big roster moves.

## 1. Training data: bo3.gg, not HLTV

| Source | Has per-map kills + HS? | Access | Verdict |
|---|---|---|---|
| **bo3.gg API** (`api.bo3.gg/api/v1`) | Yes, plus ADR, KAST, map, round score, winner, both team ids | Open JSON, no key, about 1 req/s is fine | **Primary.** About 77k finished CS matches (2020 onward), 150k maps, tiers S to D including the tier-C Brazilian events in the screenshots |
| HLTV.org | Yes (`/stats/matches/mapstatsid/...`) | Cloudflare challenge; Terms §2.2 ban scraping | Fallback only, from a home connection with a headed browser (SeleniumBase CDP mode), 4-8 s between pages |
| PickFinder | Only each player's last few results | Login, paid | Not a training source |

What `history.py` pulls: `GET /matches?with=teams,games,game_players&sort=start_date&page[limit]=50`, which
returns 50 matches with every map and every player's box score in one request. That is about 1,500
requests for all of CS2 (since 2023-09-27), versus about 150,000 for the per-map endpoint. One row per
player per map goes to `data/maps.csv`.

Checked against real settlement: Sleeper's own "last 10 results" for 165 player-matches equalled the
bo3.gg sum over maps 1 and 2 exactly, overtime included.

Data problems found in the real download, and how the code handles them:

| Problem | How common | Handling |
|---|---|---|
| Rows with no headshots/ADR/KAST are partial live snapshots, so kills run about 20% low (5.45 vs 6.68 total kills per round). Example: one map with 10 kills in total here vs 137 in the full scoreboard | About 20% of maps before March 2026, none since | Dropped. A new match is only saved once every map is complete |
| Headshots larger than kills (values like 810) | 31 maps on 2025-10-27/28 | Map dropped |
| Fewer than 13 rounds (forfeit or abandoned) | About 110 maps | Map dropped |
| Rows with no player id | 36 rows | Dropped |
| Map order in `games[]` is reversed, and the nested `player.team_id` is today's team | Always | Sorted by `number`; the row-level `team_id` is used |
| Box scores arrive late | Common for fresh matches | Each run re-checks the last two days |

## 2. Features (all computed strictly before the match starts)

The same things PickFinder shows in the screenshots, built so nothing from the predicted match leaks in:

| Feature | Meaning | Screenshot equivalent |
|---|---|---|
| `kills_l20`, `headshots_l20` | Average per map over the last 20 maps | L10 / L15 averages |
| `kpr` | Kills per round over the last 20 maps | KPR in Map Stats |
| `hs_pct` | Headshots / kills over the last 20 maps | HS % |
| `map_factor` | The player's KPR on the two maps most likely to be played, divided by their overall KPR. The two maps are the ones **both teams** played most in their last 15 maps (ties go to the first alphabetically). Each map's KPR is all-time, shrunk toward the overall KPR with a 100-round prior | Maps tab's 2 most likely maps + Role tab's Map Stats KPR |
| `win_prob`, `elo_opp` | Map-level Elo built from every bo3.gg result; win probability for the player's team and opponent strength. A team id seen for the first time (a roster moving org, e.g. LP to BARCA) starts from its players' previous teams' ratings. When a line carries the market's moneyline (from PickFinder, by default whenever its login is set), its win chance replaces the Elo's `win_prob` (see section 4) | Moneyline implied win % |
| `sched_gap` | Today's opponent Elo minus the mean pre-match Elo of the player's last 20 opponents, so a 20-map average earned against weaker (or stronger) teams than today's is not taken at face value. Unlike `elo_opp` it doesn't drift with Elo inflation | Opponent rank vs recent schedule |
| `tier` | The event's bo3.gg tier, S, A, B, C or D as 0 to 4 (S is Majors, IEM and BLAST; no D events since mid-2025). Training uses each match's own. `predict` finds the match in bo3.gg's schedule (`data/upcoming.csv`, saved by `history`): the two teams' listing nearest the line's start, within a day. Otherwise it uses the tier of the team's last match before the line | Event tier |

Dropped in December 2026 as too small to matter: `kills_l5`, `adr_l20`, `kast_l20`, `maps_played` and
`rounds_l20` (still used inside `kpr`).

Why map pool, not actual maps: lines lock before the veto, and bo3.gg has had no veto data since
mid-September 2026. Using the actual maps in training but not at prediction time would teach the model
something it can't use live. PickFinder's Maps tab names the two most likely maps from each team's picks and
bans over 30 days. Using them at prediction time is waiting on that tab's endpoint, which a `discover` run
will show.

Why our own Elo instead of the sportsbook moneyline: there is no history of pre-match odds (bo3.gg only
keeps the last, post-result price), so a book price can't be a training feature. Elo is computed the same
way in training and live. At prediction time, though, the market's win chance (PickFinder's props list,
section 4) replaces the Elo's `win_prob` where a line has it: the model then reacts to the market's view of
the matchup with the response it learned for Elo.

## 3. Model

- **Target:** maps 1-2 kills (and a second model for headshots), for every player in every BO3/BO5 that
  reached map 2. A *regression* model, because there are no historical lines to label over/under.
- **Model:** gradient boosting (`HistGradientBoostingRegressor`). It is hundreds of small decision trees,
  each fitted to the errors the earlier ones still make, added up in small steps. Early stopping ends
  training once new trees stop helping. A single decision tree is still available (`MODEL = "tree"`, or
  `backtest <csv> tree`) for comparison.
- **Over/under probability:** each validation result gives a held-out error `z = (actual − predicted) / √predicted`.
  The z values are centred so a level shift between periods doesn't bias every pick. P(over 30.5) is
  the share of z values for which `projection + z·√projection` lands above 30.5. Counting stats spread
  like √mean, so one z distribution fits 15-kill and 35-kill players alike. Whole-number lines
  (PrizePicks posts 35, 27, ...) get push handling.
- **Tuning:** loss (squared error or Poisson, which suits counts), learning rate 0.05 or 0.1, and 15 or
  31 leaves per tree, chosen on a validation slice by MAE. Both stats chose Poisson, 0.05 and 15.
- **Split by time:** oldest 70% train, next 15% validate (tuning and the error spread), newest 15% test.
  The saved model is then refit on all of it, so it has seen the latest matches (it used to leave out the
  newest 15%, which made every model a few months stale).
- **What `train` prints:** test MAE of the model versus the naive "2 × 20-map average", a stand-in-line
  hit rate (optimistic, since real books are sharper than a 20-map average), Brier score versus a coin
  flip, and the top features (how much the test error rises when each feature is shuffled).

### Results on real data

Trained on bo3.gg data from July 2025 to October 2026, about 90,000 player-series. Tested on the newest
15% (2026-09-16 to 2026-10-30), which the model never saw:

| | Kills, maps 1-2 | Headshots, maps 1-2 |
|---|---|---|
| **Gradient boosting**, mean absolute error | **6.03** | **3.83** |
| Single decision tree | 6.08 | 3.87 |
| Naive "2 × 20-map average" | 6.33 | 3.97 |
| Gain over the tree, paired 95% band | 0.054 ± 0.018 | 0.035 ± 0.011 |
| Brier on the stand-in line, boosting / tree (0.250 = coin flip) | 0.235 / 0.237 | 0.238 / 0.241 |
| Distinct projections on the 13,618 test rows, boosting / tree | 6,768 / 54 | 7,184 / 56 |
| Most important features | kills per round, map factor, win probability, opponent Elo | 20-map headshots, HS% |

Boosting beats the single tree on both stats by a small margin that the paired test says is real. It
also gives every player their own projection: the tree put everyone into about 55 groups that shared one
number each.

Backtest on stand-in lines (6,802 lines on real September-October series, trained on data before
September), boosting vs tree:

| | Gradient boosting | Single tree |
|---|---|---|
| Hit rate (±2.3 points) | 61.4% | 60.7% |
| ROI | 14.2% | 12.8% |
| Hit rate on bets with 10%+ edge | 71.3% | 67.0% |

The stand-in lines are softer than real books, so only the comparison means anything, and the overall
gap is inside the noise. Both models also predicted P(over) about 5 points too low in that period (traced
in November to stale models and Elo inflation, not kill levels, which were flat: see below). Real
PickFinder lines are the deciding test.

On the 2026-10-30 slate (156 lines), projections averaged within 0.03 kills and 0.21 headshots of the
books' lines (standard deviations 1.5 and 1.4). The model agrees with the books on level, so any edge
lives in disagreements of 1-2 kills. That is also why the stand-in hit rate (about 60%) is no guide to
real profit.

### November 2026: why it leaned UNDER, and what moves kills

The first real backtest (3,210 lines, 2026-08-04 to 11-03) bet UNDER 1,726 times and OVER 597 times, with
mean P(over) 0.456 against an actual over rate of 0.495. Replaying that window on all bo3.gg series since
the CS2 launch (174,165 player-series, model trained before 08-04):

- **League levels were flat** (maps 1-2 kills 28.5-29.1 every quarter since 2023), so the lean was the model.
- **Stale models.** The saved model left out the newest 15% of data, and the backtest used one model for three
  months: kills bias grew from -0.1 in August to +1.0 in early November. Fixed (refit on all rows, monthly).
- **Elo inflation.** Tier S/A opponents' mean Elo rose from 1555 (late 2023) to 1919 (late 2026), so a model
  that learned "1850 = elite" under-projected tier-1 players: their actual kills beat the model's median 53.2%
  of the time. `sched_gap` (today's opponent against the ones behind the player's averages) fixed it.
- **Blowouts matter after the fact, not before.** Knowing the actual rounds of maps 1-2 would cut kills MAE
  from 6.04 to 4.95, and losing 0-2 in under 35 rounds leaves a player at 0.56× their usual kills (a blowout
  win: 0.95×). But expected closeness correlates only -0.14 with the actual rounds, and a dedicated pre-match
  rounds model explains under 3% of their variance. Player-based ratings from round scores predicted map
  winners better than the Elo (log-loss 0.639 vs 0.645) yet moved kills MAE by under 0.1%. One trace
  remains: heavy underdogs (Elo win chance 20-35%) are over-projected by about 0.3 kills in both windows,
  mostly in tiers B-D. A dedicated blowout model didn't fix it reliably; the market's win probability is the
  likeliest input that would.
- **Maps barely matter.** Even the *actual* maps 1-2 (the player's KPR on them, each team's strength on them)
  left kills MAE at 6.05, though the map-pool guess catches only 45% of the maps played.

Same test window, production code:

| | Kills MAE | Kills bias | Actual above the model's median, all / tier S/A | Headshots bias |
|---|---|---|---|---|
| Before | 6.050 | +0.16 | 50.8% / 53.2% | +0.15 |
| After (refit on all rows, `sched_gap`) | 6.040 | -0.02 | 50.0% / 50.0% | +0.04 |

Tried and dropped (no gain on both the May-August and the August-November windows): ratings from round
scores, team or player based, with per-map strength; expected closeness and blowout features; long-run
form (100-map KPR, kill share, team round share); tier (a feature again since December, see below); a win-chance gap; fitting the stat as a ratio to the
player's own average (it fixes top-decile headshots, +0.34 to +0.18, but shifts the bias to the bottom decile).

### December 2026: nine features, a two-map factor, event tier

Measured before switching, on every bo3.gg series from October 2023 to December 2026 (183,958 player-series).
Each variant was trained on the oldest 70% of a window and scored on its newest 15%, all with the same
settings (Poisson, 0.05, 15 leaves). Each cell is the change in kills MAE against the 13-feature model,
paired per match, with its 95% band. Refitting alone moves MAE by about 0.005, so smaller gaps are noise.

| Kills MAE | Sep-Dec 2026 (26,122 rows) | Apr-Jul 2026 (20,540 rows) |
|---|---|---|
| 13 features (before) | 6.072 | 6.106 |
| 9 features, old map factor, no tier | +0.013 ± 0.008 | +0.005 ± 0.007 |
| 9 features, two-map factor, no tier | +0.017 ± 0.009 | +0.018 ± 0.009 |
| **In use: two-map factor and tier** | **+0.030 ± 0.010** | **+0.027 ± 0.013** |
| No map factor at all | +0.050 ± 0.013 | +0.051 ± 0.014 |
| All-time KPR ÷ 20-map KPR in place of a map factor | -0.000 ± 0.009 | +0.007 ± 0.011 |
| Two-map factor plus that ratio | +0.007 ± 0.009 | +0.006 ± 0.010 |
| Two-map strength against the player's all-time KPR, plus that ratio | -0.002 ± 0.009 | +0.006 ± 0.010 |

Headshots (3.869 and 3.849 before) moved by 0.007 or less in every row but the two without long-run
information (+0.014 to +0.016).

- **The old map factor worked as long-run form, not as maps.** It set all-time per-map KPR against the last
  20 maps, so it carried the player's all-time level. A ratio of all-time to 20-map KPR does as well with no
  maps in it. On top of that ratio, how good the player is on the two likeliest maps adds nothing measurable.
  Narrowing the factor to two maps is what cost most of the accuracy.
- **The two-map guess** from both teams' last 15 maps names 45% of the maps played as maps 1 and 2. For QUAZAR
  vs NAVI Junior on 2026-12-20 it named Mirage and Cache, as PickFinder's Maps tab did.
- **Tier** made no consistent difference (-0.005 to +0.013 depending on window and features), as in November.

## 4. Current lines

All verified live on 2026-10-30, no login or browser needed:

| Book | Endpoint | Notes |
|---|---|---|
| PrizePicks | `partner-api.prizepicks.com/projections?league_id=265` | Main `api.prizepicks.com` is DataDome-blocked; the partner host is open. Standard lines only (goblin/demon are over-only). Combo props ("A + B + C", a sum of several players) are dropped for every book; PrizePicks' own `combo` flag isn't used, as it also marks single players. No price, so breakeven defaults to 54.3% |
| Underdog | `api.underdogfantasy.com/v1/over_under_lines?sport_id=CS` | Standard pick'em payout, so the same default breakeven as PrizePicks. The feed's `-112` tag is not what a pick'em entry pays |
| Sleeper | `api.sleeper.app/lines/available` + `/players/cs` + `/scores/lines_game_picker` | Payout multipliers converted to American odds (1.78 → -128, as in the screenshot) |
| PickFinder (optional) | `api-v2.pickfinder.app/props?sport=cs2` with the logged-in `__session` token | Replaces the screenshot + OCR. Adds DraftKings Pick6, Dabble, ParlayPlay, ThunderPick, and others. **Untested**, needs your login |
| The market's moneyline (with PickFinder) | `/props?moneylines=1` items' `team_ml_percent` (Thunderpick's series moneyline with the vig removed, e.g. Legacy -200 / B8 +140 is 0.6154 / 0.3846), or `team_ml` / `opponent_ml`; a match the list leaves unpriced is read from one of its players' `/players/{id}/props` | Turned into the chance to win a map (best of 3, maps independent) so it means what the Elo `win_prob` means. Each line gets PickFinder's listing of the same two teams nearest its start, within a day, as `market_win_prob` (the opponent's lines 1 - it), and the model uses it in place of the Elo's. PickFinder's listings and the books' lines are matched to bo3.gg together, so a book needn't name a team as PickFinder does, and a listing whose player bo3.gg doesn't know still counts by its team names. If the moneyline fails (a `maps.csv` cut short by a killed `history` run), `lines` still saves the lines. `lines` and `predict` print how many lines had it |

Every scrape is appended to `data/lines_history.csv`.

## 5. Prediction

`predict` keeps the maps 1-2 kills/headshots lines, then matches each to bo3.gg:

- **Teams:** exact match after dropping words like Team, Esports, Gaming and CS ("Team Vitality" → "vitality"). Fuzzy team matching was wrong every time it fired in a two-month replay ("PRIVATE" → "Privateer"), so it isn't used. A name bo3.gg doesn't use is the team that most of the players listed under it play for, when 2 or more do: Underdog lists NAVI Junior's players under "Natus Vincere Junior", which then matches QUAZAR's lines against that name too. A name with only one such player stays unknown, as that player could be a namesake; a player counts once however many lines or bo3.gg profiles he has, and a blank name is no team. The backtest matches its whole file at once, so a name is learned from every month, and takes each player's team from the bo3.gg series that settles the line: a name points to the players' current team, which months back may not be the one they played for.
- **Players:** exact name on that team first, then exact name anywhere (transfers), then a close name
  on that team (Sleeper's "MaxOff" is bo3.gg's "max"). When the matched player's last team differs
  from the line's, `matched` shows it, e.g. "pr (MOUZ)", because a namesake on another team is the one
  mis-join names alone can't rule out.
- **Features:** computed as of the line's start time. The event tier comes from bo3.gg's schedule (the two
  teams' listing nearest the line's start, within a day), else from the team's last match before the line;
  `predict` prints how many lines the schedule covered (`scheduled` in picks.csv).
- **Unmatched opponents:** a line whose opponent can't be matched gets NO DATA rather than being
  scored against an average team.

The output shows only the books in `MY_BOOKS` (PrizePicks and Underdog; set in `model.py`), sorted by edge.
The other books' lines are still fetched, archived and backtested:

| Column | Meaning |
|---|---|
| `matched` | The bo3.gg player used. Eyeball it: stand-ins and renamed players are the main mis-join risk |
| `other_books` | Every other book's line on the same prop (player, opponent, stat), Sleeper's included, e.g. `sleeper 32.5, dabble 31.5`. A line below the others favours the over, one above them the under |
| `proj` | Projected maps 1-2 total |
| `elo_win`, `market_win` | The chance the player's team wins the series: our Elo's, and the market's moneyline with the vig removed (PickFinder's "Implied Win %"). The model itself uses the chance to win a map, which for a best of 3 is lower (63% for the series is 59% a map); picks.csv keeps those as `elo_win_prob` and `market_win_prob` |
| `p_over`, `p_under` | Probabilities |
| `edge` | Probability minus the breakeven implied by the price |
| `pick` | OVER / UNDER / PASS / NO DATA |

## 6. How to know whether it works: backtest on real past lines

The stand-in check in `train` can't prove an edge against real books. Only real past lines can, and there
are two sources:

| Source | Command | What it gives |
|---|---|---|
| PickFinder prop history (about 6 months, main lines only) | `python -m cs2props.pickfinder history` | `data/prop_history.csv`: past lines and results for every player with a prop up today. Run it on several days to cover more players |
| Our own archive | every `lines` run appends to `data/lines_history.csv` | Exact closing lines and prices from PrizePicks, Underdog and Sleeper, from now on |

`python -m cs2props.model backtest [csv]` then grades the model on those lines:

- **Matching:** each line is first matched to its own bo3.gg series: same player, same opponent, starting
  within 90 minutes. Book and bo3.gg times differ by minutes, while same-day rematches are 2+ hours apart.
  Lines whose series isn't in bo3.gg are not graded rather than graded against the wrong match.
- **No look-ahead, walk-forward:**
  - Each calendar month's lines are scored by trees refit on every match that started at least a day
    before that month (so all had finished; settings tuned once, on the first month), like a regular
    `train` would. A single model fitted before the first line was up to three months stale by the last one.
  - Features are taken strictly before the *earlier* of the book's and bo3.gg's start time. Books and
    PickFinder often list a start a few minutes after bo3.gg does, and using the later time let the graded
    match into its own features (a test now checks this).
- **Closing line:** for our archive, each book's last snapshot before that time, one per series.
- **Results** come from the file (what settled) and are cross-checked against bo3.gg. The agreement rate
  is printed.
- **The report** covers:
  - hit rate with its 95% band, versus breakeven. The band counts distinct player-series, because the
    same line at three books is one outcome, not three
  - units won and ROI at each line's own price
  - all of that split by edge bucket, stat, OVER/UNDER and book
  - "always over / always under" baselines
  - a calibration table (predicted P(over) vs actual)
  - by likely blowout: the bets with and without matches where a team has `BLOWOUT` (25%) or less to win the
    series (the market moneyline where known, else our Elo), the blowouts split into underdog/favorite and
    OVER/UNDER, to check whether a big underdog's low line draws OVERs that the expected beating sinks
  - line shopping: where two books post different lines on one series, how often the side the gap favours
    wins (over at the lower line, under at the higher), with no model at all. Our archive's lines are only
    compared within one scrape; PickFinder's carry no time, so there the two lines may never have coexisted
- **Calibrated against the books.** The model never sees the line, so it is overconfident whenever it
  disagrees with it (in the first real backtest the 10%+ edge bets hit 48%, worse than the 0-5% ones). The
  backtest fits `P(over) = sigmoid(a + b × logit(model P(over)))` per stat on graded lines, walk-forward (a
  month is calibrated only on lines settled before it began), and reports the calibrated picks next to the
  raw ones. `b` is how much of the model's disagreement with the line is real (1 all of it, 0 none) and `a`
  is its lean to one side: watch `b` when changing features. A stat needs 300 decided lines to be
  calibrated at all (smaller samples give wild fits). The fit on all graded lines is saved to
  `data/calibration.joblib` (a smaller file never replaces it), and `predict` uses it while the feature
  list and model kind are unchanged.
- **Per-line results** go to `data/backtest.csv` (raw and `_cal` columns).

Only trust the picks if the hit rate beats breakeven by more than the band. At 500 bets the band is
about ±4.5 points, so a 58% hit rate at a 54.3% breakeven is not yet proof.

**How `pickfinder history` gets past lines.** A logged-in `discover` run on 2026-11-02 found the request
behind the Prop History panel. It is a website route, keyed by the player's OpticOdds id:

```
https://www.pickfinder.app/api/players/{player_oo_id}/props/historical?stat=Maps%201-2%20Kills
```

It returns one entry per past match with the line, each book's prices and the market's moneyline as of
then (`teamOdds: {implied: 0.3882, american: 138}`, `opponentOdds: {implied: 0.6118}`, vig removed), but no
result. The moneyline becomes each row's `market_win_prob`, which the backtest uses in place of the Elo. Its match key is the scheduled US Eastern date plus the opponent's id, which is
the same id the player's game log (`/players/{id}/gamelog`) uses. So each entry is joined to the series
against that opponent within a day of that date, and the result is the sum of maps 1 and 2 from the
game log:

- **Skipped, not guessed:** entries with no such series (not played yet, or the player sat out a map) or
  two equally close ones.
- **Each book's own line:** a book's line can differ from the entry's. PrizePicks' is read from its link,
  e.g. 28.5 where the entry says Underdog's 26.5.
- **Main lines only:** goblin, demon and other one-sided lines are dropped.

Checked on huNter's real responses: 20 of his 22 entries matched a series. The other two were an
unplayed match and one missing from his game log. The backtest then matched all 21 resulting lines to
bo3.gg, and PickFinder's results agreed with bo3.gg on all 21. The scraper's login and paging around
these calls are still untested end to end, because they need your login.

PickFinder's prices for pick'em apps are its per-pick equivalents: -119 for PrizePicks, -107 to -115 for
Underdog. The backtest uses them as given.

`discover` stays available for when PickFinder changes its site. It records every PickFinder data request
a player page makes, with responses, while you click around (Prop History, then the Role and Maps tabs), and
saves them to `data/pickfinder_debug/`.

Scraping many player histories is heavier use than the app's own pages make. The code waits 1 s per
request, but check PickFinder's terms before running it often.

Next steps, in order of value:

- **Check the market's moneyline on past lines.** `pickfinder history` now keeps it (`teamOdds`), so a backtest
  reports whether it beat our Elo ("Market win chance on N graded lines: projection error ..."). Re-run
  `history` first: lines saved before this have no moneyline. On bo3.gg, a 20-point drop in win chance moves
  the projection by -0.38 kills on average (up to -1.8); a rise barely moves it, as blowouts hurt the loser.
- **A classifier trained on real lines**, beyond the two-number calibration, once there are several
  thousand graded lines: `(features, line) → over?`.

## 7. Known limitations

- **Maps 1-2 only.** Maps 1-3 needs P(map 3 is played). Thunderpick's `total_maps_over_2_5` price on
  bo3.gg could supply it, but only for some matches.
- **Settlement rules.** The data matches Sleeper's settlement exactly. PrizePicks and Underdog rules on
  overtime, stand-ins and forfeits are unverified; read their help pages.
- **Stand-ins and new rosters.** A player with fewer than 5 maps of history gets NO DATA. A renamed
  player can be fuzzy-matched to the wrong person, so check `matched`.
- **Duplicate player ids.** bo3.gg sometimes splits one person's history across two ids. The most
  recently active id wins.
- **Terms of service.**
  - bo3.gg asks for attribution and marks its robots.txt `ai-train=no`.
  - HLTV bans scraping.
  - Automated use of the DFS apps and PickFinder may breach their terms.
  - Keep request rates low (the code waits about 1 s per request) and use this for personal research.

## Breakeven for pick'em apps

PrizePicks and Underdog pay per entry, not per pick, so `DEFAULT_ODDS` in `model.py` (-119, i.e. 54.3%
per pick, about a 5/6-pick flex entry) sets their breakeven. Change it to match how you play: a 2-pick
power play paying 3x needs about 57.7% per pick (`DEFAULT_ODDS = -137`). Sleeper's per-pick multipliers
and PickFinder's sportsbook prices are used as given.

## Credentials

Never put passwords in code. For PickFinder (`lines` uses it whenever they are set), set them in the environment:

```bash
export PICKFINDER_EMAIL='you@example.com'
```

```bash
export PICKFINDER_PASSWORD='...'
```

The password in the original script has been shared and should be changed.
