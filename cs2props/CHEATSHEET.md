# cs2props cheatsheet

Run everything from the folder that contains `cs2props/`. All files are read from and written to `data/`.

## Setup

```bash
pip install -r cs2props/requirements.txt
```

## Daily routine, in this order

1. Download new match results from bo3.gg, then its schedule of upcoming matches with each one's event tier
   (a model feature). On a first run you can add a start date such as `2025-01-01`.

```bash
python -m cs2props.history
```

2. Fetch current lines from PrizePicks, Underdog and Sleeper. When your PickFinder login is set (below), it also
   pulls every book PickFinder tracks and each match's market moneyline, which `predict` uses as the win chance
   instead of our own Elo. Both print how many lines had a moneyline. Add `--no-pickfinder` to skip it.

```bash
python -m cs2props.lines
```

3. Score the lines. Picks are printed and saved to `data/picks.csv`.

```bash
python -m cs2props.model predict
```

## Model

Retrain about weekly, and always after pulling a change to the model's features (old models can't score them):

```bash
python -m cs2props.model train
```

Compare gradient boosting with a single decision tree:

```bash
python -m cs2props.model compare
```

## Backtesting

Pull PickFinder's past lines, results and each match's market moneyline (needs your login). Add a number of
months to change the default of 6. Lines saved before 2026-11-05 lack the moneyline: re-run it.

```bash
python -m cs2props.pickfinder history
```

Grade the model on those lines. Add `data/lines_history.csv` to use your own archive instead, and `tree`
after the file to test the single tree.

```bash
python -m cs2props.model backtest
```

The backtest refits the model each month, then prints two reports: the raw model, and the model
calibrated against the books on earlier months' lines. It also saves that calibration to
`data/calibration.joblib`, and `predict` uses it from then on. Re-run the backtest after changing the
model's features, because `predict` ignores a calibration made for a different feature list.

If `history` finds no past lines, record what a player page loads. In the Firefox window open Prop History,
then the Role and Maps tabs, waiting each time until the panel fills. Then press Enter in the terminal. The
responses go to `data/pickfinder_debug/`.

```bash
python -m cs2props.pickfinder discover KaiR0N
```

## PickFinder login

Used by `lines` (whenever it is set), `pickfinder history` and `pickfinder discover`:

```bash
export PICKFINDER_EMAIL='you@example.com'
```

```bash
export PICKFINDER_PASSWORD='...'
```

## Tests

```bash
python -m pytest cs2props -q
```

## Settings

At the top of `cs2props/model.py`:

- `DEFAULT_ODDS` is the breakeven for apps that don't show a price. The default -119 means 54.3% per pick.
  A 2-pick power play needs -137.
- `MODEL` is `"gbm"` for gradient boosting or `"tree"` for a single tree.
- `BLOWOUT` (0.25): a match where a team has this chance or less to win the series counts as a likely blowout.
  The backtest reports the picks with and without those matches ("By likely blowout"); `predict` doesn't filter
  on it yet.
- `MY_BOOKS` are the books `predict` shows picks for: PrizePicks and Underdog. Sleeper and PickFinder's other
  apps are still fetched, archived and backtested, and their lines on the same prop are listed next to each
  pick under `other_books`.

## Files in `data/`

| File | Written by | Contents |
|---|---|---|
| `maps.csv` | `history` | One row per player per map from bo3.gg |
| `upcoming.csv` | `history` | bo3.gg's scheduled matches and their event tier, which `predict` looks up |
| `model_kills.joblib`, `model_headshots.joblib` | `train` | Trained models |
| `lines.csv` | `lines` | Current lines |
| `lines_history.csv` | `lines` | Every scrape, kept for backtesting |
| `picks.csv` | `predict` | Projections, probabilities, edges and picks |
| `prop_history.csv` | `pickfinder history` | PickFinder past lines with results |
| `backtest.csv` | `backtest` | Per-line backtest results |
| `calibration.joblib` | `backtest` | P(over) calibration against real lines, used by `predict` |
