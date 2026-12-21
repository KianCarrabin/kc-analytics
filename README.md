# SSFA Analytics

An interactive analytics app for the Sutherland Shire Football Association (SSFA) 2026 winter season: league tables, form, head-to-head records, season progression, fixture difficulty and predicted final tables for every scored division.

**Live app:** [kc-analytics.streamlit.app](https://kc-analytics.streamlit.app)

## What it does

| Page | What you can see |
|---|---|
| **League View** | Pick an age group and grade, then one of 17 views: standings with form and movement, recent results with kick-off weather, attack vs defence, style of play, head-to-head matrix, home vs away, round-by-round points and position, fixture tracker, and auto and manual score predictors. |
| **Club View** | A leaderboard of clubs by average points per game across all their teams, and a drill-down showing every team a club has. |
| **Division Overview** | Gameweek highlights (biggest wins, upsets, table climbers and fallers, clean sheets), season records across all divisions, and top-10 tables. |

## The data

`ssfa_full.csv` is the full season export: about 14,450 fixtures across 170 competitions. The app shows the 79 competitions where scores are recorded (under-12 and older, plus adult and over-age leagues).

Getting the tables right meant handling several SSFA rules that a plain results table gets wrong:

- **Byes** count as 3 points and no goals.
- **Forfeits** count as results.
- **Sutherland Titans**, a team for players with disability, always forfeit, so their opponents are given the win.
- **Regrading after round 4**: teams that moved out are removed, and teams that moved in carry points and goals with them (the SSFA's PAJ and GAJ adjustments).
- **Filler teams** from other divisions that played in rounds 1–4 have their games corrected or excluded.
- **Washouts and cancellations** are skipped rather than counted as results.

The season's adjustments are set at the top of `data.py` (`REGRADE_ADJUSTMENTS` and `GOAL_CORRECTIONS`).

## Predictions

Remaining fixtures are predicted with a **Poisson regression model** (Dixon–Coles style): each team gets an attack and a defence strength, plus a shared home advantage, fitted by maximum likelihood. `backtest.py` checks it against the original weighted-average model by predicting each round from the rounds before it.

## Project structure

```
League_View.py              Main page (Streamlit entry point)
pages/1_Club_View.py        Club leaderboard and drill-down
pages/2_Division_Overview.py  Gameweek highlights and season records
data.py                     Loading, league tables, schedules, predictions, weather
utils.py                    Streamlit helpers shared by the pages
backtest.py                 Compares the prediction models on past rounds
ssfa_full.csv               Season data
assets/logos/               Club logos
```

`data.py` doesn't depend on Streamlit, so the processing can be run and tested on its own.

## Running it locally

```bash
pip install -r requirements.txt
streamlit run League_View.py
```

To compare the prediction models:

```bash
python3 backtest.py
```

## Tech

Python, pandas, NumPy, SciPy, Plotly and Streamlit, deployed on Streamlit Community Cloud. Weather comes from the free [Open-Meteo](https://open-meteo.com) archive API.
