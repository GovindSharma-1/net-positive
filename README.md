# Net Positive — Expected Goals (xG) for the Premier League

**[▶ Live demo → net-positive.streamlit.app](https://net-positive.streamlit.app/)**

A shot-level expected-goals model, plus an interactive dashboard that turns it into player
evaluation.

Given four things known at the moment a shot is taken — distance to goal, angle to the goal,
body part and situation — the model estimates the probability that the shot is scored.
Summed over a match or a season, those probabilities *are* expected goals, which is what lets
you separate **how good the chances were** from **how well they were finished**.

![Calibration on the held-out season](outputs/calibration.png)

---

## Results

Scored once, at the end, on the **2025/26 season the model never saw** (9,391 shots,
927 goals):

| Model | AUC | Log loss | Brier |
|---|---|---|---|
| Logistic Regression (selected) | 0.7403 | 0.2854 | 0.0800 |
| XGBoost | 0.7430 | 0.2838 | 0.0799 |
| Understat xG (external benchmark) | 0.7864 | 0.2652 | 0.0750 |
| League-average baseline | 0.5000 | 0.3225 | 0.0890 |

* Both models beat the league-average baseline clearly (0.2854 vs 0.3225 log loss), so the
  four features carry real signal.
* They land within **7.6%** of Understat's published xG on log loss, using far less
  information.
* The model was chosen on a **validation** season (2024/25). The test season influenced no
  decision, which is why the choice is trustworthy even though XGBoost edges it on test.

---

## Dashboard

| Page | What you can do |
|---|---|
| **Leaderboard** | Rank players by goals − xG, set a minimum-shots threshold, download the table |
| **Shot map** | Every shot on a to-scale pitch; colour by outcome, body part, situation or team; hover for details |
| **xG Lab** | Move the distance and angle sliders, pick a body part and situation, and get a live probability from the saved model |
| **Player comparison** | Radar profile, goals vs xG, chance quality vs finishing, side-by-side shot maps |
| **Season trends** | Chance quality, conversion and finishing by season, team and shot distance |
| **Model accuracy** | Test metrics, verdict against the benchmark, calibration, ROC, feature importance, tuning grids |
| **Market value** | Upload `player,market_value_eur`; see value against output, and which names did not match |
| **How it works** | Plain-English explanation and the honest limitations |

Season, team and player filters live in the sidebar, and the sidebar always shows which data
source produced the numbers.

---

## Tech stack

| Layer | Tools |
|---|---|
| Data | [soccerdata](https://github.com/probberechts/soccerdata) (Understat), pandas, NumPy |
| Modelling | scikit-learn (Logistic Regression, one-hot encoding, degree-2 terms), XGBoost |
| Evaluation | AUC, log loss, Brier score, ROC and reliability curves |
| App | Streamlit, Plotly, custom CSS |
| Reproducibility | pinned `requirements.txt`, fixed seed (42), season-based split |

---

## Project structure

```
net-positive/
├── app.py                  # Streamlit dashboard (main entry point)
├── data.py                 # step 1: fetch shots, clean, add geometry -> data/shots.csv
├── model.py                # step 2: tune, select, test, save metrics + models
├── requirements.txt
├── README.md
├── FAQ.md                  # ten questions about the model, with the real answers
├── .streamlit/config.toml  # dark theme
├── data/
│   ├── shots.csv           # cleaned shots (29,519 rows)
│   ├── data_notes.json     # records which source produced this run
│   └── raw_understat/      # archived Understat shot + fixture CSVs
└── outputs/
    ├── shots_scored.csv    # every shot with the model's xG (app input)
    ├── metrics.json        # all accuracy numbers (app input)
    ├── calibration.png
    ├── test_predictions.csv
    ├── logreg.joblib       # the selected model (xG Lab input)
    └── xgboost.joblib
```

---

## Installation

```bash
git clone https://github.com/GovindSharma-1/net-positive.git
cd net-positive

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python data.py --source archive   # step 1 - build the cleaned dataset
python model.py                   # step 2 - train, tune, test, save artefacts
streamlit run app.py              # step 3 - open the dashboard
```

The app opens at <http://localhost:8501>. It only *reads* the saved files, so once steps 1
and 2 have run it starts in a couple of seconds.

`data.py` accepts `--source understat` (live scrape), `--source archive` (bundled Understat
CSVs) or `--source auto` (try the live site, fall back). See the data section below.

---

## How the model works

**Features used** — only what is known when the shot is taken: `distance_m`, `angle_deg`,
`body_part` (Right Foot / Left Foot / Head / Other) and `situation` (Open Play, From Corner,
Set Piece, Direct Freekick).

**Not used** — the outcome, the player, the team, the minute, and Understat's own xG (stored
in its own column, `xg_understat`, so it can never be picked up as a feature).

**Cleaning.** Own goals (125) and penalties (282) are removed from 29,926 shots, leaving
29,519. A penalty converts at a near-fixed ~76% and an own goal is not an attempt by the
attacking team; both would teach the model the wrong lesson.

**Split by season, never at random.** 2023/24 trains, 2024/25 validates and selects, 2025/26
is opened once at the end. Shots from the same match are correlated, so a random split would
leak near-duplicates into the test set.

**No class weights.** About one shot in ten is a goal, but re-weighting would break the
meaning of the output — "0.12" has to mean "goes in 12% of the time", which is exactly what
log loss, Brier and the calibration plot measure.

Full numbers, per-season tables and the reasoning behind every choice are in
[FAQ.md](FAQ.md) and on the *Model accuracy* page.

---

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (main branch).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. **Create app** → *Deploy a public app from GitHub*.
4. Repository `GovindSharma-1/net-positive`, branch `main`, main file path **`app.py`**.
5. In *Advanced settings*, choose **Python 3.12**.
6. **Deploy**.

No secrets or API keys are required. Streamlit Cloud runs the app only — it never runs
`data.py` or `model.py` — which is why `data/` and `outputs/` are committed: the app needs
`outputs/shots_scored.csv`, `outputs/metrics.json`, `outputs/calibration.png` and
`outputs/logreg.joblib` to be present.

---

## Data

The provider is **Understat** (shot-level data, 2023/24 – 2025/26). Because understat.com was
serving a maintenance page while this was built, the pipeline can also read Understat's own
shot CSVs archived by [xgtables.io](https://xgtables.io/understat-data); `data/data_notes.json`
and the dashboard sidebar record which one produced the numbers.

The archived files were validated before use: goals rebuilt from shot results plus opponent
own goals equal the official score for all 40 team-seasons, league totals reconcile, mean
penalty xG is 0.761, and per-player xG matches Understat's published figures.

---

## Limitations

* A shot's distance, angle, body part and situation ignore defenders, the goalkeeper's
  position and the type of contact — which is why Understat's richer model still scores
  better.
* One test season is a small sample; gaps of ~0.002 log loss between models are noise.
* Players with very few shots have unstable goals − xG values (hence the minimum-shots
  control).
* Market values are whatever the uploaded CSV contains; no source is assumed.
* Both models are mildly over-confident on the biggest chances (predicted 0.844 vs actual
  0.790 in the top calibration bin).
