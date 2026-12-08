# Ten questions about the model, with the real answers

All figures below are from this project's actual run: Understat data for 2023/24–2025/26,
29,519 shots after cleaning, tested on 2025/26. They are also on the *Model accuracy* page
and in `outputs/metrics.json`.

---

### 1. What is xG, and what exactly does your model output?

xG (expected goals) is the probability that a given shot becomes a goal. My model outputs a
number between 0 and 1 for every shot: 0.08 means "a shot like this goes in about 8 times
out of 100". It is trained on real outcomes — `is_goal` is 1 if the shot went in — so it
learns the *chance* of a goal. The inputs are only what is known at the moment of the shot:
distance to goal, the angle between the posts, the body part, and the situation. On the
5,000-ish shots per season that are worth 0.0–0.1 xG, the model predicts a low number; on
the handful of near-certain chances it predicts high. Summed over a match or a season, those
probabilities become expected goals.

### 2. Why did you remove penalties and own goals?

Neither is a normal shot. A penalty converts at about 76% almost regardless of anything the
model can see, so including penalties would add a block of near-identical, unusually easy
events and distort the distance–angle relationship. An own goal is not an attempt by the
attacking team at all. I removed **125 own goals and 282 penalties** from 29,926 shots,
leaving 29,519, and `data.py` prints exactly those counts so it is auditable. Removing them
also keeps the benchmark fair, since Understat's penalty xG is essentially the fixed 0.761
we find in the data — comparing models on those shots would measure nothing.

### 3. Understat already publishes xG. Why not use it as an input?

That would be circular: I would be predicting goals with somebody else's prediction of
goals, and the evaluation would say nothing about whether my model works. Understat's xG is
stored as the column `xg_understat` and used in exactly two places — as the test-season
benchmark, and as a second opinion in the dashboard. I renamed it from `xg` on purpose so it
cannot be picked up by accident, and `model.py` lists the four feature columns explicitly
instead of "everything except the target".

### 4. Why split by season instead of a random 70/20/10 split?

Leakage and honesty. Shots from the same match share the same teams, game state and often
the same player, so a random split would put near-duplicates in both training and test and
inflate the score. And an xG model is used on matches it has never seen, so the fair
question is "how well does it score a season it was not trained on?" I trained on 2023/24
(10,367 shots), tuned on 2024/25 (9,761) and used 2025/26 (9,391) once, at the end.

### 5. Only about one shot in ten is a goal. Why did you *not* use class weights?

Because class weights change what the model optimises: they make a missed goal cost more
than a false alarm, which pushes probabilities away from the true rate. xG is not a yes/no
classifier — 0.30 has to mean "goes in 30% of the time". My three metrics (log loss, Brier,
calibration) all measure the honesty of that probability, so re-weighting would sabotage
what I am measuring. The imbalance is handled by a probabilistic loss (`binary:logistic`)
and by judging calibration, not accuracy. In code: `class_weight=None` and
`scale_pos_weight=1.0`.

### 6. Explain AUC, log loss and Brier score. Which do you trust most here?

* **AUC** measures ranking only: pick a random goal and a random non-goal; how often does the
  model give the goal the higher xG? 0.5 is a coin flip. It ignores whether the numbers are
  right.
* **Log loss** is average surprise, `−[y·log p + (1−y)·log(1−p)]`; confidently wrong answers
  are punished hard.
* **Brier** is the average squared gap between predicted probability and outcome.

For xG I trust **log loss and calibration first**, Brier second, AUC last — a model can rank
shots well and still be useless as a probability. My test AUC was 0.740 while log loss was
0.2854; the league-average baseline (predict 10.3% for every shot) scores AUC 0.500 and log
loss 0.3225, so the features clearly add real information.

### 7. How do you read the calibration plot? What does yours show?

I bin shots by predicted chance (ten equal-width bins) and plot the average prediction
against the actual share of goals. Points on the diagonal are honest probabilities; below
the diagonal means over-confident, above means under-confident. My models track the diagonal
up to about 0.5, then sit slightly **below** it on the biggest chances — the top bin
predicts 0.844 and actually converts 0.790, so the model is mildly over-confident on
near-certain goals. Understat's xG shows the same shape, which suggests it is a property of
this kind of model rather than a bug. Test figures: Brier **0.0800**, log loss **0.2854**
(Understat: 0.0750 and 0.2652).

### 8. Which model won, and does that make sense?

On the validation season, **Logistic Regression** won with log loss **0.2901** against
XGBoost's **0.2907** — a margin of 0.0006, so effectively a tie. It makes sense: with
distance and angle dominating, a smooth curved model is hard to beat, and with only ~10,000
training shots the trees have room to overfit. The honest part to mention is what happened
next: on the test season XGBoost was slightly **better** (0.2838 vs 0.2854). I did not
switch models afterwards, because choosing on the test season would have made the test
result meaningless. The 0.0016 gap is noise, and saying so is the correct answer.

### 9. Understat's xG is hard to beat. What do they use that you do not?

Their model sees far more than a shot location: the goalkeeper's position, how many
defenders are between the shot and the goal, whether it came from a counter, the pass that
created it. My features are deliberately limited to distance, angle, body part and situation
— the things a simple, explainable model can use. So a gap is expected: my chosen model
scores **0.2854** log loss against Understat's **0.2652**, i.e. within about **7.6%**. The
number that shows my features work is the baseline comparison: 0.2854 versus 0.3225 for
always predicting the league average.

### 10. What are the weaknesses of your evaluation, and how would you improve it?

One test season is a small sample, so differences of a couple of thousandths of log loss are
noise — I report them as "close", not as a winner. The model knows nothing about defenders,
the goalkeeper, or the shooter's skill, which is exactly why "goals minus xG" should be read
as finishing overperformance over a limited number of shots, not as proof of a repeatable
skill. Improvements: more seasons and other leagues for training, pressure/assist-type
features, a bootstrap confidence interval on the test metrics, and per-90 normalisation once
minutes played are added. On the data side, the interesting observation is that Understat's
xG totals run 5–13% above the goals actually scored in these three seasons; that is a
property of the published xG and does not affect the comparison, but it is worth knowing.

---

## Numbers to have ready (all real, from this run)

| Question | Answer |
|---|---|
| Shots downloaded / kept | 29,926 / 29,519 |
| Removed | 125 own goals, 282 penalties |
| Seasons | 2023/24 (10,367 shots), 2024/25 (9,761), 2025/26 (9,391) |
| Conversion of the shots used | 10.3% overall (10.6%, 10.4%, 9.9%) |
| Chosen model | Logistic Regression, C = 1.0 |
| Test AUC / log loss / Brier (chosen) | 0.7403 / 0.2854 / 0.0800 |
| Test AUC / log loss / Brier (XGBoost) | 0.7430 / 0.2838 / 0.0799 |
| Understat xG benchmark | 0.7864 / 0.2652 / 0.0750 |
| League-average baseline | 0.5000 / 0.3225 / 0.0890 |
| Top features (XGBoost gain) | angle 0.341, open play 0.205, header 0.183, distance 0.106 |
