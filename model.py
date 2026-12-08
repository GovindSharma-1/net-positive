"""
STEP 2 - Train, tune, test and evaluate the two xG models.

The plan (this is the heart of the project):
  * 2023/24  -> TRAINING data   (the models learn from it)
  * 2024/25  -> VALIDATION data (we tune and choose between models here)
  * 2025/26  -> TEST data       (touched once, at the very end, for the final report)

Choosing on validation and reporting on test is what stops us from fooling ourselves.

Rules we follow:
  * Understat's xG is never an input. It is only compared against, as a benchmark.
  * No class weights: only about 1 shot in 10 is a goal, but we do not reweight the
    classes, because we want the predicted probabilities to be honest probabilities.

Run it with:  python model.py
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_CSV = Path("data/shots.csv")
OUT_DIR = Path("outputs")
METRICS_JSON = OUT_DIR / "metrics.json"
CALIB_PNG = OUT_DIR / "calibration.png"
SCORED_CSV = OUT_DIR / "shots_scored.csv"
TEST_CSV = OUT_DIR / "test_predictions.csv"

TRAIN_SEASON = "2023/24"
VAL_SEASON = "2024/25"
TEST_SEASON = "2025/26"

# The only inputs the models are allowed to see.
NUM_FEATURES = ["distance_m", "angle_deg"]
CAT_FEATURES = ["body_part", "situation"]

# Small search grids: enough to show tuning without taking ages.
LR_GRID = [0.01, 0.1, 1.0, 10.0]
XGB_GRID = [
    {"max_depth": depth, "learning_rate": lr, "n_estimators": trees}
    for depth in (2, 3, 4)
    for lr in (0.05, 0.1)
    for trees in (200, 400)
]

RANDOM_STATE = 42
CALIBRATION_BINS = 10


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_logreg(C: float) -> Pipeline:
    """Logistic regression on a curved version of distance and angle.

    A straight line in distance cannot describe football: the chance of scoring
    falls fast very close to goal, then flattens. Adding squared and interaction
    terms (degree 2) lets the logistic curve bend. The one-hot columns encode the
    body part and the situation.
    """
    numeric = Pipeline(
        [
            ("bend", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", numeric, NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            (
                "model",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    solver="lbfgs",
                    class_weight=None,  # explicitly: no class weights
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_xgb(max_depth: int, learning_rate: float, n_estimators: int) -> Pipeline:
    """Gradient boosting: many small trees, each one correcting the last."""
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)],
        remainder="passthrough",  # keep the numeric columns as they are
        sparse_threshold=0,  # trees need a normal (dense) table
    )
    model = XGBClassifier(
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=5,
        reg_lambda=1.0,
        scale_pos_weight=1.0,  # explicitly: no class weighting
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", pre), ("model", model)])


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def score(y_true, p) -> dict:
    """The three numbers the project reports, plus context."""
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "n_shots": int(len(y_true)),
        "goals": int(y_true.sum()),
        "auc": round(float(roc_auc_score(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
    }


def calibration_points(y_true, p, bins: int = CALIBRATION_BINS) -> list:
    """Split predictions into equal-width bins and compare predicted vs actual."""
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which_bin = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    points = []
    for b in range(bins):
        mask = which_bin == b
        if not mask.any():
            continue
        points.append(
            {
                "bin": b,
                "lower": round(float(edges[b]), 2),
                "upper": round(float(edges[b + 1]), 2),
                "predicted": round(float(p[mask].mean()), 4),
                "actual": round(float(y_true[mask].mean()), 4),
                "count": int(mask.sum()),
            }
        )
    return points


def roc_points(y_true, p, max_points: int = 200) -> dict:
    """ROC curve coordinates, thinned out so the JSON stays small."""
    fpr, tpr, _ = roc_curve(y_true, np.asarray(p, dtype=float))
    if len(fpr) > max_points:
        keep = np.linspace(0, len(fpr) - 1, max_points).astype(int)
        fpr, tpr = fpr[keep], tpr[keep]
    return {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]}


def predict(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict the probability that a shot is a goal."""
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    if not DATA_CSV.exists():
        print(
            "data/shots.csv is missing.\n"
            "Run `python data.py` first (it downloads the shots from Understat)."
        )
        raise SystemExit(1)

    shots = pd.read_csv(DATA_CSV)
    shots["is_goal"] = shots["is_goal"].astype(int)

    train = shots[shots["season"] == TRAIN_SEASON]
    val = shots[shots["season"] == VAL_SEASON]
    test = shots[shots["season"] == TEST_SEASON]

    for name, part in (("train", train), ("validation", val), ("test", test)):
        if part.empty:
            print(f"The {name} season ({part['season'].unique() if len(part) else '?'}) has no rows.")
            raise SystemExit(1)

    X_train, y_train = train[NUM_FEATURES + CAT_FEATURES], train["is_goal"]
    X_val, y_val = val[NUM_FEATURES + CAT_FEATURES], val["is_goal"]
    X_test, y_test = test[NUM_FEATURES + CAT_FEATURES], test["is_goal"]

    print("=== Data ===")
    for name, part in (("train", train), ("validation", val), ("test", test)):
        rate = part["is_goal"].mean()
        print(f"{name:>10}: {len(part):>6,} shots | {part['is_goal'].sum():>4} goals | {rate:.1%}")

    # -------------------------------------------------------------------
    # 1. Tune on the validation season
    # -------------------------------------------------------------------
    print("\n=== Tuning on 2024/25 (validation) ===")
    lr_results = []
    for C in LR_GRID:
        model = make_logreg(C).fit(X_train, y_train)
        val_metrics = score(y_val, predict(model, X_val))
        lr_results.append({"C": C, **val_metrics})
        print(f"  LogisticRegression C={C:<5} log loss {val_metrics['log_loss']:.4f}  AUC {val_metrics['auc']:.4f}")

    xgb_results = []
    for params in XGB_GRID:
        model = make_xgb(**params).fit(X_train, y_train)
        val_metrics = score(y_val, predict(model, X_val))
        xgb_results.append({**params, **val_metrics})
        print(
            f"  XGBoost depth={params['max_depth']} lr={params['learning_rate']} "
            f"trees={params['n_estimators']:<4} log loss {val_metrics['log_loss']:.4f}  "
            f"AUC {val_metrics['auc']:.4f}"
        )

    best_lr = min(lr_results, key=lambda r: r["log_loss"])
    best_xgb = min(xgb_results, key=lambda r: r["log_loss"])
    if best_lr["log_loss"] <= best_xgb["log_loss"]:
        family, config = "logreg", {"C": best_lr["C"]}
    else:
        family, config = "xgboost", {
            "max_depth": best_xgb["max_depth"],
            "learning_rate": best_xgb["learning_rate"],
            "n_estimators": best_xgb["n_estimators"],
        }
    print(f"\nChosen on validation: {family} {config}")

    # -------------------------------------------------------------------
    # 2. Refit both families on train + validation, then test ONCE
    # -------------------------------------------------------------------
    # Using both seasons gives the final models more football to learn from.
    # The test season was not used for tuning, so the test numbers stay honest.
    X_fit = pd.concat([X_train, X_val])
    y_fit = pd.concat([y_train, y_val])

    lr_final = make_logreg(**config if family == "logreg" else {"C": best_lr["C"]}).fit(X_fit, y_fit)
    xgb_final = make_xgb(
        **(
            config
            if family == "xgboost"
            else {
                "max_depth": best_xgb["max_depth"],
                "learning_rate": best_xgb["learning_rate"],
                "n_estimators": best_xgb["n_estimators"],
            }
        )
    ).fit(X_fit, y_fit)

    p_lr = predict(lr_final, X_test)
    p_xgb = predict(xgb_final, X_test)
    p_understat = test["xg_understat"].to_numpy()

    # Two reference points: the league average, and Understat's own xG.
    base_rate = float(y_fit.mean())
    p_base = np.full(len(test), base_rate)

    test_scores = {
        "logreg": score(y_test, p_lr),
        "xgboost": score(y_test, p_xgb),
        "understat_xg": score(y_test, p_understat),
        "league_average": score(y_test, p_base),
    }

    chosen_p = p_lr if family == "logreg" else p_xgb

    print("\n=== Final results on 2025/26 (test season, never used for tuning) ===")
    print(f"{'model':<16}{'AUC':>8}{'log loss':>10}{'Brier':>8}")
    for name, m in test_scores.items():
        print(f"{name:<16}{m['auc']:>8.4f}{m['log_loss']:>10.4f}{m['brier']:>8.4f}")

    # -------------------------------------------------------------------
    # 3. Calibration plot
    # -------------------------------------------------------------------
    calibration = {
        "logreg": calibration_points(y_test, p_lr),
        "xgboost": calibration_points(y_test, p_xgb),
        "understat_xg": calibration_points(y_test, p_understat),
    }

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.4, 6), dpi=150)
    fig.patch.set_facecolor("#0B1410")
    ax.set_facecolor("#0B1410")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#5C7A6A", linewidth=1, label="Perfect calibration")
    colours = {"logreg": "#2F80ED", "xgboost": "#1FD65F", "understat_xg": "#FFC93C"}
    labels = {"logreg": "Logistic Regression", "xgboost": "XGBoost", "understat_xg": "Understat xG"}
    for key in ("logreg", "xgboost", "understat_xg"):
        pts = calibration[key]
        ax.plot(
            [p["predicted"] for p in pts],
            [p["actual"] for p in pts],
            marker="o",
            markersize=5,
            linewidth=2,
            color=colours[key],
            label=labels[key],
        )
    ax.set_xlabel("Predicted chance of a goal")
    ax.set_ylabel("Actual share of goals")
    ax.set_title(f"Calibration on {TEST_SEASON}", color="#E8F2EC")
    ax.grid(alpha=0.15)
    ax.legend(facecolor="#121E18", edgecolor="#1F3328", labelcolor="#E8F2EC")
    fig.tight_layout()
    fig.savefig(CALIB_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)

    # -------------------------------------------------------------------
    # 4. Which features did the trees actually use?
    # -------------------------------------------------------------------
    importance = []
    pre = xgb_final.named_steps["pre"]
    names = pre.get_feature_names_out()
    values = xgb_final.named_steps["model"].feature_importances_
    for name, value in sorted(zip(names, values), key=lambda pair: pair[1], reverse=True):
        clean = name.split("__")[-1].replace("_", " ")
        importance.append({"feature": clean, "importance": round(float(value), 4)})

    # -------------------------------------------------------------------
    # 5. Score every shot so the dashboard can draw shot maps
    # -------------------------------------------------------------------
    # The chosen model was fitted on 2023/24 + 2024/25, so its xG for the test
    # season is genuinely out-of-sample. For the two training seasons it is
    # in-sample, exactly like a retrospective xG table.
    scored = shots.copy()
    scored["xg_model"] = predict(lr_final if family == "logreg" else xgb_final, scored[NUM_FEATURES + CAT_FEATURES])
    scored["split"] = np.select(
        [scored["season"] == TRAIN_SEASON, scored["season"] == VAL_SEASON],
        ["train", "validation"],
        default="test",
    )
    scored.to_csv(SCORED_CSV, index=False)

    test_out = test.copy()
    test_out["xg_logreg"] = p_lr
    test_out["xg_xgboost"] = p_xgb
    test_out["xg_model"] = chosen_p
    test_out["xg_league_average"] = p_base
    test_out.to_csv(TEST_CSV, index=False)

    joblib.dump(lr_final, OUT_DIR / "logreg.joblib")
    joblib.dump(xgb_final, OUT_DIR / "xgboost.joblib")

    # -------------------------------------------------------------------
    # 6. Save everything the dashboard needs
    # -------------------------------------------------------------------
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seasons": {"train": TRAIN_SEASON, "validation": VAL_SEASON, "test": TEST_SEASON},
        "data": {
            "total_shots": int(len(shots)),
            "train_shots": int(len(train)),
            "validation_shots": int(len(val)),
            "test_shots": int(len(test)),
            "train_goals": int(y_train.sum()),
            "validation_goals": int(y_val.sum()),
            "test_goals": int(y_test.sum()),
            "league_average_conversion": round(base_rate, 4),
        },
        "features": {"numeric": NUM_FEATURES, "categorical": CAT_FEATURES},
        "notes": {
            "target": "is_goal = 1 when the shot ended as a goal",
            "excluded": "own goals and penalties are removed in data.py",
            "benchmark": "Understat xG is compared against, never used as an input",
            "class_weights": "none: class_weight=None and scale_pos_weight=1.0",
            "selection": "models were chosen on 2024/25 log loss, then refitted on 2023/24 + 2024/25",
        },
        "validation": {"logreg": lr_results, "xgboost": xgb_results},
        "selected": {"family": family, "config": config},
        "test": test_scores,
        "calibration": calibration,
        "roc": {
            "logreg": roc_points(y_test, p_lr),
            "xgboost": roc_points(y_test, p_xgb),
            "understat_xg": roc_points(y_test, p_understat),
        },
        "feature_importance": importance,
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved:\n  {METRICS_JSON}\n  {CALIB_PNG}\n  {SCORED_CSV}\n  {TEST_CSV}")
    print(f"  {OUT_DIR / 'logreg.joblib'} and {OUT_DIR / 'xgboost.joblib'}")


if __name__ == "__main__":
    main()
