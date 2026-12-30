from __future__ import print_function

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_cleaning import REPORTS_DIR, ensure_output_dirs, run_cleaning
from visualization import plot_predictions

TEST_SHARE = 0.2


def build_features(sales):
    """One row per trading day (days without any sale are not included)."""
    daily = sales.groupby("Date")["TotalPrice"].sum().sort_index()
    data = pd.DataFrame({"Sales": daily})
    previous = data["Sales"].shift(1)  # shift first so today never leaks in
    data["PreviousDay"] = previous
    data["Mean6"] = previous.rolling(6).mean()     # about one trading week
    data["Mean24"] = previous.rolling(24).mean()   # about four trading weeks
    data["SameWeekdayLastTime"] = data.groupby(data.index.dayofweek)["Sales"].shift(1)
    data["DayNumber"] = (data.index - data.index[0]).days
    for day, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        data["Is" + name] = (data.index.dayofweek == day).astype(int)
    return data.dropna()


def get_models():
    """Candidate models. A fresh set is built on every call."""
    return [
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Pipeline([("scale", StandardScaler()),
                                       ("model", Ridge(alpha=10.0))])),
        ("Random Forest", RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                random_state=42)),
    ]


def evaluate(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"MAE": mean_absolute_error(actual, predicted), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(actual, predicted)}


def cross_validate(x_train, y_train):
    """Average RMSE of each model over expanding time-series folds."""
    scores = {}
    for train_idx, valid_idx in TimeSeriesSplit(n_splits=5).split(x_train):
        for name, model in get_models():
            model.fit(x_train.iloc[train_idx], y_train.iloc[train_idx])
            predicted = model.predict(x_train.iloc[valid_idx])
            rmse = evaluate(y_train.iloc[valid_idx], predicted)["RMSE"]
            scores.setdefault(name, []).append(rmse)
    return dict((name, float(np.mean(v))) for name, v in scores.items())


def explain(name, scores, baseline, train_mean, test_mean, n_train, n_test):
    gain = 100.0 * (1 - scores["MAE"] / baseline["MAE"])
    verdict = "lower" if gain >= 0 else "higher"
    return "\n".join([
        "MODEL RESULTS IN SIMPLE WORDS",
        "Chosen model: {0} (trained on {1} days, tested on {2} later days).".format(
            name, n_train, n_test),
        "MAE: a prediction misses the real daily sales by about GBP {0:,.0f} on average, "
        "which is {1:.0f}% of an average test day (GBP {2:,.0f}).".format(
            scores["MAE"], 100.0 * scores["MAE"] / test_mean, test_mean),
        "RMSE: GBP {0:,.0f}. It gives big misses more weight than MAE does.".format(scores["RMSE"]),
        "R2: {0:.2f}. 1.0 is perfect; 0 is no better than always guessing the test "
        "average; below 0 is worse than that.".format(scores["R2"]),
        "Compared with the simple rule 'same as the last same weekday', the model's "
        "average error is {0:.0f}% {1}.".format(abs(gain), verdict),
        "The test period averages GBP {0:,.0f} a day against GBP {1:,.0f} in training, "
        "because it contains the pre-Christmas rush. With only about one year of data, "
        "the model has never seen that season before.".format(test_mean, train_mean),
        "Use the result as a rough guide, not as an exact forecast.",
    ])


def run_prediction(sales):
    ensure_output_dirs()
    data = build_features(sales)
    if len(data) < 60:
        raise ValueError("Not enough trading days to train a model.")
    features = [c for c in data.columns if c != "Sales"]
    split = int(len(data) * (1 - TEST_SHARE))
    train, test = data.iloc[:split], data.iloc[split:]
    x_train, y_train = train[features], train["Sales"]
    x_test, y_test = test[features], test["Sales"]

    cv_scores = cross_validate(x_train, y_train)
    best = min(sorted(cv_scores), key=cv_scores.get)

    rows, test_predictions = [], {}
    baseline = evaluate(y_test, x_test["SameWeekdayLastTime"])
    rows.append(dict(baseline, Model="Baseline: last same weekday", CV_RMSE=np.nan))
    for name, model in get_models():
        model.fit(x_train, y_train)
        test_predictions[name] = model.predict(x_test)
        rows.append(dict(evaluate(y_test, test_predictions[name]), Model=name,
                         CV_RMSE=cv_scores[name]))
    metrics = pd.DataFrame(rows)[["Model", "CV_RMSE", "MAE", "MSE", "RMSE", "R2"]]
    metrics.to_csv(os.path.join(REPORTS_DIR, "model_metrics.csv"), index=False)

    predictions = pd.DataFrame({"Date": test.index.strftime("%Y-%m-%d"),
                                "Actual": y_test.values.round(2),
                                "Predicted": test_predictions[best].round(2)})
    predictions = predictions[["Date", "Actual", "Predicted"]]
    predictions.to_csv(os.path.join(REPORTS_DIR, "predictions.csv"), index=False)

    chosen = metrics[metrics["Model"] == best].iloc[0]
    text = explain(best, chosen, baseline, y_train.mean(), y_test.mean(), len(train), len(test))
    with open(os.path.join(REPORTS_DIR, "model_explanation.txt"), "w") as handle:
        handle.write(text + "\n")

    print("\nTrain: {0:%Y-%m-%d} to {1:%Y-%m-%d} ({2} days)".format(
        train.index[0], train.index[-1], len(train)))
    print("Test : {0:%Y-%m-%d} to {1:%Y-%m-%d} ({2} days)".format(
        test.index[0], test.index[-1], len(test)))
    print("\nMODEL COMPARISON\n" + metrics.to_string(index=False))
    print("\nACTUAL vs PREDICTED (first 10 test days)\n" +
          predictions.head(10).to_string(index=False))
    print("\n" + text)
    plot_predictions(predictions, best)
    return metrics, predictions, best


if __name__ == "__main__":
    try:
        run_prediction(run_cleaning()[0])
    except (IOError, ValueError) as error:
        sys.exit("ERROR: {0}".format(error))
