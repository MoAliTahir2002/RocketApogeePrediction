"""Step 3: train ML models that predict apogee instantly, and test them honestly.

The models are "surrogates": they learn to copy the RocketPy simulator. A
simulation takes a fraction of a second; a trained model answers in microseconds,
which matters when you want to check thousands of designs or launch times.

How the testing works:
- 20 % of the simulations are locked away as a test set and never used for training.
- On the other 80 %, 5-fold cross-validation compares the models fairly.
- The final numbers (R^2, mean absolute error) come from the locked-away 20 %.

Run:  python 03_train_models.py
"""
import json
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import config

DESIGN = ["thrust_n", "rocket_mass_kg", "inclination_deg", "drag_factor"]
WEATHER = ["wind_u_ground_ms", "wind_v_ground_ms", "wind_u_mean_1500m_ms",
           "wind_v_mean_1500m_ms", "temperature_ground_k", "density_ground_kgm3"]
FEATURES = DESIGN + WEATHER
TARGET = "apogee_m"
SEED = config.RANDOM_SEED

# Chart styling: one blue for data, greys for text and reference lines
BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True,
                     "figure.dpi": 150})


def make_models():
    return {
        "Linear regression (baseline)": make_pipeline(StandardScaler(), LinearRegression()),
        # As in the original notebook: no scaling, so thrust (hundreds of N) swamps the rest
        "KNN, unscaled (original setup)": KNeighborsRegressor(n_neighbors=3),
        "KNN, scaled": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")),
        "Random forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=5,
                                subsample=0.8, colsample_bytree=0.8, random_state=SEED),
    }


def evaluate(df):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, model in make_models().items():
        cv = cross_val_score(model, X_train, y_train, cv=folds, scoring="r2")
        model.fit(X_train, y_train)
        t0 = time.perf_counter()
        pred = model.predict(X_test)
        per_prediction_ms = (time.perf_counter() - t0) / len(X_test) * 1000
        rows.append({"model": name, "cv_r2_mean": cv.mean(), "cv_r2_std": cv.std(),
                     "test_r2": r2_score(y_test, pred), "test_mae_m": mean_absolute_error(y_test, pred),
                     "test_rmse_m": mean_squared_error(y_test, pred) ** 0.5,
                     "ms_per_prediction": per_prediction_ms})
        fitted[name] = (model, pred)
    table = pd.DataFrame(rows).sort_values("test_mae_m").reset_index(drop=True)
    return table, fitted, (X_test, y_test)


def chart_predicted_vs_simulated(name, y_test, pred):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    lo, hi = float(min(y_test.min(), pred.min())), float(max(y_test.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--")
    ax.scatter(y_test, pred, s=10, color=BLUE, alpha=0.6, linewidths=0)
    ax.text(lo, hi, "  perfect prediction", color=INK_2, va="top", fontsize=9)
    ax.set(xlabel="Simulated apogee (m)", ylabel="Predicted apogee (m)",
           title=f"{name}: test set ({len(y_test)} unseen simulations)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "predicted_vs_simulated.png")
    plt.close(fig)


def chart_importance(name, model, X_test, y_test):
    result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED,
                                    scoring="neg_mean_absolute_error")
    imp = pd.Series(result.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Increase in mean absolute error when the feature is shuffled (m)",
           title=f"What drives the {name} prediction")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "feature_importance.png")
    plt.close(fig)
    return imp.sort_values(ascending=False)


def chart_baseline(baseline):
    ok = baseline[baseline.status == "ok"].copy()
    ok["month"] = pd.to_datetime(ok["weather_time"]).dt.month
    months = sorted(ok["month"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot([ok.loc[ok.month == m, TARGET] for m in months], widths=0.5, patch_artist=True,
               boxprops={"facecolor": "#d3e5f9", "edgecolor": BLUE}, medianprops={"color": BLUE, "linewidth": 2},
               whiskerprops={"color": BLUE}, capprops={"color": BLUE},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": BLUE, "markeredgewidth": 0})
    ax.set_xticks(range(1, len(months) + 1),
                  [pd.Timestamp(2000, m, 1).strftime("%b") for m in months])
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="Apogee above ground (m)",
           title=f"Same rocket, different days: apogee across {config.WEATHER_YEAR} weather")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "baseline_apogee_by_month.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(ok["wind_v_mean_1500m_ms"], ok[TARGET], s=10, color=BLUE, alpha=0.6, linewidths=0)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set(xlabel="Mean northward wind, first 1.5 km (m/s)\n(rocket tilts north: negative = blowing against the tilt)",
           ylabel="Apogee above ground (m)", title="Baseline rocket: apogee vs wind along the flight path")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "baseline_apogee_vs_wind.png")
    plt.close(fig)


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    sims = pd.read_csv(config.SIMULATIONS_FILE)
    sims = sims[sims.status == "ok"]
    baseline = pd.read_csv(config.BASELINE_FILE)

    table, fitted, (X_test, y_test) = evaluate(sims)
    table.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    best = table.iloc[0]["model"]
    best_model, best_pred = fitted[best]
    chart_predicted_vs_simulated(best, y_test, best_pred)
    importance = chart_importance(best, best_model, X_test, y_test)
    chart_baseline(baseline)

    ok = baseline[baseline.status == "ok"]
    summary = {
        "n_training_simulations": int(len(sims)),
        "n_weather_snapshots": int(len(ok)),
        "best_model": best,
        "best_test_r2": round(float(table.iloc[0]["test_r2"]), 4),
        "best_test_mae_m": round(float(table.iloc[0]["test_mae_m"]), 1),
        "mean_simulation_time_s": round(float(sims["sim_time_s"].mean()), 3),
        "best_ms_per_prediction": round(float(table.iloc[0]["ms_per_prediction"]), 4),
        "baseline_apogee_mean_m": round(float(ok[TARGET].mean()), 1),
        "baseline_apogee_p5_m": round(float(ok[TARGET].quantile(0.05)), 1),
        "baseline_apogee_p95_m": round(float(ok[TARGET].quantile(0.95)), 1),
        "top_features": importance.head(4).round(1).to_dict(),
    }
    (config.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 140)
    print(table.round({"cv_r2_mean": 4, "cv_r2_std": 4, "test_r2": 4, "test_mae_m": 1,
                       "test_rmse_m": 1, "ms_per_prediction": 4}).to_string(index=False))
    print(f"\nBest: {best}. Charts and summary saved in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
