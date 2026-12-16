"""Step 3: train ML models that predict apogee without running the simulator, and test them honestly.

The models are "surrogates" (also called emulators): they learn to copy the RocketPy
simulator. One simulated flight takes a fraction of a second; a trained model evaluates
thousands of cases per second, which matters when you want to scan many designs or
launch times.

Models compared:
- the three from the 2025 notebook's plan: KNN, random forest, XGBoost;
- a linear baseline, to show what "no real model" scores;
- two SMOOTH models: a cubic polynomial and a Gaussian process. The simulator's answer
  changes smoothly with its inputs, which suits these models. A Gaussian process assumes
  that runs with similar inputs give similar apogees, learns from the data how "similar"
  is measured for each input (one length scale per input), and also returns an
  uncertainty with every prediction. It is the standard emulator for simulations.

How the testing works:
- Every run from 20 % of the weather DAYS is locked away as the test set, so the models
  are tested on weather they have never seen. (A plain random split would let the same
  day's weather appear in both the training and the test data.)
- On the other 80 %, 5-fold cross-validation, also split by day, compares the models.
  The model with the lowest cross-validation error is "the best model".
- The reported numbers (mean absolute error, R^2) come from the locked-away days.

Two extra checks:
- the best kind of model trained WITHOUT the weather inputs, to show what the weather adds;
- learning curves: test error against the number of training simulations.

Run:  python 03_train_models.py   (after 02_run_monte_carlo.py; takes a few minutes)
"""
import json
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

import config

# The Gaussian process gives an input it finds irrelevant a very long length scale, and
# scikit-learn warns when that reaches the allowed maximum. That is harmless here.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DESIGN = ["thrust_n", "rocket_mass_kg", "inclination_deg", "drag_factor"]
WEATHER = ["wind_u_10m_ms", "wind_v_10m_ms", "wind_u_mean_1500m_ms",
           "wind_v_mean_1500m_ms", "temperature_ground_k", "density_ground_kgm3"]
FEATURES = DESIGN + WEATHER
TARGET = "apogee_m"
SEED = config.RANDOM_SEED
GP, GP_NO_WEATHER, XGB = "Gaussian process", "Gaussian process, design inputs only (no weather)", "XGBoost"

# Chart styling: blue for the main series, orange for a second one, greys for text and grid
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True,
                     "figure.dpi": 150})


def gaussian_process(n_inputs):
    """Smooth interpolator: Matern kernel with one length scale per input, plus a small noise term."""
    kernel = (ConstantKernel(1.0, (1e-3, 1e4))
              * Matern(length_scale=3.0 * np.ones(n_inputs), length_scale_bounds=(1e-1, 1e5), nu=2.5)
              + WhiteKernel(1e-4, (1e-10, 1e-1)))
    return make_pipeline(StandardScaler(),
                         GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=SEED))


def make_models():
    """Each entry: name -> (model, the input columns it is given)."""
    return {
        "Linear regression (baseline)": (make_pipeline(StandardScaler(), LinearRegression()), FEATURES),
        # As in the 2025 notebook: no scaling, so thrust (hundreds of newtons) swamps the other inputs
        "KNN, unscaled (as in the 2025 notebook)": (KNeighborsRegressor(n_neighbors=3), FEATURES),
        "KNN, scaled": (make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")),
                        FEATURES),
        "Random forest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1), FEATURES),
        XGB: (XGBRegressor(n_estimators=3000, learning_rate=0.02, max_depth=3, subsample=0.7,
                           random_state=SEED), FEATURES),
        "Cubic polynomial": (make_pipeline(StandardScaler(), PolynomialFeatures(degree=3),
                                           RidgeCV(alphas=np.logspace(-6, 2, 17))), FEATURES),
        GP: (gaussian_process(len(FEATURES)), FEATURES),
        GP_NO_WEATHER: (gaussian_process(len(DESIGN)), DESIGN),
    }


def split_by_day(df):
    """Hold out every run from 20 % of the weather days."""
    days = pd.to_datetime(df["weather_time"]).dt.date
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_rows, test_rows = next(splitter.split(df, groups=days))
    return df.iloc[train_rows], df.iloc[test_rows]


def evaluate(train, test):
    train_days = pd.to_datetime(train["weather_time"]).dt.date
    rows, fitted = [], {}
    for name, (model, columns) in make_models().items():
        print(f"  {name}...", flush=True)
        cv = cross_validate(model, train[columns], train[TARGET], groups=train_days, cv=GroupKFold(n_splits=5),
                            scoring={"r2": "r2", "mae": "neg_mean_absolute_error"})
        model.fit(train[columns], train[TARGET])
        t0 = time.perf_counter()
        pred = model.predict(test[columns])
        seconds_per_prediction = (time.perf_counter() - t0) / len(test)
        rows.append({"model": name, "cv_mae_m": -cv["test_mae"].mean(), "cv_r2": cv["test_r2"].mean(),
                     "test_mae_m": mean_absolute_error(test[TARGET], pred),
                     "test_rmse_m": mean_squared_error(test[TARGET], pred) ** 0.5,
                     "test_max_error_m": float(np.abs(test[TARGET] - pred).max()),
                     "test_r2": r2_score(test[TARGET], pred),
                     "predictions_per_second": 1 / seconds_per_prediction})
        fitted[name] = (model, columns, pred)
    table = pd.DataFrame(rows).sort_values("cv_mae_m").reset_index(drop=True)
    return table, fitted


def learning_curves(names, train, test):
    """Test error of each named model when it is trained on fewer simulations."""
    sizes = [n for n in (100, 200, 400, 800) if n < len(train)] + [len(train)]
    rows = []
    for name in names:
        for n in sizes:
            model, columns = make_models()[name]
            subset = train if n == len(train) else train.sample(n, random_state=SEED)
            model.fit(subset[columns], subset[TARGET])
            rows.append({"model": name, "training_runs": n,
                         "test_mae_m": mean_absolute_error(test[TARGET], model.predict(test[columns]))})
    return pd.DataFrame(rows)


def error_bar_coverage(model, columns, test):
    """For a Gaussian process: how often the simulator's answer falls inside the predicted error bars."""
    mean, std = model.predict(test[columns], return_std=True)
    error = np.abs(test[TARGET].to_numpy() - mean)
    return {"median_predicted_std_m": round(float(np.median(std)), 2),
            "share_within_1_std": round(float(np.mean(error <= std)), 3),       # about 0.68 if well calibrated
            "share_within_2_std": round(float(np.mean(error <= 2 * std)), 3)}   # about 0.95 if well calibrated


def chart_model_comparison(table):
    t = table.sort_values("test_mae_m", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(t["model"], t["test_mae_m"], color=BLUE, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.1f} m" if v < 10 else f"{v:.0f} m" for v in t["test_mae_m"]],
                 padding=4, color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(right=t["test_mae_m"].max() * 2.5)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean absolute error on unseen weather days (m, log scale)",
           title="Apogee prediction error by model")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "model_comparison.png")
    plt.close(fig)


def chart_predicted_vs_simulated(name, y_test, pred):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    lo, hi = float(min(y_test.min(), pred.min())), float(max(y_test.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--")
    ax.scatter(y_test, pred, s=10, color=BLUE, alpha=0.6, linewidths=0)
    ax.text(lo, hi, "  dashed line = perfect prediction", color=INK_2, va="top", fontsize=9)
    ax.set(xlabel="Simulated apogee (m)", ylabel="Predicted apogee (m)",
           title=f"{name}: {len(y_test)} simulations on unseen weather days")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "predicted_vs_simulated.png")
    plt.close(fig)


def chart_importance(name, model, columns, test):
    result = permutation_importance(model, test[columns], test[TARGET], n_repeats=10, random_state=SEED,
                                    scoring="neg_mean_absolute_error")
    imp = pd.Series(result.importances_mean, index=columns).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(imp.index, imp.values.clip(min=1e-3), color=BLUE, height=0.6)
    ax.set_xscale("log")                      # design inputs matter far more than weather: a log scale shows both
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Increase in mean absolute error when the input is shuffled (m, log scale)",
           title=f"What drives the {name} prediction")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "input_importance.png")
    plt.close(fig)
    return imp.sort_values(ascending=False)


def chart_learning_curves(curves):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, colour in zip(curves["model"].unique(), (BLUE, ORANGE)):
        c = curves[curves.model == name]
        ax.plot(c["training_runs"], c["test_mae_m"], color=colour, linewidth=2, marker="o", markersize=6, label=name)
        ax.annotate(name, (c["training_runs"].iloc[0], c["test_mae_m"].iloc[0]), xytext=(8, 4),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    sizes = sorted(curves["training_runs"].unique())
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Simulations used for training", ylabel="Mean absolute error on the test days (m, log scale)",
           title="How many simulations does each model need?")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "learning_curves.png")
    plt.close(fig)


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
    ax.set(xlabel="Mean wind towards north, first 1.5 km (m/s)\n(the rocket is launched tilted 5° towards north)",
           ylabel="Apogee above ground (m)", title="Baseline rocket: apogee against wind along the tilt direction")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "baseline_apogee_vs_wind.png")
    plt.close(fig)


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    sims = pd.read_csv(config.SIMULATIONS_FILE)
    sims = sims[sims.status == "ok"]
    baseline = pd.read_csv(config.BASELINE_FILE)
    train, test = split_by_day(sims)
    n_test_days = int(pd.to_datetime(test["weather_time"]).dt.date.nunique())
    print(f"{len(train)} training runs, {len(test)} test runs on {n_test_days} unseen weather days")

    print("Training and cross-validating (the Gaussian processes take a minute or two each):")
    table, fitted = evaluate(train, test)
    table.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    best = table.iloc[0]["model"]                       # lowest cross-validation error
    best_model, best_columns, best_pred = fitted[best]

    print("Learning curves...", flush=True)
    curves = learning_curves([best, XGB] if best != XGB else [XGB], train, test)
    curves.to_csv(config.RESULTS_DIR / "learning_curves.csv", index=False)

    chart_model_comparison(table)
    chart_predicted_vs_simulated(best, test[TARGET], best_pred)
    importance = chart_importance(best, best_model, best_columns, test)
    chart_learning_curves(curves)
    chart_baseline(baseline)

    ok = baseline[baseline.status == "ok"]
    best_row = table.iloc[0]
    mae = table.set_index("model")["test_mae_m"]
    summary = {
        "n_simulations": int(len(sims)),
        "n_training_runs": int(len(train)),
        "n_test_runs": int(len(test)),
        "n_test_days": n_test_days,
        "apogee_range_m": [round(float(sims[TARGET].min()), 1), round(float(sims[TARGET].max()), 1)],
        "best_model": best,
        "best_test_mae_m": round(float(best_row["test_mae_m"]), 2),
        "best_test_max_error_m": round(float(best_row["test_max_error_m"]), 1),
        "best_test_r2": round(float(best_row["test_r2"]), 6),
        "test_mae_m_by_model": {name: round(float(v), 2) for name, v in mae.items()},
        "mean_simulation_time_s": round(float(sims["sim_time_s"].mean()), 3),
        "best_predictions_per_second": round(float(best_row["predictions_per_second"])),
        "n_weather_snapshots": int(len(ok)),
        "baseline_apogee_mean_m": round(float(ok[TARGET].mean()), 1),
        "baseline_apogee_std_m": round(float(ok[TARGET].std()), 1),
        "baseline_apogee_min_m": round(float(ok[TARGET].min()), 1),
        "baseline_apogee_max_m": round(float(ok[TARGET].max()), 1),
        "baseline_lowest_apogee_time": str(ok.loc[ok[TARGET].idxmin(), "weather_time"]),
        "input_importance_m": importance.round(2).to_dict(),
    }
    if best in (GP, GP_NO_WEATHER):
        summary["error_bars"] = error_bar_coverage(best_model, best_columns, test)
    (config.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 180)
    print()
    print(table.round({"cv_mae_m": 2, "cv_r2": 5, "test_mae_m": 2, "test_rmse_m": 2, "test_max_error_m": 1,
                       "test_r2": 5, "predictions_per_second": 0}).to_string(index=False))
    print(f"\nBest by cross-validation: {best}")
    print(curves.pivot(index="training_runs", columns="model", values="test_mae_m").round(2).to_string())
    if "error_bars" in summary:
        print(f"Error bars: {summary['error_bars']}")
    print(f"\nCharts and summary saved in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
