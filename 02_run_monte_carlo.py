"""Step 2: run the simulations.

Part A - weather-only Monte Carlo: fly ONE baseline rocket through every weather
snapshot of the year. This shows how much the weather alone moves the apogee.

Part B - training data for the ML models: vary the design (thrust, airframe mass,
launch angle, drag) as well as the weather. The design values are spread with
Latin hypercube sampling, which covers the ranges more evenly than plain random
picks, so fewer runs are needed for the same coverage.

Run:  python 02_run_monte_carlo.py            (uses all CPU cores)
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import qmc

import config


def simulate(task):
    """Run one flight (in a worker process) and return inputs, weather summary and results."""
    from rocket_model import make_environment, run_flight, weather_features

    start = time.perf_counter()
    when = pd.Timestamp(task["weather_time"]).to_pydatetime()
    try:
        env = make_environment(when, task["weather_file"])
        row = {**task, **weather_features(env)}
        row.update(run_flight(env, task["thrust_n"], task["rocket_mass_kg"],
                              task["inclination_deg"], task["drag_factor"]))
        row["status"] = "ok"
    except Exception as error:  # keep going; failed runs are counted and reported
        row = {**task, "status": f"failed: {error}"}
    row["sim_time_s"] = time.perf_counter() - start
    row.pop("weather_file", None)
    return row


def weather_times(weather_file):
    with xr.open_dataset(weather_file) as ds:
        return [str(t) for t in pd.to_datetime(ds["time"].values)]


def run_all(tasks, label):
    workers = os.cpu_count() or 1
    print(f"{label}: {len(tasks)} flights on {workers} CPU cores...")
    rows, t0 = [], time.perf_counter()
    with Pool(workers) as pool:
        for n, row in enumerate(pool.imap_unordered(simulate, tasks, chunksize=8), 1):
            rows.append(row)
            if n % 250 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} done ({time.perf_counter() - t0:.0f} s)")
    df = pd.DataFrame(rows).sort_values("run_id")
    failed = (df["status"] != "ok").sum()
    if failed:
        print(f"  {failed} runs failed. First error: {df.loc[df.status != 'ok', 'status'].iloc[0][:200]}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weather-file", default=str(config.WEATHER_FILE))
    parser.add_argument("--runs", type=int, default=config.N_SURROGATE_RUNS)
    args = parser.parse_args()
    config.DATA_DIR.mkdir(exist_ok=True)
    times = weather_times(args.weather_file)
    print(f"{len(times)} weather snapshots from {times[0][:10]} to {times[-1][:10]}\n")

    # Part A: one design, every weather snapshot
    base = [{"run_id": n, "weather_time": t, "weather_file": args.weather_file, **config.BASELINE}
            for n, t in enumerate(times)]
    baseline = run_all(base, "Part A (baseline design, all weather)")
    baseline.to_csv(config.BASELINE_FILE, index=False)
    ok = baseline[baseline.status == "ok"]
    print(f"  Baseline apogee: mean {ok.apogee_m.mean():.0f} m, "
          f"5th-95th percentile {ok.apogee_m.quantile(0.05):.0f}-{ok.apogee_m.quantile(0.95):.0f} m\n")

    # Part B: designs spread by Latin hypercube, each with a random weather snapshot
    rng = np.random.default_rng(config.RANDOM_SEED)
    ranges = np.array([config.THRUST_RANGE_N, config.ROCKET_MASS_RANGE_KG,
                       config.INCLINATION_RANGE_DEG, config.DRAG_FACTOR_RANGE])
    unit = qmc.LatinHypercube(d=4, seed=config.RANDOM_SEED).random(args.runs)
    designs = qmc.scale(unit, ranges[:, 0], ranges[:, 1])
    tasks = [{"run_id": n, "weather_time": times[rng.integers(len(times))], "weather_file": args.weather_file,
              "thrust_n": d[0], "rocket_mass_kg": d[1], "inclination_deg": d[2], "drag_factor": d[3]}
             for n, d in enumerate(designs)]
    sims = run_all(tasks, "Part B (varied designs + weather)")
    sims.to_csv(config.SIMULATIONS_FILE, index=False)
    print(f"\nSaved {config.BASELINE_FILE.name} and {config.SIMULATIONS_FILE.name} in {config.DATA_DIR}")


if __name__ == "__main__":
    main()
