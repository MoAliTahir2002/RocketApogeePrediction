# Rocket apogee prediction: real weather, 6-DOF simulation and ML surrogate models

How high will a rocket go, given its design and the weather on launch day? This project:

1. downloads a year of real upper-air weather above a UK launch site from **NASA MERRA-2**,
2. flies a model rocket through that weather about 3,000 times with **RocketPy**, a 6-degree-of-freedom flight simulator,
3. trains machine-learning models to predict the apogee (the highest point) **without running the simulation**, and tests them on weather days they have never seen.

## Results

Every number below comes from the files in [`data/`](data/) and [`results/`](results/), which the three scripts regenerate. Re-running on another computer can change the last digit or so, because floating-point arithmetic differs slightly between systems.

**The weather alone moves the apogee by about 110 m.** One baseline rocket (1,200 N for 2 s, launched 5° off vertical) was flown through all 976 weather snapshots of 2024. It reached 763 m on average, with a range of 674 m to 783 m. The lowest flight was at 06:00 UTC on 8 December 2024, the day after [Storm Darragh](https://weather.metoffice.gov.uk/warnings-and-advice/uk-storm-centre/uk-storm-season-2024-25) crossed the UK, with a mean wind of 28 m/s from the north over the first 1.5 km.

![Apogee of the baseline rocket against the wind along its tilt direction](results/baseline_apogee_vs_wind.png)

The shape has a physical cause. The fins turn the rocket's nose into the wind. The rocket is launched tilted towards north, so a wind from the north tilts it further from vertical and it flies lower. A light wind from the south pushes it back towards vertical, and it flies highest when that wind averages roughly 5 to 8 m/s.

**A Gaussian process predicts the simulator's apogee to within 0.7 m on average.** The models were trained on 1,604 simulations with varied thrust, mass, launch angle, drag and weather (apogees from 177 m to 2,404 m), then tested on 396 simulations from 25 weather days that were held out.

| Model | Mean error (m) | Worst error (m) | R² |
|---|---|---|---|
| **Gaussian process** | **0.7** | **6.8** | **0.99999** |
| Cubic polynomial | 4.2 | 26.6 | 0.9999 |
| XGBoost | 13.4 | 60.8 | 0.9986 |
| Gaussian process without the weather inputs | 16.9 | 128.0 | 0.9974 |
| Random forest | 24.2 | 136.6 | 0.9950 |
| Linear regression (baseline) | 71.5 | 322.7 | 0.9626 |
| KNN, scaled inputs | 111.6 | 512.4 | 0.9060 |
| KNN, unscaled inputs (as in the 2025 notebook) | 218.7 | 833.3 | 0.6614 |

![Prediction error by model](results/model_comparison.png)

What the table shows:

- **The weather inputs matter.** The same Gaussian process without them is 23 times worse (16.9 m against 0.7 m).
- **Smooth models suit a smooth simulator.** Tree models (random forest, XGBoost) approximate a smooth curve with steps, so they need far more data. A Gaussian process trained on only 100 simulations (4.1 m) beats XGBoost trained on all 1,604 (13.4 m).
- **Scaling matters for KNN.** Without it, thrust (hundreds of newtons) swamps every other input.
- **The error bars can be trusted.** The Gaussian process gives an uncertainty with each prediction; 94 % of the test answers fell inside its ±2 standard deviations (95 % is ideal).
- **Which inputs matter:** thrust and mass dominate. After them come the launch angle and the 10 m wind along the tilt direction, which matters more than a ±10 % uncertainty in drag.

![Learning curves: test error against number of training simulations](results/learning_curves.png)

An R² this close to 1 is expected here: the models are copying a deterministic simulator, not predicting real flights. The useful numbers are the errors in metres. The pay-off is speed: a simulated flight takes about 0.15 s, while the trained model makes tens of thousands of predictions per second.

## How it works

```
NASA MERRA-2 (M2I3NPASM)          RocketPy 6-DOF simulator           ML surrogate models
3-hourly winds, temperature  -->  Monte Carlo over designs and  -->  8 models compared on
on 42 pressure levels             weather snapshots                  unseen weather days
01_download_weather.py            02_run_monte_carlo.py              03_train_models.py
```

**Step 1, weather.** MERRA-2 is NASA's reanalysis of the global atmosphere since 1980. The script uses OPeNDAP to download only a 3 x 3 box of grid points around the site (a few kilobytes per day instead of a global file), for every 3rd day of 2024 at all 8 daily times. For each snapshot the 3 x 3 box is interpolated to the exact site and turned into a vertical profile. MERRA-2's lowest pressure level above the ground is often 100-300 m up, so below it the model uses MERRA-2's surface pressure at the ground, warms the air at the standard lapse rate, and shapes the wind with the logarithmic boundary-layer profile (zero at the ground, roughness length 0.1 m for open farmland). Without this, the rocket would leave the launch rail in wind from a few hundred metres up, roughly 1.5 times too strong.

**Step 2, simulation.** The rocket is RocketPy's "Calisto" airframe with RocketPy's published drag curve (drag coefficient against Mach number) and a constant-thrust motor. Propellant mass comes from the rocket equation (total impulse = propellant mass x Isp x g0), so more thrust also means more propellant. Two sets of runs:
- *Part A:* one baseline design flown through every weather snapshot, showing how much the weather alone moves the apogee.
- *Part B:* 2,000 runs with thrust (700-1,700 N), airframe mass (8-18 kg), launch angle (75-90°) and a ±10 % drag factor spread by Latin hypercube sampling, each with a random weather snapshot. This is the data for step 3.

**Step 3, ML.** The models learn apogee from the four design values plus six weather numbers (wind along and across the tilt direction at 10 m and averaged over the first 1.5 km, ground temperature and air density). Every run from 20 % of the weather days is held out as the test set, so the test weather is never seen in training. Five-fold cross-validation on the rest, also split by day, picks the best model. A Gaussian process is a smooth interpolator: it assumes runs with similar inputs give similar apogees and learns from the data how much each input matters. It is the standard choice for emulating a simulation.

## Data

| | |
|---|---|
| Weather source | NASA GMAO MERRA-2, `inst3_3d_asm_Np` (M2I3NPASM) v5.12.4, DOI [10.5067/QBZ6MG944HW0](https://doi.org/10.5067/QBZ6MG944HW0) |
| Access | NASA Earthdata login, OPeNDAP subsetting via `pydap` and `earthaccess` |
| Site | 52.0 N, 0.12 E (near Cambridge, UK) |
| Period | 2024, every 3rd day, 3-hourly (976 snapshots) |
| Drag curve | RocketPy's Calisto example data (MIT licence, see `THIRD_PARTY_NOTICES.md`) |

## Run it yourself

Needs Python 3.12 or newer. The weather file is included, so you can skip the download and start at `02`. To download it again you need a free [NASA Earthdata account](https://urs.earthdata.nasa.gov).

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (macOS/Linux)
pip install -r requirements.txt
pytest                          # 10 physics checks, including one real day of MERRA-2 data
python 01_download_weather.py   # optional: asks for your Earthdata login the first time
python 02_run_monte_carlo.py    # about 3,000 flights, a few minutes
python 03_train_models.py       # trains and tests the models, a few minutes
```

## Project history

**Version 1 (July 2025)** was a Google Colab notebook built during the UKSEDS x AI Vision programme. It is kept unchanged in [`original_2025/`](original_2025/). Reviewing it in December 2026 showed:

- **Wrong pressure profile.** It used MERRA-2's *model-level* product (M2I3NVASM), whose `lev` coordinate is a level number from 1 to 72, but treated it as pressure in hPa. Its own output shows 72 hPa and 0.09 kg/m³ at the ground; the real values are about 1,000 hPa and 1.2 kg/m³.
- **The run never finished.** The motor cell failed, so no simulations or models ran.
- **Weather was not an input.** One fixed weather profile was used for every run.
- **Drag.** It used a drag coefficient of 0.6 while the motor burns, 50 % above its 0.4 after burnout. RocketPy's published curve for this airframe is about 0.39 in both cases.
- **Unscaled KNN.** Thrust (a spread of 1,000 N) swamped launch angle and mass (about 15 units each) in the distance calculation.
- **100 runs and a single 20-run test.** Too few for a reliable score.

**Version 2 (December 2026)** switches to the pressure-level product, adds a surface layer (ground pressure and a logarithmic wind profile), uses a year of weather as a model input, uses the published drag curve, makes propellant mass and inertia physically consistent, spreads designs with Latin hypercube sampling, tests on unseen weather days, compares smooth and tree-based models against a baseline, and adds tests.

## Limitations

- Results come from a simulator, not real flights. The ML models are only as good as RocketPy's physics and the assumed rocket.
- The six weather numbers summarise the wind profile; the models never see the full profile.
- The ground height is MERRA-2's grid-averaged terrain (about 60 m), not the site's exact height.
- The near-ground wind assumes a neutral boundary layer; real wind profiles change with atmospheric stability (for example on calm, clear nights).
- A Gaussian process slows down sharply beyond a few thousand training runs.
- One launch site and one year.

## Author

Mohammed Ali Tahir, BEng Aerospace Engineering (First Class), Queen Mary University of London  
[LinkedIn](https://www.linkedin.com/in/ali-tahir-545607240) · [GitHub](https://github.com/MoAliTahir2002)

## Acknowledgements

MERRA-2 data: Global Modeling and Assimilation Office (GMAO), NASA Goddard Earth Sciences Data and Information Services Center (GES DISC). Flight simulation and the Calisto drag curve: [RocketPy](https://github.com/RocketPy-Team/RocketPy).
