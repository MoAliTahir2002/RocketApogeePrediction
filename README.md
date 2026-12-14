# Rocket apogee prediction with real weather, 6-DOF simulation and ML

**Status: being rebuilt (December 2026). Results will appear here after the full run.**

How high will a rocket go, given its design and the weather on launch day? This project:

1. downloads a year of real upper-air weather above a UK launch site from **NASA MERRA-2**,
2. flies a model rocket through that weather thousands of times with **RocketPy**, a 6-degree-of-freedom flight simulator,
3. trains machine-learning models to predict the apogee (the highest point) **without running the simulation**, and tests them on simulations they have never seen.

## Results

*To be filled in from `results/summary.json` after the full run.*

## How it works

```
NASA MERRA-2 (M2I3NPASM)          RocketPy 6-DOF simulator           ML surrogate models
3-hourly winds, temperature  -->  Monte Carlo over designs and  -->  linear, KNN, random forest,
on 42 pressure levels             weather snapshots                  XGBoost; tested on unseen runs
01_download_weather.py            02_run_monte_carlo.py              03_train_models.py
```

**Step 1, weather.** MERRA-2 is NASA's reanalysis of the global atmosphere since 1980. The script uses OPeNDAP to download only a 3 x 3 box of grid points around the site (a few kilobytes per day instead of a global file), for every 3rd day of 2024 at all 8 daily times.

**Step 2, simulation.** The rocket is RocketPy's "Calisto" airframe with a constant-thrust motor. Propellant mass comes from the rocket equation (total impulse = propellant mass x Isp x g0), so more thrust also means more propellant. Two sets of runs:
- *Part A:* one baseline design flown through every weather snapshot, showing how much the weather alone moves the apogee.
- *Part B:* thrust, airframe mass, launch angle and a drag uncertainty factor spread with Latin hypercube sampling, each run with a random weather snapshot. This is the training data for step 3.

**Step 3, ML.** The models learn apogee from the design values plus six weather numbers (wind along and across the flight path at the ground and averaged over the first 1.5 km, ground temperature and air density). 20 % of runs are locked away as a test set; 5-fold cross-validation on the rest compares the models.

## Data

| | |
|---|---|
| Weather source | NASA GMAO MERRA-2, `inst3_3d_asm_Np` (M2I3NPASM) v5.12.4, DOI [10.5067/QBZ6MG944HW0](https://doi.org/10.5067/QBZ6MG944HW0) |
| Access | NASA Earthdata login, OPeNDAP subsetting via `pydap` and `earthaccess` |
| Site | 52.0 N, 0.12 E (near Cambridge, UK) |
| Period | 2024, every 3rd day, 3-hourly |

## Run it yourself

Needs Python 3.12 or newer and a free [NASA Earthdata account](https://urs.earthdata.nasa.gov).

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (macOS/Linux)
pip install -r requirements.txt
python 01_download_weather.py   # asks for your Earthdata login the first time
python 02_run_monte_carlo.py
python 03_train_models.py
pytest                          # physics sanity checks
```

## Project history

**Version 1 (July 2025)** was a Google Colab notebook built during the UKSEDS x AI Vision programme. It is kept unchanged in [`original_2025/`](original_2025/). Reviewing it in December 2026 showed:

- **Wrong pressure profile.** It used MERRA-2's *model-level* product (M2I3NVASM), whose `lev` coordinate is a level number from 1 to 72, but treated it as pressure in hPa. Its own output shows 72 hPa and 0.09 kg/m³ at the ground; the real values are about 1,000 hPa and 1.2 kg/m³.
- **The run never finished.** The motor cell failed, so no simulations or models ran.
- **Weather was not an input.** One fixed weather profile was used for every run.
- **Unscaled KNN.** Thrust (a spread of 1,000 N) swamped launch angle and mass (about 15 units each) in the distance calculation.
- **100 runs and a single 20-run test.** Too few for a reliable score.

**Version 2 (this rebuild)** switches to the pressure-level product read natively by RocketPy, uses a year of weather as a model input, makes propellant mass physically consistent, spreads designs with Latin hypercube sampling, scales features, adds a linear baseline, cross-validation and a held-out test set, and adds tests.

## Limitations

- Results come from a simulator, not real flights. The ML models are only as good as RocketPy's physics and the assumed rocket.
- Below the lowest MERRA-2 pressure level above ground (often a few hundred metres up), the weather is held constant.
- One launch site and one year.

## Author

Mohammed Ali Tahir, BEng Aerospace Engineering (First Class), Queen Mary University of London  
[LinkedIn](https://www.linkedin.com/in/ali-tahir-545607240) · [GitHub](https://github.com/MoAliTahir2002)

## Acknowledgements

MERRA-2 data: Global Modeling and Assimilation Office (GMAO), NASA Goddard Earth Sciences Data and Information Services Center (GES DISC). Flight simulation: [RocketPy](https://github.com/RocketPy-Team/RocketPy).
