# Rocket apogee prediction

Predicting how high a model rocket will go from its design and the weather on launch day. The project has three steps.

1. Download a year of upper air weather above a UK launch site from NASA MERRA-2.
2. Fly a model rocket through that weather about 3,000 times in RocketPy, a flight simulator with six degrees of freedom.
3. Train machine learning models to predict the apogee without running the simulator, then test them on weather days they haven't seen.

## Results

The weather alone changes the apogee by about 110 m. A baseline rocket (1,200 N for 2 s, launched 5° off vertical) was flown through all 976 weather snapshots from 2024. It reached 763 m on average, ranging from 674 m to 783 m. The lowest flight was at 06:00 UTC on 8 December 2024. That was the day after [Storm Darragh](https://weather.metoffice.gov.uk/warnings-and-advice/uk-storm-centre/uk-storm-season-2024-25) crossed the UK, with a mean wind of 28 m/s from the north over the first 1.5 km.

![Apogee of the baseline rocket against the wind along its tilt direction](results/baseline_apogee_vs_wind.png)

The rocket is launched tilted towards the north and its fins turn the nose into the wind. A north wind tilts it further from vertical so it flies lower. A light south wind pushes it back towards vertical. The highest flights came with a south wind of roughly 5 to 8 m/s.

For the machine learning part, the models were trained on 1,604 simulations with different thrust, mass, launch angle, drag and weather (apogees from 177 m to 2,404 m). They were tested on 396 simulations from 25 weather days that were kept out of training.

| Model | Mean error (m) | Worst error (m) | R² |
|---|---|---|---|
| Gaussian process | 0.7 | 6.8 | 0.99999 |
| Cubic polynomial | 4.2 | 26.6 | 0.9999 |
| XGBoost | 13.4 | 60.8 | 0.9986 |
| Gaussian process without the weather inputs | 16.9 | 128.0 | 0.9974 |
| Random forest | 24.2 | 136.6 | 0.9950 |
| Linear regression (baseline) | 71.5 | 322.7 | 0.9626 |
| KNN, scaled inputs | 111.6 | 512.4 | 0.9060 |
| KNN, unscaled inputs (as in my 2025 notebook) | 218.7 | 833.3 | 0.6614 |

![Prediction error by model](results/model_comparison.png)

The Gaussian process was the most accurate, with a mean error of 0.7 m. The same model without the weather inputs was 23 times worse (16.9 m). Tree models like random forest and XGBoost approximate a smooth curve with steps, so they need much more data. A Gaussian process trained on only 100 simulations (4.1 m) beat XGBoost trained on all 1,604 (13.4 m).

KNN needs scaled inputs. Without scaling, thrust (hundreds of newtons) swamps every other input.

The Gaussian process also gives an uncertainty with each prediction. 94% of the test answers were inside its ±2 standard deviation band, close to the 95% you would expect. Thrust and mass matter most. After them come the launch angle and the 10 m wind along the tilt direction, which matters more than a ±10% uncertainty in drag.

![Test error against number of training simulations](results/learning_curves.png)

An R² this close to 1 is expected because the models are copying a deterministic simulator, not predicting real flights. The errors in metres are the more useful numbers. The main benefit is speed. One simulated flight takes about 0.15 s, while the trained model makes tens of thousands of predictions per second.

## How it works

`01_download_weather.py` gets the weather. MERRA-2 is NASA's reanalysis of the global atmosphere since 1980. The script uses OPeNDAP to download only a 3 x 3 box of grid points around the site, which is a few kilobytes per day instead of a global file. It takes every 3rd day of 2024 at all 8 daily times. Each snapshot is interpolated to the exact site and turned into a vertical profile.

MERRA-2's lowest pressure level above the ground is often 100 to 300 m up. Below that level the model uses MERRA-2's surface pressure, warms the air at the standard lapse rate and uses a logarithmic boundary layer wind profile (zero at the ground, roughness length 0.1 m for open farmland). Without this the rocket would leave the rail in wind from a few hundred metres up, which is roughly 1.5 times too strong.

`02_run_monte_carlo.py` runs the simulations. The rocket is RocketPy's Calisto airframe with RocketPy's published drag curve and a constant thrust motor. Propellant mass comes from the rocket equation (total impulse = propellant mass x Isp x g0), so more thrust also means more propellant. The first set of runs flies one baseline design through every weather snapshot to show how much the weather alone moves the apogee. The second set is 2,000 runs for training the models. Thrust (700 to 1,700 N), airframe mass (8 to 18 kg), launch angle (75 to 90°) and a ±10% drag factor are spread by Latin hypercube sampling. Each run gets a random weather snapshot.

`03_train_models.py` trains and tests the models. The inputs are the four design values plus six weather numbers: wind along and across the tilt direction (at 10 m and averaged over the first 1.5 km), ground temperature and air density. All runs from 20% of the weather days are held out as the test set, so the test weather is never seen in training. Cross validation with five folds on the rest, also split by day, picks the best model. A Gaussian process assumes that runs with similar inputs give similar apogees. It learns from the data how much each input matters, which makes it a common choice for emulating a simulator.

## Data

| | |
|---|---|
| Weather source | NASA GMAO MERRA-2, `inst3_3d_asm_Np` (M2I3NPASM) v5.12.4, DOI [10.5067/QBZ6MG944HW0](https://doi.org/10.5067/QBZ6MG944HW0) |
| Access | NASA Earthdata login, OPeNDAP subsetting via `pydap` and `earthaccess` |
| Site | 52.0 N, 0.12 E (near Cambridge, UK) |
| Period | 2024, every 3rd day, every 3 hours (976 snapshots) |
| Drag curve | RocketPy's Calisto example data (MIT licence, see `THIRD_PARTY_NOTICES.md`) |

## Running it

Needs Python 3.12 or newer. The weather file is included, so you can skip the download and start at `02`. Downloading it again needs a free [NASA Earthdata account](https://urs.earthdata.nasa.gov).

```
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pytest                          # 10 physics tests, including one real day of MERRA-2 data
python 01_download_weather.py   # optional, asks for an Earthdata login the first time
python 02_run_monte_carlo.py    # about 3,000 flights, a few minutes
python 03_train_models.py       # a few minutes
```

## Project history

The first version (July 2025) was a Google Colab notebook I built during the UKSEDS x AI Vision programme. It is kept unchanged in [`original_2025/`](original_2025/). Going back over it later showed several problems.

- It used MERRA-2's model level product (M2I3NVASM) but treated the level number (1 to 72) as pressure in hPa. Its own output showed 72 hPa and 0.09 kg/m³ at the ground. The real values are about 1,000 hPa and 1.2 kg/m³.
- The motor cell failed, so no simulations or models actually ran.
- One fixed weather profile was used for every run, so weather wasn't an input.
- It used a drag coefficient of 0.6 while the motor burns and 0.4 after burnout. RocketPy's published curve for this airframe is about 0.39 for both.
- KNN was run on unscaled inputs. Thrust (a spread of 1,000 N) swamped launch angle and mass (about 15 units each).
- 100 runs with a single test of 20 runs is too few for a reliable score.

Version 2 fixes these problems. It is described in the sections above.

## Limitations

- The results come from a simulator, not real flights. The models are only as good as RocketPy's physics and the assumed rocket.
- Six weather numbers summarise the wind profile. The models never see the full profile.
- The ground height is MERRA-2's grid averaged terrain (about 60 m), not the site's exact height.
- The wind near the ground assumes a neutral boundary layer. Real wind profiles change with atmospheric stability, for example on calm, clear nights.
- A Gaussian process gets slow beyond a few thousand training runs.
- One launch site and one year of weather.

## Author

Mohammed Ali Tahir, BEng Aerospace Engineering (First Class), Queen Mary University of London

[LinkedIn](https://www.linkedin.com/in/ali-tahir-545607240) | [GitHub](https://github.com/MoAliTahir2002)

## Acknowledgements

MERRA-2 data: Global Modeling and Assimilation Office (GMAO), NASA Goddard Earth Sciences Data and Information Services Center (GES DISC). Flight simulation and the Calisto drag curve: [RocketPy](https://github.com/RocketPy-Team/RocketPy).
