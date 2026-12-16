"""All project settings in one place.

Change the launch site, the weather year or the sampling ranges here; the
three scripts (01, 02, 03) all read from this file.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# --- Launch site --------------------------------------------------------------
# Kept from the original notebook: a site near Cambridge, UK.
SITE_NAME = "cambridge_uk"
LATITUDE = 52.0
LONGITUDE = 0.12

# --- Weather: NASA MERRA-2 -----------------------------------------------------
# M2I3NPASM = 3-hourly snapshots on 42 *pressure* levels (lev is in hPa).
# The original notebook used M2I3NVASM, whose lev is a model-level number (1-72),
# not a pressure, which is why its atmosphere came out at 72 hPa at the ground.
MERRA2_COLLECTION_ID = "C1276812879-GES_DISC"   # CMR concept ID for M2I3NPASM v5.12.4
WEATHER_YEAR = 2024
DAY_STRIDE = 3            # every 3rd day -> about 122 days x 8 snapshots = ~976 weather cases
WEATHER_VARIABLES = ["T", "U", "V", "H", "PHIS", "PS"]
#   T = temperature (K), U/V = east/north wind (m/s), H = height of each pressure level (m),
#   PHIS = surface geopotential (m^2/s^2, gives ground height), PS = surface pressure (Pa)
WEATHER_DAILY_DIR = DATA_DIR / "merra2_daily"
WEATHER_FILE = DATA_DIR / f"merra2_{SITE_NAME}_{WEATHER_YEAR}.nc"

# Near the ground: MERRA-2's lowest pressure level above the ground is often 100-300 m up.
# Below it we use the surface pressure, cool the air at the standard lapse rate, and
# shape the wind with the logarithmic profile of the atmospheric boundary layer.
ROUGHNESS_LENGTH_M = 0.1      # assumption: open farmland around the site
LAPSE_RATE_K_PER_M = 0.0065   # standard atmosphere

# --- Rocket and motor -----------------------------------------------------------
# Airframe = RocketPy's "Calisto" example rocket, as in the original notebook.
# Drag = RocketPy's published Calisto drag curve (drag coefficient against Mach number).
DRAG_CURVE_FILE = DATA_DIR / "calisto_drag_curve.csv"
REFERENCE_MASS_KG = 14.426    # Calisto's airframe mass; its inertia is scaled from this value
# Motor = constant thrust for BURN_TIME_S. Propellant mass is worked out from the
# rocket equation so that more thrust also means more propellant:
#     total impulse = thrust x burn time = propellant mass x Isp x g0
BURN_TIME_S = 2.0
SPECIFIC_IMPULSE_S = 195.0    # assumption: typical of ammonium-perchlorate hobby motors
RAIL_LENGTH_M = 5.2
HEADING_DEG = 0.0             # rocket tilts towards north

# --- Monte Carlo ------------------------------------------------------------------
RANDOM_SEED = 42
N_SURROGATE_RUNS = 2000       # runs used to train the ML models
THRUST_RANGE_N = (700.0, 1700.0)
ROCKET_MASS_RANGE_KG = (8.0, 18.0)       # airframe mass, motor not included
INCLINATION_RANGE_DEG = (75.0, 90.0)     # 90 = vertical
DRAG_FACTOR_RANGE = (0.9, 1.1)           # +/-10 % uncertainty on the drag coefficient

# Baseline design flown through every weather snapshot (weather-only Monte Carlo)
BASELINE = {"thrust_n": 1200.0, "rocket_mass_kg": 14.426, "inclination_deg": 85.0, "drag_factor": 1.0}

SIMULATIONS_FILE = DATA_DIR / "simulations.csv"
BASELINE_FILE = DATA_DIR / "baseline_weather_dispersion.csv"
