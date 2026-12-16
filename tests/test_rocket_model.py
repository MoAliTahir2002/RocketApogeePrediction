"""Physics sanity checks: run with  pytest  from the project folder."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rocketpy import Environment  # noqa: E402

import rocket_model  # noqa: E402


def standard_env():
    env = Environment(latitude=52.0, longitude=0.12, elevation=14)
    env.set_atmospheric_model(type="standard_atmosphere")
    return env


def test_propellant_mass_follows_rocket_equation():
    # 1000 N for 2 s = 2000 N.s; with Isp 195 s that needs about 1.05 kg of propellant
    assert abs(rocket_model.propellant_mass(1000) - 2000 / (195 * 9.80665)) < 1e-9


def test_rocket_is_stable():
    # Static margin above about 1 calibre means the fins keep the nose pointing forward
    rocket = rocket_model.build_rocket(thrust_n=1200, rocket_mass_kg=14.4)
    assert rocket.static_margin(0) > 1.0


def test_more_thrust_flies_higher():
    env = standard_env()
    low = rocket_model.run_flight(env, 900, 14.4, 85)["apogee_m"]
    high = rocket_model.run_flight(env, 1500, 14.4, 85)["apogee_m"]
    assert high > low > 0


def test_heavier_rocket_flies_lower():
    env = standard_env()
    light = rocket_model.run_flight(env, 1200, 10, 85)["apogee_m"]
    heavy = rocket_model.run_flight(env, 1200, 18, 85)["apogee_m"]
    assert light > heavy


def test_drag_curve_is_the_published_calisto_curve():
    mach, cd = rocket_model.drag_curve().T
    assert 0.35 < np.interp(0.3, mach, cd) < 0.45              # about 0.38 at Mach 0.3
    assert np.interp(1.0, mach, cd) > np.interp(0.3, mach, cd)  # drag rises near the speed of sound


def test_more_drag_flies_lower():
    env = standard_env()
    low_drag = rocket_model.run_flight(env, 1200, 14.4, 85, drag_factor=0.9)["apogee_m"]
    high_drag = rocket_model.run_flight(env, 1200, 14.4, 85, drag_factor=1.1)["apogee_m"]
    assert low_drag > high_drag


def test_rocket_stays_stable_across_the_design_range():
    for thrust, mass in [(700, 8), (700, 18), (1700, 8), (1700, 18)]:
        assert rocket_model.build_rocket(thrust, mass).static_margin(0) > 1.0


# --- Real MERRA-2 sample: 1 January 2024, 3 x 3 grid box around the site (91 kB) ---
SAMPLE = Path(__file__).resolve().parent / "data" / "merra2_sample_20240101.nc"


def sample_env(hour=12):
    import datetime as dt
    return rocket_model.make_environment(dt.datetime(2024, 1, 1, hour), SAMPLE)


def test_real_weather_is_physical():
    env = sample_env()
    ground = env.elevation
    assert 950e2 < env.pressure(ground) < 1050e2      # Pa: ground pressure close to sea-level values
    assert 1.1 < env.density(ground) < 1.4            # kg/m^3
    assert env.pressure(ground + 1000) < env.pressure(ground)


def test_wind_is_weaker_near_the_ground():
    env = sample_env()
    ground = env.elevation
    assert env.wind_speed(ground + 2) < env.wind_speed(ground + 10) < env.wind_speed(ground + 500)


def test_flight_through_real_weather():
    out = rocket_model.run_flight(sample_env(), 1200, 14.426, 85)
    assert 300 < out["apogee_m"] < 3000
