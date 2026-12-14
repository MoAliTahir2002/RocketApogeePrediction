"""Physics sanity checks: run with  pytest  from the project folder."""
import sys
from pathlib import Path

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
