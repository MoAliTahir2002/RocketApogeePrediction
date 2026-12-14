"""The physics side: the rocket, its motor, the weather and one simulated flight.

RocketPy solves the full 6-degree-of-freedom equations of motion (3 for position,
3 for orientation), so wind can tilt the rocket, not just push it sideways.
"""
import warnings

import numpy as np
from rocketpy import Environment, Flight, GenericMotor, Rocket

import config

warnings.filterwarnings("ignore")  # RocketPy prints many harmless warnings
G0 = 9.80665  # standard gravity (m/s^2)


def propellant_mass(thrust_n):
    """Rocket equation: total impulse = thrust x burn time = propellant mass x Isp x g0."""
    return thrust_n * config.BURN_TIME_S / (config.SPECIFIC_IMPULSE_S * G0)


def build_rocket(thrust_n, rocket_mass_kg, drag_factor=1.0):
    """Calisto airframe (RocketPy's example rocket) with a constant-thrust motor."""
    motor = GenericMotor(
        thrust_source=thrust_n,                 # constant thrust (N)
        burn_time=config.BURN_TIME_S,
        chamber_radius=0.033, chamber_height=0.62, chamber_position=0.397,
        propellant_initial_mass=propellant_mass(thrust_n),
        nozzle_radius=0.033,
        dry_mass=1.815, center_of_dry_mass_position=0.317,
        dry_inertia=(0.125, 0.125, 0.002), nozzle_position=0,
    )
    rocket = Rocket(
        radius=0.0635, mass=rocket_mass_kg, inertia=(6.321, 6.321, 0.034),
        power_off_drag=0.4 * drag_factor,       # drag coefficient after burnout
        power_on_drag=0.6 * drag_factor,        # drag coefficient while the motor burns
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=-1.255)
    rocket.add_nose(length=0.55829, kind="vonKarman", position=1.278)
    rocket.add_trapezoidal_fins(n=4, root_chord=0.120, tip_chord=0.060, span=0.110, position=-1.04956)
    rocket.add_tail(top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.194656)
    rocket.set_rail_buttons(upper_button_position=0.0818, lower_button_position=-0.618)
    return rocket


def make_environment(when, weather_file=config.WEATHER_FILE):
    """Launch site + MERRA-2 atmosphere for one 3-hourly snapshot (when = datetime)."""
    env = Environment(date=(when.year, when.month, when.day, when.hour),
                      latitude=config.LATITUDE, longitude=config.LONGITUDE)
    env.set_atmospheric_model(type="Reanalysis", file=str(weather_file), dictionary="MERRA2")
    return env


def weather_features(env):
    """Summarise the weather in a few numbers the ML models can use.

    Wind is split into east (u) and north (v) parts. The rocket tilts north, so v
    lines up with the direction of flight and u blows across it.
    """
    ground = env.elevation
    layer = ground + np.arange(0, 1501, 50)       # the first 1.5 km the rocket climbs through
    return {
        "wind_u_ground_ms": float(env.wind_velocity_x(ground)),
        "wind_v_ground_ms": float(env.wind_velocity_y(ground)),
        "wind_u_mean_1500m_ms": float(np.mean([env.wind_velocity_x(h) for h in layer])),
        "wind_v_mean_1500m_ms": float(np.mean([env.wind_velocity_y(h) for h in layer])),
        "temperature_ground_k": float(env.temperature(ground)),
        "density_ground_kgm3": float(env.density(ground)),
    }


def run_flight(env, thrust_n, rocket_mass_kg, inclination_deg, drag_factor=1.0):
    """Fly one rocket and return the numbers we care about. Stops at apogee to save time."""
    rocket = build_rocket(thrust_n, rocket_mass_kg, drag_factor)
    flight = Flight(rocket=rocket, environment=env, rail_length=config.RAIL_LENGTH_M,
                    inclination=inclination_deg, heading=config.HEADING_DEG,
                    terminate_on_apogee=True)
    return {
        "apogee_m": float(flight.apogee - env.elevation),           # height above the ground
        "apogee_time_s": float(flight.apogee_time),
        "max_speed_ms": float(flight.max_speed),
        "max_mach": float(flight.max_mach_number),
        "rail_exit_speed_ms": float(flight.out_of_rail_velocity),
        "static_margin_cal": float(rocket.static_margin(0)),
        "drift_at_apogee_m": float(np.hypot(flight.apogee_x, flight.apogee_y)),
    }
