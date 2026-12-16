"""The physics side: the rocket, its motor, the weather and one simulated flight.

RocketPy solves the full 6-degree-of-freedom equations of motion (3 for position,
3 for orientation), so wind can tilt the rocket, not just push it sideways.
"""
import warnings
from functools import lru_cache

import numpy as np
import xarray as xr
from rocketpy import Environment, Flight, GenericMotor, Rocket

import config

warnings.filterwarnings("ignore")  # RocketPy prints many harmless warnings
G0 = 9.80665  # standard gravity (m/s^2)
LOG_PROFILE_HEIGHTS_M = (2, 5, 10, 20, 50, 100, 150, 200, 300)  # heights above ground for the wind profile
CALISTO_INERTIA = (6.321, 6.321, 0.034)  # kg m^2 about the pitch, yaw and roll axes at the reference mass


def propellant_mass(thrust_n):
    """Rocket equation: total impulse = thrust x burn time = propellant mass x Isp x g0."""
    return thrust_n * config.BURN_TIME_S / (config.SPECIFIC_IMPULSE_S * G0)


@lru_cache(maxsize=1)
def drag_curve():
    """RocketPy's published Calisto drag curve. Columns: Mach number, drag coefficient."""
    return np.loadtxt(config.DRAG_CURVE_FILE, delimiter=",")


def build_rocket(thrust_n, rocket_mass_kg, drag_factor=1.0):
    """Calisto airframe (RocketPy's example rocket) with a constant-thrust motor.

    drag_factor scales the whole drag curve (1.1 = 10 % more drag than published).
    """
    motor = GenericMotor(
        thrust_source=thrust_n,                 # constant thrust (N)
        burn_time=config.BURN_TIME_S,
        chamber_radius=0.033, chamber_height=0.62, chamber_position=0.397,
        propellant_initial_mass=propellant_mass(thrust_n),
        nozzle_radius=0.033,
        dry_mass=1.815, center_of_dry_mass_position=0.317,
        dry_inertia=(0.125, 0.125, 0.002), nozzle_position=0,
    )
    drag = (drag_curve() * [1.0, drag_factor]).tolist()    # scale only the drag-coefficient column
    mass_ratio = rocket_mass_kg / config.REFERENCE_MASS_KG  # a heavier airframe also resists rotation more
    rocket = Rocket(
        radius=0.0635, mass=rocket_mass_kg,
        inertia=tuple(i * mass_ratio for i in CALISTO_INERTIA),
        power_off_drag=drag,                    # after burnout
        power_on_drag=drag,                     # while the motor burns (RocketPy's two curves are identical)
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=-1.255)
    rocket.add_nose(length=0.55829, kind="vonKarman", position=1.278)
    rocket.add_trapezoidal_fins(n=4, root_chord=0.120, tip_chord=0.060, span=0.110, position=-1.04956)
    rocket.add_tail(top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.194656)
    rocket.set_rail_buttons(upper_button_position=0.0818, lower_button_position=-0.618)
    return rocket


@lru_cache(maxsize=4)
def _weather_at_site(weather_file):
    """Open the weather file once and interpolate the 3 x 3 grid box to the exact site."""
    with xr.open_dataset(weather_file) as ds:
        return ds.interp(lat=config.LATITUDE, lon=config.LONGITUDE).load()


def atmosphere_profile(when, weather_file=config.WEATHER_FILE):
    """Vertical profile above the site for one snapshot, as (height, value) points.

    Heights are above sea level. Above the lowest MERRA-2 pressure level that sits above
    the ground we use MERRA-2 directly. Below it:
      - pressure: MERRA-2's surface pressure (PS) at the ground,
      - temperature: the lowest level's value, warmed at the standard lapse rate,
      - wind: logarithmic boundary-layer profile, u(z) = u_ref * ln(z/z0) / ln(z_ref/z0),
        which is zero at the ground and grows quickly in the first few tens of metres.
    """
    snap = _weather_at_site(str(weather_file)).sel(time=np.datetime64(when), method="nearest")
    ground = float(snap["PHIS"]) / G0                    # ground height from surface geopotential
    keep = (snap["H"] > ground + 1).values & np.isfinite(snap["T"].values)
    H, lev = snap["H"].values[keep], snap["lev"].values[keep]
    T, U, V = snap["T"].values[keep], snap["U"].values[keep], snap["V"].values[keep]
    order = np.argsort(H)
    H, lev, T, U, V = H[order], lev[order], T[order], U[order], V[order]

    z_ref = H[0] - ground                                # lowest level's height above the ground
    z = np.array([h for h in LOG_PROFILE_HEIGHTS_M if h < z_ref - 1], dtype=float)
    z0 = config.ROUGHNESS_LENGTH_M
    log_factor = np.log(z / z0) / np.log(z_ref / z0)

    def points(heights, values):
        return np.column_stack([heights, values]).tolist()

    return {
        "ground_m": ground,
        "pressure": points(np.r_[ground, H], np.r_[float(snap["PS"]), lev * 100]),
        "temperature": points(np.r_[ground, H], np.r_[T[0] + config.LAPSE_RATE_K_PER_M * z_ref, T]),
        "wind_u": points(np.r_[ground, ground + z, H], np.r_[0.0, U[0] * log_factor, U]),
        "wind_v": points(np.r_[ground, ground + z, H], np.r_[0.0, V[0] * log_factor, V]),
    }


def make_environment(when, weather_file=config.WEATHER_FILE):
    """Launch site + MERRA-2 atmosphere for one 3-hourly snapshot (when = datetime)."""
    profile = atmosphere_profile(when, weather_file)
    env = Environment(date=(when.year, when.month, when.day, when.hour),
                      latitude=config.LATITUDE, longitude=config.LONGITUDE,
                      elevation=profile["ground_m"])
    env.set_atmospheric_model(type="custom_atmosphere", pressure=profile["pressure"],
                              temperature=profile["temperature"],
                              wind_u=profile["wind_u"], wind_v=profile["wind_v"])
    return env


def weather_features(env):
    """Summarise the weather in a few numbers the ML models can use.

    Wind is split into east (u) and north (v) parts. The rocket tilts north, so v
    lines up with the direction of flight and u blows across it.
    """
    ground = env.elevation
    layer = ground + np.arange(0, 1501, 50)       # the first 1.5 km the rocket climbs through
    return {
        "wind_u_10m_ms": float(env.wind_velocity_x(ground + 10)),   # 10 m = standard weather-station height
        "wind_v_10m_ms": float(env.wind_velocity_y(ground + 10)),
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
