"""Step 1: download a year of real upper-air weather above the launch site.

Source: NASA MERRA-2 reanalysis, collection M2I3NPASM (3-hourly, 42 pressure levels).

Why OPeNDAP?  Each MERRA-2 daily file covers the whole planet (hundreds of MB).
OPeNDAP lets us ask NASA's server for just the small box of grid points around
the launch site, so each day is a few kilobytes instead of a full download.

Why a 3 x 3 box and not one point?  RocketPy interpolates the weather between the
grid points that surround the launch site, so it needs the neighbours too.

Run:  python 01_download_weather.py
The first time, it asks for your NASA Earthdata username and password.
If it stops part-way, run it again: days already downloaded are skipped.
"""
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import earthaccess
import numpy as np
import xarray as xr
from pydap.client import get_cmr_urls

import config

FILL_VALUE = np.float32(1e15)   # MERRA-2's own marker for "no data" (levels below the ground)


def login():
    """Log in to NASA Earthdata. Asks for your username/password the first time and
    saves them (persist=True) so later runs log in automatically."""
    auth = earthaccess.login(strategy="all", persist=True)
    if not auth.authenticated:
        sys.exit("Earthdata login failed. Check your username and password at urs.earthdata.nasa.gov")
    return auth.get_session()


def list_days(session):
    """Ask NASA's catalogue (CMR) for the OPeNDAP address of every daily file in the year."""
    year = config.WEATHER_YEAR
    urls = get_cmr_urls(
        ccid=config.MERRA2_COLLECTION_ID,
        time_range=[f"{year}-01-01T00:00:00Z", f"{year}-12-31T23:59:59Z"],
        limit=400,
        session=session,
    )
    if not urls:
        sys.exit("NASA's catalogue returned no files. Check your internet connection and try again.")
    dated = []
    for url in urls:
        match = re.search(r"\.(\d{8})\.nc4", url)
        if match:
            dated.append((match.group(1), url))
    dated.sort()
    return dated[:: config.DAY_STRIDE]


def grid_box(ds):
    """Indices of the 3 x 3 grid points centred on the grid point nearest the site."""
    j = int(np.abs(ds["lat"].values - config.LATITUDE).argmin())
    i = int(np.abs(ds["lon"].values - config.LONGITUDE).argmin())
    return slice(j - 1, j + 2), slice(i - 1, i + 2)


def download_day(date, url, session, attempts=3):
    """Download one day's 3 x 3 box and save it as a small netCDF file."""
    out = config.WEATHER_DAILY_DIR / f"{date}.nc"
    if out.exists():
        return date, "skipped"
    for attempt in range(1, attempts + 1):
        try:
            # "dap4://" tells pydap to use the newer DAP4 protocol NASA's cloud server speaks
            ds = xr.open_dataset(url.replace("https://", "dap4://", 1), engine="pydap", session=session)
            lat_box, lon_box = grid_box(ds)
            box = ds[config.WEATHER_VARIABLES].isel(lat=lat_box, lon=lon_box).load()
            encoding = {v: {"_FillValue": FILL_VALUE, "dtype": "float32"} for v in config.WEATHER_VARIABLES}
            box.to_netcdf(out, encoding=encoding)
            return date, "ok"
        except Exception as error:  # network hiccups are common; wait and retry
            if attempt == attempts:
                return date, f"failed: {error}"
            time.sleep(5 * attempt)


def combine_days():
    """Join the daily files into one file that RocketPy reads directly."""
    files = sorted(config.WEATHER_DAILY_DIR.glob("*.nc"))
    days = [xr.open_dataset(f) for f in files]
    year = xr.concat(days, dim="time").sortby("time")
    encoding = {v: {"_FillValue": FILL_VALUE, "dtype": "float32"} for v in config.WEATHER_VARIABLES}
    encoding["time"] = {"units": "minutes since 1980-01-01 00:00:00", "dtype": "float64"}
    year.to_netcdf(config.WEATHER_FILE, encoding=encoding)
    for d in days:
        d.close()
    return year


def sanity_check(year):
    """Print the atmosphere at the site for the first snapshot. Ground-level pressure
    should be roughly 950-1050 hPa and air density roughly 1.1-1.35 kg/m^3."""
    from rocketpy import Environment

    first = year["time"].values[0].astype("datetime64[h]").item()
    env = Environment(date=(first.year, first.month, first.day, first.hour),
                      latitude=config.LATITUDE, longitude=config.LONGITUDE)
    env.set_atmospheric_model(type="Reanalysis", file=str(config.WEATHER_FILE), dictionary="MERRA2")
    h = env.elevation
    p_hpa, rho = env.pressure(h) / 100, env.density(h)
    print(f"\nSanity check at {first:%Y-%m-%d %H:%M} UTC, ground height {h:.0f} m:")
    print(f"  pressure {p_hpa:.0f} hPa, temperature {env.temperature(h):.1f} K, density {rho:.3f} kg/m^3")
    if 900 < p_hpa < 1060 and 1.0 < rho < 1.45:
        print("  Looks physically sensible.")
    else:
        print("  WARNING: these values look wrong. Send this output to Claude before going on.")


def main():
    config.WEATHER_DAILY_DIR.mkdir(parents=True, exist_ok=True)
    session = login()
    days = list_days(session)
    print(f"Downloading {len(days)} days of MERRA-2 for {config.SITE_NAME} "
          f"({config.LATITUDE}, {config.LONGITUDE}), {config.WEATHER_YEAR}...")

    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(download_day, d, u, session) for d, u in days]
        for n, job in enumerate(as_completed(jobs), 1):
            date, status = job.result()
            if status.startswith("failed"):
                failures.append((date, status))
            if n % 10 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} days done ({len(failures)} failed)")

    if failures:
        print("\nSome days failed. Run the script again to retry them. First error:")
        print(f"  {failures[0][0]}: {failures[0][1][:300]}")
        if len(failures) > len(days) // 2:
            sys.exit("Most days failed, so the weather file was not built.")

    year = combine_days()
    print(f"\nSaved {year.sizes['time']} weather snapshots to {config.WEATHER_FILE}")
    sanity_check(year)


if __name__ == "__main__":
    main()
