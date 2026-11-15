"""Pull full-history Open-Meteo weather (temperature, rainfall) for the 10
locations used in main.py's fixed calibration set.

Unlike extract_opendengue_weather.py (which fetches only each location's
calibration-window span), this pulls each location's entire available
Open-Meteo archive history -- 1940-01-01 through the most recent date the
archive API has settled data for -- for exploratory climate analysis, not
for feeding the calibration pipeline.

Reuses the same client/retry pattern as extract_opendengue_weather.py
(openmeteo_requests + requests_cache + retry_requests), and the same
lat/lon centroids already computed for these locations in
data/opendengue/metadata_geocoded_admin0.csv / metadata_geocoded.csv.

Usage (run from the repository root, as a module so src/ stays importable):
    python -m scripts.fetch_meteorology_history
"""

import argparse
import os
import time

import openmeteo_requests
import pandas as pd
import requests_cache
from openmeteo_requests.Client import OpenMeteoRequestsError
from retry_requests import retry

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Open-Meteo's ERA5-based archive starts 1940-01-01. The archive API lags
# a few days behind real time before data has settled, so end_date is
# fixed a week before today rather than "today".
EARLIEST_DATE = "1940-01-01"
LAG_DAYS = 7

# (location_dir_name, iso, admin1, latitude, longitude) -- the 10 fixed
# locations from main.py's LOCATIONS_10LOCATIONS_2YEARS,
# collapsed to one row per location (year is irrelevant here). Centroids
# copied from metadata_geocoded_admin0.csv / metadata_geocoded.csv, the
# same points extract_opendengue_weather.py's climate-forced calibration
# already uses.
LOCATIONS = [
    ("BRA",          "BRA", "NATIONAL",  -10.779266466456969, -53.0713723967968),
    ("MEX",          "MEX", "NATIONAL",   23.941083790051994, -102.53247320533862),
    ("VNM",          "VNM", "NATIONAL",   16.16667,            107.83333),
    ("PHL",          "PHL", "NATIONAL",   13.40882,            122.56155),
    ("MYS",          "MYS", "NATIONAL",    2.5,                112.5),
    ("PER_PIURA",     "PER", "PIURA",     -5.122589179329873,  -80.3468222777324),
    ("COL_ATLANTICO", "COL", "ATLANTICO", 10.67688739618922,   -74.96476506715531),
    ("NIC_MANAGUA",   "NIC", "MANAGUA",   12.218080783271024,  -86.2633906173985),
    ("BOL_PANDO",     "BOL", "PANDO",    -11.093669284184362,  -67.3228940368118),
    ("PAN_PANAMA",    "PAN", "PANAMA",    9.051042812573536,   -78.85245237061949),
    # Epidemic-window locations; centroids from
    # data/opendengue/admin0_geocoding.csv / admin1_geocoding.csv. MYS, PER_PIURA, NIC_MANAGUA are above.
    ("ARG",           "ARG", "NATIONAL", -35.355366330921,    -65.16495321686271),
    ("HND",           "HND", "NATIONAL",  14.821494289491188, -86.61349917133056),
    ("LAO",           "LAO", "NATIONAL",  18.497578547068983, 103.76626390042696),
    ("SGP",           "SGP", "NATIONAL",   1.3545842823812917, 103.8182401839099),
    ("BRA_SAO_PAULO", "BRA", "SAO PAULO", -22.313290357450395, -48.75826425665632),
    ("COL_VALLE",     "COL", "VALLE",      3.8581876320395176, -76.51770266512312),
    ("MEX_MORELOS",   "MEX", "MORELOS",   18.742089618615342, -99.0749923945483),
    # Hand-set windows replace MEX/MORELOS with MEX/SAN LUIS POTOSI (admin1_geocoding.csv).
    ("MEX_SAN_LUIS_POTOSI", "MEX", "SAN LUIS POTOSI", 22.58544219616644, -100.41647109874984),
]


def fetch_with_backoff(client, latitude: float, longitude: float,
                       start_date: str, end_date: str, max_retries: int = 30) -> pd.DataFrame:
    """Retry through Open-Meteo's application-level rate-limit errors.

    These arrive as a JSON error body (not a 5xx/429 status), so the
    urllib3-level retry_requests wrapper never sees them as retryable.
    """
    for attempt in range(max_retries):
        try:
            return fetch_daily_weather(client, latitude, longitude, start_date, end_date)
        except OpenMeteoRequestsError as e:
            msg = str(e)
            if "Minutely" in msg:
                wait = 65
            elif "Hourly" in msg:
                wait = 3660
            elif "Daily" in msg:
                wait = 24 * 3600 + 60
            else:
                raise
            print(f"    rate limited, waiting {wait}s (attempt {attempt + 1}/{max_retries})...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Exceeded {max_retries} retries fetching ({latitude}, {longitude})")


def fetch_daily_weather(client, latitude: float, longitude: float,
                        start_date: str, end_date: str) -> pd.DataFrame:
    """One archive-API call -> daily temperature_2m_mean + rain_sum dataframe."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_mean", "rain_sum"],
        "timezone": "auto",
    }
    responses = client.weather_api(ARCHIVE_URL, params=params)
    response = responses[0]
    daily = response.Daily()

    df = pd.DataFrame({
        "date": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit="s", utc=True),
            end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left",
        ).tz_localize(None),
        "temperature_2m_mean": daily.Variables(0).ValuesAsNumpy(),
        "rain_sum": daily.Variables(1).ValuesAsNumpy(),
    })
    df["date"] = df["date"].dt.normalize()
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fetch full-history Open-Meteo weather for the 10 calibration locations")
    ap.add_argument("--out-dir", type=str, default="data/opendengue/weather_full_history")
    args = ap.parse_args()

    end_date = (pd.Timestamp.today().normalize() - pd.Timedelta(days=LAG_DAYS)).date()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_session = requests_cache.CachedSession(f"{args.out_dir}/.cache", expire_after=-1)
    retry_session = retry(cache_session, retries=6, backoff_factor=10)
    client = openmeteo_requests.Client(session=retry_session)

    for i, (loc_dir, iso, admin1, lat, lon) in enumerate(LOCATIONS, 1):
        print(f"[{i}/{len(LOCATIONS)}] {loc_dir}  ({EARLIEST_DATE} to {end_date})", flush=True)

        out_path = f"{args.out_dir}/{loc_dir}/daily.csv"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        if os.path.exists(out_path):
            print(f"    already fetched, skipping ({out_path})")
            continue

        daily_df = fetch_with_backoff(client, lat, lon, EARLIEST_DATE, str(end_date))
        daily_df["iso"] = iso
        daily_df["admin1"] = admin1
        daily_df.to_csv(out_path, index=False)
        print(f"    wrote {len(daily_df)} days -> {out_path}")
        time.sleep(1.5)

    print("\nDone.")
