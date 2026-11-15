"""Pull Open-Meteo weather (temperature, rainfall) for OpenDengue locations.

Uses the reviewed geocoding table (geocode_opendengue_admin1.py output,
filtered to flag == "OK") to fetch one Open-Meteo archive-API series per
(iso, admin1) location spanning that location's full window range, then
slices each window's exact 52-week span to align with the case arrays in
data/opendengue/trajectories.npz (same weekly window layout produced by
extract_opendengue.py: start_date = Monday of ISO week 1, 52 weekly
entries).

Mirrors code/notebooks/weather_data.ipynb (openmeteo_requests + requests_cache
+ retry_requests), scaled from 6 hardcoded locations to the OpenDengue set,
and switched to one fetch per location (not per split) since OpenDengue
windows are not calibration/projection-labeled.

Usage (run from the repository root, as a module so src/ stays importable):
    python -m scripts.extract_opendengue_weather \\
        --geocoding data/opendengue/admin1_geocoding.csv \\
        --metadata data/opendengue/metadata.csv \\
        --out-dir data/opendengue/weather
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
    # Open-Meteo's timezone="auto" offsets daily timestamps off midnight
    # (e.g. 04:00 for UTC-4 locations); normalize to calendar dates so
    # exact-midnight window slicing doesn't silently drop the last day.
    df["date"] = df["date"].dt.normalize()
    return df


def slice_window_weekly(daily_df: pd.DataFrame, start_date: pd.Timestamp,
                        n_weeks: int = 52) -> pd.DataFrame:
    """Aggregate a location's daily series into one window's weekly series.

    Week k covers [start_date + 7k, start_date + 7k + 6], matching the
    Monday-start ISO-week convention extract_opendengue.py uses for `cases`.

    rain_mean is a weekly MEAN of daily rainfall (average mm/day over the
    week), not a weekly total -- this deliberately matches the convention
    already baked into the 6 named locations' weather_weekly.csv / data.csv
    (there mislabeled "rain_sum"), which is what the calibrated SEIR models
    were actually trained on. A true weekly total would be ~7x larger and
    not on the same scale as those results.
    """
    daily_df = daily_df.set_index("date")
    rows = []
    for wk in range(n_weeks):
        wk_start = start_date + pd.Timedelta(days=int(7 * wk))
        wk_end = wk_start + pd.Timedelta(days=6)
        seg = daily_df.loc[wk_start:wk_end]
        rows.append({
            "week": wk,
            "temperature_2m_mean": seg["temperature_2m_mean"].mean(),
            "rain_mean": seg["rain_sum"].mean(),
            "n_days": len(seg),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Extract Open-Meteo weather for OpenDengue locations")
    ap.add_argument("--geocoding", type=str, default="data/opendengue/admin1_geocoding.csv")
    ap.add_argument("--metadata", type=str, default="data/opendengue/metadata.csv")
    ap.add_argument("--out-dir", type=str, default="data/opendengue/weather")
    args = ap.parse_args()

    geo = pd.read_csv(args.geocoding)
    geo = geo[geo["flag"] == "OK"].copy()
    print(f"Using {len(geo)} geocoded locations (flag == OK)")

    meta = pd.read_csv(args.metadata)
    meta["start_date"] = pd.to_datetime(meta["start_date"])
    meta["end_date"] = pd.to_datetime(meta["end_date"])
    meta = meta.merge(geo[["iso", "admin1", "latitude", "longitude"]], on=["iso", "admin1"], how="inner")
    n_dropped = len(pd.read_csv(args.metadata)) - len(meta)
    print(f"{len(meta)} windows retained, {n_dropped} dropped (ungeocoded locations)")

    os.makedirs(args.out_dir, exist_ok=True)
    cache_session = requests_cache.CachedSession(f"{args.out_dir}/.cache", expire_after=-1)
    retry_session = retry(cache_session, retries=6, backoff_factor=10)
    client = openmeteo_requests.Client(session=retry_session)

    weekly_rows = []
    locations = meta.groupby(["iso", "admin1"])
    for i, ((iso, admin1), grp) in enumerate(locations, 1):
        lat = grp["latitude"].iloc[0]
        lon = grp["longitude"].iloc[0]
        span_start = grp["start_date"].min()
        span_end = grp["end_date"].max()
        print(f"[{i}/{len(locations)}] {iso}/{admin1}  ({span_start.date()} to {span_end.date()}, "
              f"{len(grp)} windows)")

        loc_dir = f"{args.out_dir}/{iso}_{admin1.replace(' ', '_')}"
        os.makedirs(loc_dir, exist_ok=True)
        daily_path = f"{loc_dir}/weather_daily.csv"

        if os.path.exists(daily_path):
            daily_df = pd.read_csv(daily_path, parse_dates=["date"])
            daily_df["date"] = daily_df["date"].dt.normalize()
        else:
            daily_df = fetch_with_backoff(client, lat, lon, str(span_start.date()), str(span_end.date()))
            daily_df.to_csv(daily_path, index=False)
            time.sleep(1.5)

        for _, w in grp.iterrows():
            wk_df = slice_window_weekly(daily_df, w["start_date"])
            wk_df["iso"] = iso
            wk_df["admin1"] = admin1
            wk_df["iso_year"] = w["iso_year"]
            weekly_rows.append(wk_df)

    weekly_all = pd.concat(weekly_rows, ignore_index=True)
    weekly_all = weekly_all[["iso", "admin1", "iso_year", "week", "temperature_2m_mean", "rain_mean", "n_days"]]
    weekly_all.to_csv(f"{args.out_dir}/weekly_by_window.csv", index=False)

    incomplete = weekly_all[weekly_all["n_days"] < 7]
    print(f"\nWrote {args.out_dir}/weekly_by_window.csv: {len(weekly_all)} location-window-weeks")
    print(f"{len(incomplete)} weeks have <7 days of coverage (window edge effects, check before use)")
