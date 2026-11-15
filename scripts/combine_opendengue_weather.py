"""Combine OpenDengue case trajectories with extracted Open-Meteo weather.

Restricts data/opendengue/{metadata,trajectories}[_tag].npz to the geocoded
locations (*_geocoding.csv, flag == "OK") and attaches each window's
temperature_2m_mean / rain_mean series (weekly_by_window.csv) alongside the
existing cases / norm_inc / prior_means arrays.

Output mirrors the existing metadata.csv + trajectories.npz convention
exactly (row i in metadata_geocoded[_tag].csv <-> index i in every array in
climate_trajectories[_tag].npz) so it drops into the same position-based
indexing pattern src/utils/epiyear.py's load_epi_years() already uses.

--tag selects the admin1 (default, tag="") vs admin0/national (tag="admin0")
input/output file set -- same combine logic either way, since admin0's
metadata/geocoding files already share the admin1 files' schema (admin1
column is the "NATIONAL" sentinel).

Usage (run from the repository root, as a module so src/ stays importable -- see
scripts/__init__.py):
    python -m scripts.combine_opendengue_weather
    python -m scripts.combine_opendengue_weather --tag admin0
"""

import argparse

import numpy as np
import pandas as pd

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Combine OpenDengue cases with Open-Meteo weather")
    ap.add_argument("--data-dir", type=str, default="data/opendengue")
    ap.add_argument("--tag", type=str, default="",
                     help="'' for admin1 (default), 'admin0' for national-level")
    ap.add_argument("--geocoding", type=str, default=None,
                     help="Default: {data-dir}/{admin0_geocoding|admin1_geocoding}.csv based on --tag")
    ap.add_argument("--weather", type=str, default=None,
                     help="Default: {data-dir}/weather[_admin0]/weekly_by_window.csv based on --tag")
    args = ap.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    geocoding_path = args.geocoding or f"{args.data_dir}/{'admin0' if args.tag else 'admin1'}_geocoding.csv"
    weather_path = args.weather or f"{args.data_dir}/weather{suffix}/weekly_by_window.csv"

    meta = pd.read_csv(f"{args.data_dir}/metadata{suffix}.csv")
    npz = np.load(f"{args.data_dir}/trajectories{suffix}.npz", allow_pickle=True)
    geo = pd.read_csv(geocoding_path)
    geo_ok = geo[geo["flag"] == "OK"][["iso", "admin1", "latitude", "longitude"]]
    weekly = pd.read_csv(weather_path)

    # Restrict to geocoded locations, preserving metadata.csv's row order/index
    # so it stays position-aligned with trajectories.npz.
    keep_mask = meta.set_index(["iso", "admin1"]).index.isin(
        geo_ok.set_index(["iso", "admin1"]).index
    )
    keep_idx = np.where(keep_mask)[0]
    meta_kept = meta.iloc[keep_idx].reset_index(drop=True)
    meta_kept = meta_kept.merge(geo_ok, on=["iso", "admin1"], how="left")

    print(f"{len(meta)} total windows -> {len(meta_kept)} kept (geocoded locations)")

    weekly_idx = weekly.set_index(["iso", "admin1", "iso_year", "week"])

    temperature_arr, rain_arr = [], []
    n_partial = 0
    for row in meta_kept.itertuples():
        wk = weekly_idx.loc[(row.iso, row.admin1, row.iso_year)].sort_index()
        if len(wk) != 52:
            raise ValueError(f"{row.iso}/{row.admin1}/{row.iso_year}: expected 52 weeks, got {len(wk)}")
        if (wk["n_days"] < 7).any():
            n_partial += 1
        temperature_arr.append(wk["temperature_2m_mean"].to_numpy(dtype=np.float64))
        rain_arr.append(wk["rain_mean"].to_numpy(dtype=np.float64))

    print(f"{n_partial}/{len(meta_kept)} windows contain a partial-coverage week (archive-lag edge)")

    out_npz = f"{args.data_dir}/climate_trajectories{suffix}.npz"
    out_meta = f"{args.data_dir}/metadata_geocoded{suffix}.csv"

    np.savez_compressed(
        out_npz,
        cases=np.array([npz["cases"][i] for i in keep_idx], dtype=object),
        norm_inc=np.array([npz["norm_inc"][i] for i in keep_idx], dtype=object),
        prior_means=npz["prior_means"][keep_idx],
        temperature_2m_mean=np.array(temperature_arr, dtype=object),
        rain_mean=np.array(rain_arr, dtype=object),
    )
    meta_kept.to_csv(out_meta, index=False)

    print(f"Wrote {out_meta} ({len(meta_kept)} rows)")
    print(f"Wrote {out_npz} (cases, norm_inc, prior_means, temperature_2m_mean, rain_mean)")
