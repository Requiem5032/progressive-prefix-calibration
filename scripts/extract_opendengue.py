"""Extract weekly dengue time series from OpenDengue temporal extract.

Preserves calendar dates for later meteorological data merging.
Outputs 48-week incident trajectories from locations with ≥48 
contiguous weekly records.

Usage (run from the repository root, as a module so src/ stays importable):
    python -m scripts.extract_opendengue --min-weeks 48 --min-cases 100 --out-dir data/opendengue
"""

import os, zipfile, urllib.request
import numpy as np
import pandas as pd

# ── Config ────────────────────────────────────────────────────────
OPEN_DENGUE_URL = "https://ndownloader.figshare.com/files/54854156"
CACHE_PATH = "data/opendengue/Temporal_extract_V1_3.zip"


def download_if_needed():
    """Download OpenDengue temporal extract if not cached."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        print(f"Downloading {OPEN_DENGUE_URL} ...")
        data = urllib.request.urlopen(OPEN_DENGUE_URL).read()
        with open(CACHE_PATH, "wb") as f:
            f.write(data)
        print(f"  saved {len(data)/1e6:.1f}MB to {CACHE_PATH}")
    else:
        print(f"Using cached {CACHE_PATH}")


def load_weekly_data():
    """Load weekly dengue data from temporal extract.

    OpenDengue weeks are Sunday-start (WHO convention). We shift +1 day
    to Monday-start (ISO 8601) for compatibility with the epi modeling
    literature and our 6 real-location datasets.
    """
    with zipfile.ZipFile(CACHE_PATH) as z:
        csv_name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)

    # Filter to weekly
    weekly = df[df['T_res'] == 'Week'].copy()
    # OpenDengue calendar_start_date = Sunday.  Shift to Monday (ISO).
    weekly['date'] = pd.to_datetime(weekly['calendar_start_date']) + pd.Timedelta(days=1)
    weekly = drop_district_rows_under_region_total(weekly)
    weekly = weekly.sort_values(['ISO_A0', 'adm_1_name', 'date'])
    print(f"  {len(weekly):,} weekly records from {weekly['ISO_A0'].nunique()} countries")
    return weekly


def drop_district_rows_under_region_total(weekly: pd.DataFrame) -> pd.DataFrame:
    """In a week where a region reports its own total (S_res == 'Admin1'), drop that region's
    district rows (S_res == 'Admin2', same adm_1_name and date).

    Callers sum every row of a region per week; the district rows are already inside the region's
    own total, so keeping both counts those cases twice (e.g. PER/PIURA 2007-2013). Weeks with only
    district rows, or only the region's own row, are unchanged.
    """
    keys = ['ISO_A0', 'adm_1_name', 'date']
    a1 = weekly.loc[weekly['S_res'] == 'Admin1', keys].drop_duplicates()
    a1['_has_admin1'] = True
    w = weekly.merge(a1, on=keys, how='left')
    drop = (w['S_res'] == 'Admin2') & w['_has_admin1'].fillna(False).astype(bool)
    print(f"  dropped {int(drop.sum()):,} district rows in weeks where their region reports its own total")
    return w.loc[~drop].drop(columns='_has_admin1').reset_index(drop=True)


def extract_windows(weekly: pd.DataFrame, min_weeks: int = 52,
                    min_total_cases: int = 100, max_gap_weeks: int = 2,
                    stride: int = 4, epi_year_mode: bool = True):
    """Extract windows from contiguous segments.

    When ``epi_year_mode=True``, extracts one window per ISO year per
    location (weeks 1–52 or 1–53), gated on complete data for that year.
    When ``epi_year_mode=False``, slides a fixed-length window across
    each segment with ``stride``-week steps (legacy behaviour).
    """
    windows = []
    groups = weekly.groupby(['ISO_A0', 'adm_1_name'])

    for (iso, adm1), grp in groups:
        # Deduplicate: sum cases for same date
        grp = grp.groupby('date', as_index=False).agg({'dengue_total': 'sum'})
        grp = grp.sort_values('date').reset_index(drop=True)

        # Assign ISO year and ISO week
        grp['iso_year'] = grp['date'].apply(lambda d: d.isocalendar().year)
        grp['iso_week'] = grp['date'].apply(lambda d: d.isocalendar().week)

        if epi_year_mode:
            # One window per complete ISO year per location.
            # Only windows starting at ISO week 1 are kept.
            for iso_yr, yr_grp in grp.groupby('iso_year'):
                yr_grp = yr_grp.sort_values('iso_week')
                # Only windows that start at week 1
                if yr_grp['iso_week'].iloc[0] != 1:
                    continue
                # Check completeness: require all weeks 1..max_week with ≤2 gaps
                max_week = 53 if pd.Timestamp(f'{iso_yr}-12-28').isocalendar().week == 53 else 52
                weeks_present = set(yr_grp['iso_week'].values)
                expected = set(range(1, max_week + 1))
                missing = expected - weeks_present
                if len(missing) > 2:
                    continue
                # Fill missing weeks with NaN
                cases = np.full(max_week, np.nan)
                for _, row in yr_grp.iterrows():
                    wk = int(row['iso_week']) - 1  # 0-indexed
                    cases[wk] = row['dengue_total']
                # Collapse 53-week years → 52 by merging week 53 into week 52
                if max_week == 53:
                    cases[51] = np.nansum([cases[51], cases[52]])  # week 52 += week 53
                    cases = cases[:52]
                    max_week = 52
                if np.nansum(cases) < min_total_cases:
                    continue
                # Compute actual ISO week 1 start date (Monday)
                jan4 = pd.Timestamp(f'{iso_yr}-01-04')
                iso_w1_start = jan4 - pd.Timedelta(days=jan4.dayofweek)
                windows.append({
                    'iso': iso, 'admin1': adm1,
                    'year': int(iso_yr),
                    'start_date': iso_w1_start,
                    'end_date': iso_w1_start + pd.Timedelta(weeks=max_week - 1),
                    'cases': cases,
                })
        else:
            # Legacy: slide fixed window
            if len(grp) < min_weeks:
                continue
            date_diffs = grp['date'].diff().dt.days
            break_idx = [0] + list(np.where(date_diffs > max_gap_weeks * 7)[0]) + [len(grp)]
            for seg_idx in range(len(break_idx) - 1):
                seg = grp.iloc[break_idx[seg_idx]:break_idx[seg_idx + 1]]
                if len(seg) < min_weeks:
                    continue
                for start in range(0, len(seg) - min_weeks + 1, stride):
                    win = seg.iloc[start:start + min_weeks]
                    cases = win['dengue_total'].values.astype(np.float64)
                    if np.nansum(cases) >= min_total_cases and np.sum(np.isnan(cases)) <= 4:
                        windows.append({
                            'iso': iso, 'admin1': adm1,
                            'year': int(win['date'].iloc[0].year),
                            'start_date': win['date'].iloc[0],
                            'end_date': win['date'].iloc[-1],
                            'cases': cases,
                        })
    return windows


def normalize_windows(windows: list, prior_count: float = 4.0):
    """Normalize using running-CV with per-location, per-year causal priors.

    Handles variable-length windows.  Each window's prior is the median of
    its own location's per-window mean case count, computed ONLY from years
    strictly before that window's own year (an expanding window, walked
    chronologically) -- no future-year data ever contributes to a target
    year's prior, matching the "deployable, prefix-observable only" design
    criterion this normalization is supposed to satisfy (a single per-location
    constant computed once from
    ALL years, so any non-latest target year leaked later years' data into
    its own prior).

    A location's earliest available year has no prior years to draw from and
    is therefore dropped from the returned list -- it is not a usable
    calibration/eval target, only a seed for its location's later years'
    priors. A location with only one window total ends up with zero usable
    windows after this filtering, since its only year is also its earliest.
    """
    by_loc = {}
    for w in windows:
        by_loc.setdefault((w['iso'], w['admin1']), []).append(w)

    usable = []
    for loc_windows in by_loc.values():
        loc_windows.sort(key=lambda w: w['year'])
        past_means = []
        for w in loc_windows:
            if not past_means:
                # Earliest year for this location: no prior years exist yet,
                # so it can't be normalized causally. Kept out of the usable
                # set, but its own mean still seeds later years' priors below.
                past_means.append(np.nanmean(w['cases']))
                continue

            prior_val = max(np.median(past_means), 1.0)
            cases = w['cases']
            T = len(cases)
            cumsum = np.cumsum(np.where(np.isnan(cases), 0.0, cases))
            obs_count = np.arange(1, T + 1)
            running_mean = (prior_count * prior_val + cumsum) / (prior_count + obs_count)
            with np.errstate(divide='ignore', invalid='ignore'):
                norm_inc = cases / np.maximum(running_mean, 0.01)
            norm_inc = np.where(np.isnan(norm_inc) | np.isinf(norm_inc), 1.0, norm_inc)
            w['norm_inc'] = norm_inc
            w['prior_val'] = float(prior_val)
            usable.append(w)

            past_means.append(np.nanmean(cases))
    return usable


def save_dataset(windows: list, out_dir: str, prefix: str = ""):
    """Save extracted windows as compressed numpy file + metadata CSV.

    Handles variable-length windows via object arrays.
    """
    if not windows:
        return

    tag = f"_{prefix}" if prefix else ""
    os.makedirs(out_dir, exist_ok=True)

    cases_arr = np.array([w['cases'] for w in windows], dtype=object)
    norm_arr = np.array([w.get('norm_inc', w['cases']) for w in windows], dtype=object)
    prior_means = np.array([w.get('prior_val', 1.0) for w in windows])

    np.savez_compressed(
        f"{out_dir}/trajectories{tag}.npz",
        cases=cases_arr, norm_inc=norm_arr, prior_means=prior_means,
    )

    meta = pd.DataFrame([{
        'iso': w['iso'], 'admin1': w['admin1'],
        'start_date': w['start_date'], 'end_date': w['end_date'],
        'iso_year': int(w['start_date'].isocalendar().year),
        'iso_week': int(w['start_date'].isocalendar().week),
        'n_weeks': len(w['cases']),
        'total_cases': np.nansum(w['cases']),
        'peak_week': int(np.nanargmax(w['cases'])),
        'peak_cases': float(np.nanmax(w['cases'])),
        'prior_val': w.get('prior_val', 1.0),
    } for w in windows])
    meta.to_csv(f"{out_dir}/metadata{tag}.csv", index=False)

    lengths = [len(w['cases']) for w in windows]
    print(f"  {prefix:>8s}: {len(windows)} trajectories  "
          f"(lengths: {min(lengths)}–{max(lengths)} weeks)")
    print(f"\nCountry breakdown:")
    for iso, count in meta['iso'].value_counts().head(15).items():
        print(f"  {iso}: {count}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Extract OpenDengue weekly trajectories")
    ap.add_argument("--min-weeks", type=int, default=48)
    ap.add_argument("--min-cases", type=int, default=100)
    ap.add_argument("--out-dir", type=str, default="data/opendengue")
    ap.add_argument("--stride", type=int, default=0,
                    help="Stride for fixed-window mode (0 = epi-year mode)")
    args = ap.parse_args()

    print("=== OpenDengue Trajectory Extraction ===\n")
    download_if_needed()
    
    print("\nLoading weekly data...")
    weekly = load_weekly_data()

    mode = "epi-year" if args.stride == 0 else f"fixed-{args.min_weeks}w stride={args.stride}"
    print(f"\nExtracting {args.min_weeks}-week windows ({mode}, min {args.min_cases} cases)...")
    windows = extract_windows(weekly, min_weeks=args.min_weeks, 
                              min_total_cases=args.min_cases, stride=args.stride,
                              epi_year_mode=(args.stride == 0))

    print(f"\nFound {len(windows)} windows from {len(set(w['iso'] for w in windows))} countries")

    print("\nNormalizing (running-CV with causal, expanding-window per-year priors; "
          "each location's earliest year is dropped as a usable target -- it only seeds later years' priors)...")
    n_before = len(windows)
    windows = normalize_windows(windows)
    n_dropped = n_before - len(windows)
    print(f"  {len(windows)} usable windows ({n_dropped} earliest-year-per-location windows dropped)")

    save_dataset(windows, args.out_dir, prefix="")  # trajectories.npz = full set
