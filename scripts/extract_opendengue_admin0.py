"""Extract weekly national (Admin0) dengue time series from OpenDengue temporal extract.

Companion to extract_opendengue.py: same epi-year windowing, completeness
gates, and running-CV normalization, but grouped by country only (ISO_A0),
using OpenDengue's own Admin0-resolution rows (S_res == 'Admin0') rather
than summing Admin1/Admin2 rows -- OpenDengue publishes each spatial
resolution as an independent parallel accounting, not an additive
hierarchy, so summing sub-national rows would double-count.

Reuses extract_opendengue.py's download_if_needed / normalize_windows /
save_dataset; only the weekly-load and windowing steps differ (grouped by
ISO_A0 alone, no admin1 dimension).

Usage (run from the repository root, as a module so src/ stays importable):
    python -m scripts.extract_opendengue_admin0 --min-cases 100 --out-dir data/opendengue
"""

import zipfile
import numpy as np
import pandas as pd

from scripts.extract_opendengue import CACHE_PATH, download_if_needed, normalize_windows, save_dataset


def load_weekly_admin0_data():
    """Load weekly, Admin0 (national)-resolution dengue rows.

    OpenDengue weeks are Sunday-start (WHO convention); shifted +1 day to
    Monday-start (ISO 8601), matching extract_opendengue.py.
    """
    with zipfile.ZipFile(CACHE_PATH) as z:
        csv_name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)

    weekly = df[(df['T_res'] == 'Week') & (df['S_res'] == 'Admin0')].copy()
    weekly['date'] = pd.to_datetime(weekly['calendar_start_date']) + pd.Timedelta(days=1)
    weekly = weekly.sort_values(['ISO_A0', 'date'])
    print(f"  {len(weekly):,} weekly Admin0 records from {weekly['ISO_A0'].nunique()} countries")
    return weekly


def extract_windows_admin0(weekly: pd.DataFrame, min_total_cases: int = 100):
    """One epi-year window per country per ISO year.

    Same gates as extract_opendengue.extract_windows's epi_year_mode:
    window must start at ISO week 1, allow <=2 missing weeks, and a
    53rd-week year collapses week 53 into week 52.
    """
    windows = []
    groups = weekly.groupby('ISO_A0')

    for iso, grp in groups:
        grp = grp.groupby('date', as_index=False).agg({'dengue_total': 'sum'})
        grp = grp.sort_values('date').reset_index(drop=True)
        grp['iso_year'] = grp['date'].apply(lambda d: d.isocalendar().year)
        grp['iso_week'] = grp['date'].apply(lambda d: d.isocalendar().week)

        for iso_yr, yr_grp in grp.groupby('iso_year'):
            yr_grp = yr_grp.sort_values('iso_week')
            if yr_grp['iso_week'].iloc[0] != 1:
                continue
            max_week = 53 if pd.Timestamp(f'{iso_yr}-12-28').isocalendar().week == 53 else 52
            weeks_present = set(yr_grp['iso_week'].values)
            expected = set(range(1, max_week + 1))
            missing = expected - weeks_present
            if len(missing) > 2:
                continue
            cases = np.full(max_week, np.nan)
            for _, row in yr_grp.iterrows():
                wk = int(row['iso_week']) - 1
                cases[wk] = row['dengue_total']
            if max_week == 53:
                cases[51] = np.nansum([cases[51], cases[52]])
                cases = cases[:52]
                max_week = 52
            if np.nansum(cases) < min_total_cases:
                continue
            jan4 = pd.Timestamp(f'{iso_yr}-01-04')
            iso_w1_start = jan4 - pd.Timedelta(days=jan4.dayofweek)
            windows.append({
                'iso': iso, 'admin1': 'NATIONAL',
                'year': int(iso_yr),
                'start_date': iso_w1_start,
                'end_date': iso_w1_start + pd.Timedelta(weeks=max_week - 1),
                'cases': cases,
            })
    return windows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Extract OpenDengue weekly national (Admin0) trajectories")
    ap.add_argument("--min-cases", type=int, default=100)
    ap.add_argument("--out-dir", type=str, default="data/opendengue")
    args = ap.parse_args()

    print("=== OpenDengue Admin0 (National) Trajectory Extraction ===\n")
    download_if_needed()

    print("\nLoading weekly Admin0 data...")
    weekly = load_weekly_admin0_data()

    print(f"\nExtracting epi-year windows (min {args.min_cases} cases)...")
    windows = extract_windows_admin0(weekly, min_total_cases=args.min_cases)

    print(f"\nFound {len(windows)} windows from {len(set(w['iso'] for w in windows))} countries")

    print("\nNormalizing (running-CV with causal, expanding-window per-year priors; "
          "each country's earliest year is dropped as a usable target -- it only seeds later years' priors)...")
    n_before = len(windows)
    windows = normalize_windows(windows)
    n_dropped = n_before - len(windows)
    print(f"  {len(windows)} usable windows ({n_dropped} earliest-year-per-country windows dropped)")

    save_dataset(windows, args.out_dir, prefix="admin0")
