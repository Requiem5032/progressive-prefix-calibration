"""Geocode OpenDengue admin0 (national) locations using geoBoundaries ADM0 polygons.

Companion to geocode_opendengue_admin1.py, simplified for the national
case: there is exactly one boundary per country (no fuzzy name matching
needed -- ISO3 already uniquely identifies the geoBoundaries feature), so
this just fetches each country's ADM0 polygon and takes its area-weighted
centroid. Reuses geocode_opendengue_admin1.py's centroid math directly
rather than reimplementing it.

Output schema matches admin1_geocoding.csv exactly (iso, admin1,
matched_name, latitude, longitude, score, second_match_name, second_score,
flag), plus a "source" column, so extract_opendengue_weather.py works
against it unmodified -- admin1 is always "NATIONAL", score is always 1.0.

Hybrid override: an area-weighted ADM0 polygon centroid falls in open
water for archipelagic/dispersed countries (verified by a
point-in-polygon check: 10/55 countries, two severely -- Malaysia ~201km
offshore in the South China Sea between Peninsular Malaysia and Borneo,
Wallis & Futuna ~100km between its two island groups). Cross-checked
Open-Meteo's own geocoder (GeoNames' single curated "PCLI" reference point
per country, not a capital city or a centroid) as an alternative: it lands
on-territory for MYS/PHL/VNM/WLF, but is NOT used as the default for every
country -- for short/ambiguous names it can return the wrong country
entirely (queries for "Bonaire"/"Grenada"/"Saint Barthelemy" matched
places in Georgia/Mississippi/France, thousands of km off). So this
overrides only the four verified-safe cases; geoBoundaries centroid stays
the default everywhere else, since it is never catastrophically
wrong-country, just imprecise for archipelagos.

Usage (run from the repository root, as a module so src/ stays importable):
    python -m scripts.geocode_opendengue_admin0 --out data/opendengue/admin0_geocoding.csv
"""

import argparse
import json
import os
import urllib.request

import pandas as pd

from scripts.geocode_opendengue_admin1 import geometry_centroid

GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/{iso}/ADM0/"
CACHE_DIR = "data/opendengue/geoboundaries_cache"

# (latitude, longitude) from Open-Meteo's geocoder, verified on-territory
# two ways: point-in-polygon against the cached ADM0 boundary, AND a
# non-zero resolved elevation from the archive API itself (0.0m
# consistently means the model snapped to an ocean grid cell) -- see
# module docstring. Most entries are the bare-country-name query's GeoNames
# PCLI point; CYM and PYF needed a *specific place* query instead (the
# bare-country query for both still landed offshore/at 0.0m elevation --
# CYM "Cayman Islands" -> ~47km off; PYF "French Polynesia" -> ~108km off,
# unsurprising for a 100+-island nation spread across an area the size of
# Europe). Querying a named place within each country instead worked:
# "Grand Cayman" (the island itself, 3.0m elevation) and "Papeete" (the
# capital, on Tahiti -- 0.0m at the coast but independently confirmed
# on-land by the polygon check, unlike the earlier open-ocean misses).
GEONAMES_OVERRIDE = {
    "MYS": (2.50000, 112.50000),
    "PHL": (13.40882, 122.56155),
    "VNM": (16.16667, 107.83333),
    "WLF": (-13.30000, -176.20000),
    "ATG": (17.05000, -61.80000),
    "BHS": (25.04082, -77.37122),
    "GLP": (16.25000, -61.58333),
    "KNA": (17.33333, -62.75000),
    "CYM": (19.32281, -81.24870),   # "Grand Cayman" (island), not "Cayman Islands"
    "PYF": (-17.53470, -149.56844),  # "Papeete" (capital, Tahiti), not "French Polynesia"
}


def fetch_adm0_centroid(iso: str) -> tuple:
    """Return (name, lon, lat) for a country's ADM0 boundary (cached)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = f"{CACHE_DIR}/{iso}_ADM0.geojson"

    if not os.path.exists(cache_path):
        meta_url = GEOBOUNDARIES_API.format(iso=iso)
        with urllib.request.urlopen(meta_url) as resp:
            meta = json.load(resp)
        gj_url = meta["simplifiedGeometryGeoJSON"]
        print(f"  downloading {iso} ADM0 boundary from geoBoundaries...")
        urllib.request.urlretrieve(gj_url, cache_path)
    else:
        print(f"  using cached {cache_path}")

    with open(cache_path) as f:
        geojson = json.load(f)

    feat = geojson["features"][0]
    name = feat["properties"]["shapeName"]
    lon, lat = geometry_centroid(feat["geometry"])
    return name, lon, lat


def geocode_countries(isos: list) -> pd.DataFrame:
    rows = []
    for iso in sorted(isos):
        print(f"{iso}:")
        if iso in GEONAMES_OVERRIDE:
            lat, lon = GEONAMES_OVERRIDE[iso]
            print(f"  using verified on-land GeoNames PCLI override ({lat}, {lon})")
            rows.append({
                "iso": iso, "admin1": "NATIONAL",
                "matched_name": "GeoNames PCLI (Open-Meteo geocoder)", "latitude": lat, "longitude": lon,
                "score": 1.0, "second_match_name": None, "second_score": 0.0,
                "flag": "OK", "source": "geonames_pcli_override",
            })
            continue
        try:
            name, lon, lat = fetch_adm0_centroid(iso)
            rows.append({
                "iso": iso, "admin1": "NATIONAL",
                "matched_name": name, "latitude": lat, "longitude": lon,
                "score": 1.0, "second_match_name": None, "second_score": 0.0,
                "flag": "OK", "source": "geoboundaries_adm0_centroid",
            })
        except Exception as e:
            print(f"  FAILED to fetch boundary for {iso}: {e}")
            rows.append({
                "iso": iso, "admin1": "NATIONAL",
                "matched_name": None, "latitude": None, "longitude": None,
                "score": 0.0, "second_match_name": None, "second_score": 0.0,
                "flag": "NO_BOUNDARY_DATA", "source": None,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Geocode OpenDengue admin0 (national) locations via geoBoundaries")
    ap.add_argument("--metadata", type=str, default="data/opendengue/metadata_admin0.csv")
    ap.add_argument("--out", type=str, default="data/opendengue/admin0_geocoding.csv")
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    isos = meta["iso"].unique().tolist()
    print(f"Geocoding {len(isos)} countries...\n")

    result = geocode_countries(isos)
    result.to_csv(args.out, index=False)

    n_review = (result["flag"] != "OK").sum()
    print(f"\nWrote {len(result)} rows to {args.out}")
    print(f"{n_review} rows flagged for manual review ({n_review/len(result)*100:.0f}%):")
    if n_review:
        print(result[result["flag"] != "OK"][["iso", "flag"]].to_string(index=False))
