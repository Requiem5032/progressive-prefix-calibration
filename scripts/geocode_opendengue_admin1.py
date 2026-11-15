"""Geocode OpenDengue admin1 locations using geoBoundaries ADM1 polygons.

For each (iso, admin1) pair in data/opendengue/metadata.csv, downloads the
country's ADM1 boundary set from geoBoundaries (github-hosted, no auth) and
matches the OpenDengue admin1 name to a boundary via fuzzy string matching
on normalized names. Centroid is the area-weighted centroid of the matched
polygon (or of all sub-polygons for a MultiPolygon), not a simple vertex
average.

This produces a lookup table for MANUAL REVIEW before any weather data is
pulled -- fuzzy name matching against admin1 names in ALL-CAPS OpenDengue
strings (which include known typos, e.g. "BLIVAR" for "BOLIVAR") is not
guaranteed to be correct, especially for special districts / cities that
are not first-order divisions in the source boundary set (e.g. Colombia's
BARRANQUILLA, CARTAGENA).

Usage (run from the repository root, as a module so src/ stays importable):
    python -m scripts.geocode_opendengue_admin1 --out data/opendengue/admin1_geocoding.csv
"""

import argparse
import difflib
import json
import os
import re
import unicodedata
import urllib.request

import pandas as pd

GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/{iso}/ADM1/"
CACHE_DIR = "data/opendengue/geoboundaries_cache"

# Suffixes/prefixes commonly appended to admin1 names in one source but not
# the other (e.g. geoBoundaries "Provincia de Coclé" vs OpenDengue "COCLE").
STRIP_SUFFIXES = [
    " DEPARTMENT", " DEPARTAMENTO", " STATE", " PROVINCE", " REGION",
    " DISTRICT", " D.C.", " DC",
]
STRIP_PREFIXES = [
    "PROVINCIA DE ", "PROVINCE OF ", "DEPARTAMENTO DE ", "DEPARTMENT OF ",
    "ESTADO DE ", "COMARCA ",
]


def normalize(name: str) -> str:
    """Uppercase, strip diacritics, parentheticals, and admin-level pre/suffixes."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"\s*\([^)]*\)", "", name)  # drop "(Departamento)" etc.
    name = name.upper().strip()
    for pre in STRIP_PREFIXES:
        if name.startswith(pre):
            name = name[len(pre):].strip()
    for suf in STRIP_SUFFIXES:
        if name.endswith(suf):
            name = name[: -len(suf)].strip()
    return name


def match_score(target: str, candidate: str) -> float:
    """Similarity score with a containment boost.

    Official admin names often extend a shorter colloquial name (e.g.
    OpenDengue "COAHUILA" vs geoBoundaries "COAHUILA DE ZARAGOZA", or
    "GUAJIRA" vs "LA GUAJIRA"). Plain SequenceMatcher penalizes these
    length mismatches heavily, so treat a whole-word match in either
    direction as a strong match.
    """
    ratio = difflib.SequenceMatcher(None, target, candidate).ratio()
    if re.search(rf"\b{re.escape(target)}\b", candidate) or \
       re.search(rf"\b{re.escape(candidate)}\b", target):
        ratio = max(ratio, 0.95)
    return ratio


def polygon_centroid(coords: list) -> tuple:
    """Area-weighted centroid of a single polygon ring (exterior only).

    Shoelace-formula centroid. coords: list of [lon, lat] pairs, first ring
    (holes ignored -- negligible effect on a country-scale centroid).
    """
    x = [c[0] for c in coords]
    y = [c[1] for c in coords]
    n = len(coords)
    a_sum, cx_sum, cy_sum = 0.0, 0.0, 0.0
    for i in range(n - 1):
        cross = x[i] * y[i + 1] - x[i + 1] * y[i]
        a_sum += cross
        cx_sum += (x[i] + x[i + 1]) * cross
        cy_sum += (y[i] + y[i + 1]) * cross
    a = a_sum / 2.0
    if abs(a) < 1e-12:
        return sum(x) / n, sum(y) / n
    return cx_sum / (6 * a), cy_sum / (6 * a)


def geometry_centroid(geometry: dict) -> tuple:
    """Area-weighted centroid across a Polygon or MultiPolygon's exterior rings.

    Returns (lon, lat).
    """
    if geometry["type"] == "Polygon":
        rings = [geometry["coordinates"][0]]
    elif geometry["type"] == "MultiPolygon":
        rings = [poly[0] for poly in geometry["coordinates"]]
    else:
        raise ValueError(f"Unsupported geometry type: {geometry['type']}")

    total_area, cx_sum, cy_sum = 0.0, 0.0, 0.0
    for ring in rings:
        x = [c[0] for c in ring]
        y = [c[1] for c in ring]
        a = sum(x[i] * y[i + 1] - x[i + 1] * y[i] for i in range(len(ring) - 1)) / 2.0
        area = abs(a)
        lon, lat = polygon_centroid(ring)
        total_area += area
        cx_sum += lon * area
        cy_sum += lat * area
    if total_area < 1e-12:
        return rings[0][0][0], rings[0][0][1]
    return cx_sum / total_area, cy_sum / total_area


def fetch_adm1_boundaries(iso: str) -> list:
    """Return [{name, lon, lat}] for a country's ADM1 boundaries (cached)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = f"{CACHE_DIR}/{iso}_ADM1.geojson"

    if not os.path.exists(cache_path):
        meta_url = GEOBOUNDARIES_API.format(iso=iso)
        with urllib.request.urlopen(meta_url) as resp:
            meta = json.load(resp)
        gj_url = meta["simplifiedGeometryGeoJSON"]
        print(f"  downloading {iso} ADM1 boundaries from geoBoundaries...")
        urllib.request.urlretrieve(gj_url, cache_path)
    else:
        print(f"  using cached {cache_path}")

    with open(cache_path) as f:
        geojson = json.load(f)

    boundaries = []
    for feat in geojson["features"]:
        name = feat["properties"]["shapeName"]
        lon, lat = geometry_centroid(feat["geometry"])
        boundaries.append({"name": name, "latitude": lat, "longitude": lon})
    return boundaries


def match_locations(iso_admin1_pairs: list, review_gap: float = 0.1,
                    review_score: float = 0.85) -> pd.DataFrame:
    rows = []
    isos = sorted(set(iso for iso, _ in iso_admin1_pairs))
    for iso in isos:
        print(f"{iso}:")
        try:
            boundaries = fetch_adm1_boundaries(iso)
        except Exception as e:
            print(f"  FAILED to fetch boundaries for {iso}: {e}")
            for iso2, admin1 in iso_admin1_pairs:
                if iso2 == iso:
                    rows.append({
                        "iso": iso, "admin1": admin1,
                        "matched_name": None, "latitude": None, "longitude": None,
                        "score": 0.0, "second_match_name": None, "second_score": 0.0,
                        "flag": "NO_BOUNDARY_DATA",
                    })
            continue

        norm_to_boundary = {normalize(b["name"]): b for b in boundaries}
        norm_names = list(norm_to_boundary.keys())

        for iso2, admin1 in iso_admin1_pairs:
            if iso2 != iso:
                continue
            target = normalize(admin1)
            scored = sorted(
                ((n, match_score(target, n)) for n in norm_names),
                key=lambda t: -t[1],
            )
            best_name, best_score = scored[0]
            second_name, second_score = scored[1] if len(scored) > 1 else (None, 0.0)
            b = norm_to_boundary[best_name]

            flag = "OK"
            if best_score < review_score:
                flag = "REVIEW_LOW_SCORE"
            elif best_score < 0.999 and best_score - second_score < review_gap:
                flag = "REVIEW_AMBIGUOUS"

            rows.append({
                "iso": iso, "admin1": admin1,
                "matched_name": b["name"], "latitude": b["latitude"], "longitude": b["longitude"],
                "score": round(best_score, 3),
                "second_match_name": norm_to_boundary[second_name]["name"] if second_name else None,
                "second_score": round(second_score, 3),
                "flag": flag,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Geocode OpenDengue admin1 locations via geoBoundaries")
    ap.add_argument("--metadata", type=str, default="data/opendengue/metadata.csv")
    ap.add_argument("--out", type=str, default="data/opendengue/admin1_geocoding.csv")
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    pairs = list(meta[["iso", "admin1"]].drop_duplicates().itertuples(index=False, name=None))
    print(f"Geocoding {len(pairs)} (iso, admin1) locations across {meta['iso'].nunique()} countries...\n")

    result = match_locations(pairs)
    result.to_csv(args.out, index=False)

    n_review = (result["flag"] != "OK").sum()
    print(f"\nWrote {len(result)} rows to {args.out}")
    print(f"{n_review} rows flagged for manual review ({n_review/len(result)*100:.0f}%):")
    print(result[result["flag"] != "OK"][["iso", "admin1", "matched_name", "score", "second_match_name", "second_score", "flag"]].to_string(index=False))
