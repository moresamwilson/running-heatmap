"""
Personal Running Heatmaps
=========================
Generates raster heatmaps of your runs on a dark basemap.

Layers:
  Frequency (linear)  — Orange  — How often you've run each path
  Frequency (log)     — Orange  — Same on log scale (better for lots of activities)
  Pace (average)      — Blue    — Average pace; brighter = faster
  Heart rate (avg)    — Red     — Average HR; brighter = higher HR
  Gradient (absolute) — White   — Steepness; brighter = steeper
  Gradient (change)   — Green/Purple diverging — Direction; green = descending

Usage:
  1. Place your Strava export folder next to this script and update ACTIVITIES_DIR.
  2. Set DATE_FROM / DATE_TO for the period you want.
  3. Run:  python heatmap.py
  4. Open: outputs/heatmap.html
"""

# ---------------------------------------------------------------------------
# CONFIG — edit these
# ---------------------------------------------------------------------------

ACTIVITIES_DIR  = "export_123101844"
ACTIVITY_TYPES  = ["Run"]          # e.g. ["Run", "Ride", "Hike", "Walk"]

DATE_FROM = "2026-01-01"           # inclusive; None = no lower limit
DATE_TO   = None                   # inclusive; None = today

HOME_LAT  = None                   # None = auto-detect from most common start location
HOME_LON  = None
RADIUS_KM = 15.0

GPS_SPREAD_MIN_M     = 200         # activities with smaller spread treated as treadmill

GPS_JUMP_MAX_M       = 300         # drop activities with a GPS gap larger than this (metres); None = disabled

METERS_PER_PIXEL     = 3
PADDING_M            = 500
TRACK_CLIP_RADIUS_KM = 12.0        # None = use raw GPS extents

BLUR_SIGMA_PX = 10
MAP_OPACITY   = 0.85

SPEED_MIN_MS   = None              # m/s; None = auto
SPEED_MAX_MS   = None
HR_MIN_BPM     = None              # bpm; None = auto
HR_MAX_BPM     = None
AUTO_RANGE_PCT = 5                 # percentile clipping for auto range

# ---------------------------------------------------------------------------
# OUTPUT PATHS
# ---------------------------------------------------------------------------

from pathlib import Path

ACTIVITIES_CSV = f"{ACTIVITIES_DIR}/activities.csv"
TRACK_CACHE    = "cache/track_cache.json"
OUTPUT_HTML    = "outputs/heatmap.html"

# Validate inputs before doing any work
_errors = []
if not Path(ACTIVITIES_DIR).is_dir():
    _errors.append(f"  Activities folder not found: '{ACTIVITIES_DIR}'/")
elif not Path(ACTIVITIES_CSV).is_file():
    _errors.append(f"  activities.csv not found inside '{ACTIVITIES_DIR}'/")
if _errors:
    print("ERROR — cannot start:")
    for e in _errors:
        print(e)
    print("\nCheck that ACTIVITIES_DIR points to your Strava export folder")
    print("and that it contains activities.csv.")
    raise SystemExit(1)

Path("cache").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

print(f"Source:  {ACTIVITIES_DIR}/")
print(f"Types:   {', '.join(ACTIVITY_TYPES)}")
print(f"Output:  {OUTPUT_HTML}")

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import math, gzip, json, os, warnings, base64
from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd
import fitparse
import folium
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
from PIL import Image
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")
print("Imports OK")

# ---------------------------------------------------------------------------
# STEP 1 — Filter activities
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


def get_gps_start(filepath):
    """Return (start_lat, start_lon, spread_m) from a .fit.gz, or (None, None, None)."""
    lats, lons = [], []
    try:
        with gzip.open(filepath, "rb") as f:
            for msg in fitparse.FitFile(f).get_messages("record"):
                d = {x.name: x.value for x in msg}
                if d.get("position_lat") is not None and d.get("position_long") is not None:
                    lats.append(d["position_lat"]  * (180 / 2**31))
                    lons.append(d["position_long"] * (180 / 2**31))
    except Exception:
        pass
    if not lats:
        return None, None, None
    mid_lat  = (min(lats) + max(lats)) / 2
    spread_m = max(
        (max(lats) - min(lats)) * 111_000,
        (max(lons) - min(lons)) * 111_000 * math.cos(math.radians(mid_lat)),
    )
    return lats[0], lons[0], spread_m


def detect_home(runs_with_gps):
    """
    Find the most common run-start location as a proxy for home.
    Bins starting points to a ~1 km grid, finds the densest cell,
    then returns the mean of actual coordinates in that cell.
    """
    cell_lats, cell_lons = {}, {}
    for lat, lon in zip(runs_with_gps["start_lat"], runs_with_gps["start_lon"]):
        cell = (round(lat, 2), round(lon, 2))
        cell_lats.setdefault(cell, []).append(lat)
        cell_lons.setdefault(cell, []).append(lon)
    best_cell = max(cell_lats, key=lambda c: len(cell_lats[c]))
    home_lat  = sum(cell_lats[best_cell]) / len(cell_lats[best_cell])
    home_lon  = sum(cell_lons[best_cell]) / len(cell_lons[best_cell])
    return home_lat, home_lon, len(cell_lats[best_cell])


# Load and date-filter
df = pd.read_csv(ACTIVITIES_CSV)
df["Activity Date"] = pd.to_datetime(df["Activity Date"], format="mixed", dayfirst=True)
runs = df[df["Activity Type"].isin(ACTIVITY_TYPES)].copy()
print(f"Total matching activities in export: {len(runs)}")

date_from = pd.Timestamp(DATE_FROM) if DATE_FROM else pd.Timestamp.min
date_to   = pd.Timestamp(DATE_TO)   if DATE_TO   else pd.Timestamp(date.today())
runs = runs[runs["Activity Date"].between(date_from, date_to)].copy()
print(f"After date filter ({date_from.date()} – {date_to.date()}): {len(runs)}")

# Parse GPS start points (cached per export)
gps_cache_path = Path(ACTIVITIES_DIR) / "_gps_cache.json"
gps_cache = json.loads(gps_cache_path.read_text()) if gps_cache_path.exists() else {}

rows = []
for _, row in runs.iterrows():
    fn = str(row["Filename"])
    if fn in gps_cache:
        lat, lon, spread = gps_cache[fn]
    else:
        lat, lon, spread = get_gps_start(Path(ACTIVITIES_DIR) / fn)
        gps_cache[fn] = [lat, lon, spread]
    rows.append({**row, "start_lat": lat, "start_lon": lon, "gps_spread_m": spread})

gps_cache_path.write_text(json.dumps(gps_cache))

runs = pd.DataFrame(rows)
runs = runs[runs["start_lat"].notna() & (runs["gps_spread_m"] >= GPS_SPREAD_MIN_M)].copy()
print(f"After removing no-GPS / indoor: {len(runs)}")

# Auto-detect or use manual home location
if HOME_LAT is None or HOME_LON is None:
    home_lat, home_lon, n_home_starts = detect_home(runs)
    print(f"Auto-detected home: {home_lat:.4f}, {home_lon:.4f}  "
          f"({n_home_starts} of {len(runs)} activities started there)")
else:
    home_lat, home_lon = HOME_LAT, HOME_LON
    print(f"Using manual home: {home_lat}, {home_lon}")

# Filter by home radius
runs["dist_from_home_km"] = runs.apply(
    lambda r: haversine_km(home_lat, home_lon, r["start_lat"], r["start_lon"]), axis=1
)
runs = runs[runs["dist_from_home_km"] <= RADIUS_KM].copy()
print(f"After home-radius filter (≤{RADIUS_KM} km): {len(runs)} activities")

print(runs[["Activity Date", "Activity Type", "Activity Name", "Distance",
            "start_lat", "start_lon", "dist_from_home_km", "Filename"]].to_string())

# ---------------------------------------------------------------------------
# STEP 2 — Parse GPS tracks with speed and heart rate
# ---------------------------------------------------------------------------

def load_fit_track_full(filepath):
    """
    Parse a .fit.gz and return a list of [lat, lon, speed_ms, hr_bpm, alt_m] per GPS point.
    speed_ms, hr_bpm, and alt_m are None where the sensor had no reading.
    """
    points = []
    try:
        with gzip.open(filepath, "rb") as f:
            for msg in fitparse.FitFile(f).get_messages("record"):
                d = {x.name: x.value for x in msg}
                if d.get("position_lat") is None or d.get("position_long") is None:
                    continue
                lat   = d["position_lat"]  * (180 / 2**31)
                lon   = d["position_long"] * (180 / 2**31)
                speed = d.get("enhanced_speed")   if d.get("enhanced_speed")   is not None else d.get("speed")
                hr    = d.get("heart_rate")
                alt   = d.get("enhanced_altitude") if d.get("enhanced_altitude") is not None else d.get("altitude")
                points.append([lat, lon, speed, hr, alt])
    except Exception as e:
        print(f"  Warning {filepath}: {e}")
    return points


track_cache_path = Path(TRACK_CACHE)
track_cache = json.loads(track_cache_path.read_text()) if track_cache_path.exists() else {}

# Invalidate cache entries missing the altitude field (old 4-field format)
stale = [k for k, v in track_cache.items() if v and len(v[0]) < 5]
if stale:
    print(f"  Clearing {len(stale)} stale cache entries (missing altitude field)")
    for k in stale:
        del track_cache[k]

tracks = []   # list of (label, [[lat, lon, speed, hr, alt], ...])
for _, row in runs.iterrows():
    fn  = str(row["Filename"])
    fp  = Path(ACTIVITIES_DIR) / fn
    lbl = f"{row['Activity Date'].date()} {row['Activity Name']}"

    if fn in track_cache:
        pts = track_cache[fn]
    else:
        print(f"  Parsing {fn} …")
        pts = load_fit_track_full(fp)
        track_cache[fn] = pts

    if pts:
        tracks.append((lbl, pts))

track_cache_path.write_text(json.dumps(track_cache))

total_pts  = sum(len(t) for _, t in tracks)
all_speeds = [p[2] for _, pts in tracks for p in pts if p[2] is not None]
all_hrs    = [p[3] for _, pts in tracks for p in pts if p[3] is not None]
all_alts   = [p[4] for _, pts in tracks for p in pts if p[4] is not None]

print(f"\nLoaded {len(tracks)} tracks, {total_pts:,} GPS points")
if all_speeds:
    print(f"Speed:  {np.percentile(all_speeds, 5):.2f}–{np.percentile(all_speeds, 95):.2f} m/s "
          f"(5th–95th pct)  median {np.median(all_speeds):.2f} m/s")
else:
    print("Speed:  no data")
if all_hrs:
    print(f"HR:     {np.percentile(all_hrs, 5):.0f}–{np.percentile(all_hrs, 95):.0f} bpm "
          f"(5th–95th pct)  median {np.median(all_hrs):.0f} bpm")
else:
    print("HR:     no data")
if all_alts:
    print(f"Alt:    {min(all_alts):.0f}–{max(all_alts):.0f} m  "
          f"({sum(1 for p in [p for _,pts in tracks for p in pts] if p[4] is not None):,} points with altitude)")
else:
    print("Alt:    no data")

# GPS jump filter — drop any activity that has a consecutive point gap larger than
# GPS_JUMP_MAX_M. Uses the flat-earth approximation (fine at sub-km distances).
if GPS_JUMP_MAX_M is not None:
    R_M = 6_371_000
    def max_jump_m(pts):
        worst = 0.0
        for i in range(len(pts) - 1):
            lat1, lon1 = math.radians(pts[i][0]),   math.radians(pts[i][1])
            lat2, lon2 = math.radians(pts[i+1][0]), math.radians(pts[i+1][1])
            dlat, dlon = lat2 - lat1, lon2 - lon1
            mlat = (lat1 + lat2) / 2
            d = R_M * math.sqrt(dlat**2 + (math.cos(mlat) * dlon)**2)
            if d > worst:
                worst = d
        return worst

    before = len(tracks)
    rejected = []
    filtered = []
    for label, pts in tracks:
        jump = max_jump_m(pts)
        if jump > GPS_JUMP_MAX_M:
            rejected.append((label, jump))
        else:
            filtered.append((label, pts))
    tracks = filtered

    if rejected:
        print(f"\nGPS jump filter (>{GPS_JUMP_MAX_M} m): dropped {len(rejected)} of {before} activities:")
        for label, jump in rejected:
            print(f"  {label}  — max gap {jump:.0f} m")
    else:
        print(f"\nGPS jump filter (>{GPS_JUMP_MAX_M} m): all {before} activities passed")
else:
    print("\nGPS jump filter: disabled")

# ---------------------------------------------------------------------------
# STEP 3 — Rasterise: paint value grids in one pass
# ---------------------------------------------------------------------------

if not tracks:
    raise ValueError("No tracks loaded — check ACTIVITIES_DIR, ACTIVITY_TYPES, and date filters.")

to_wm   = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
from_wm = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

utm_zone = int((home_lon + 180) / 6) + 1
utm_base = 32700 if home_lat < 0 else 32600
utm_crs  = f"EPSG:{utm_base + utm_zone}"
to_utm   = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
print(f"Rasterising in EPSG:3857; clip check via {utm_crs}")

_home_x_utm, _home_y_utm = to_utm.transform(home_lon, home_lat)
_clip_m = TRACK_CLIP_RADIUS_KM * 1000 if TRACK_CLIP_RADIUS_KM is not None else None

# Grid bounds
if _clip_m is not None:
    clipped_wm_xs, clipped_wm_ys = [], []
    for _, pts in tracks:
        lats_a = np.array([p[0] for p in pts])
        lons_a = np.array([p[1] for p in pts])
        xs_utm, ys_utm = to_utm.transform(lons_a, lats_a)
        mask = ((xs_utm - _home_x_utm)**2 + (ys_utm - _home_y_utm)**2) <= _clip_m**2
        if mask.any():
            xs_wm_c, ys_wm_c = to_wm.transform(lons_a[mask], lats_a[mask])
            clipped_wm_xs.extend(xs_wm_c.tolist())
            clipped_wm_ys.extend(ys_wm_c.tolist())
    x_min_wm = min(clipped_wm_xs) - PADDING_M
    x_max_wm = max(clipped_wm_xs) + PADDING_M
    y_min_wm = min(clipped_wm_ys) - PADDING_M
    y_max_wm = max(clipped_wm_ys) + PADDING_M
    print(f"Grid from clipped GPS extents (clip radius: {TRACK_CLIP_RADIUS_KM} km)")
else:
    all_lats = np.array([p[0] for _, pts in tracks for p in pts])
    all_lons = np.array([p[1] for _, pts in tracks for p in pts])
    xs_wm_all, ys_wm_all = to_wm.transform(all_lons, all_lats)
    x_min_wm = xs_wm_all.min() - PADDING_M
    x_max_wm = xs_wm_all.max() + PADDING_M
    y_min_wm = ys_wm_all.min() - PADDING_M
    y_max_wm = ys_wm_all.max() + PADDING_M
    print("Grid from GPS extents (no clip radius set)")

grid_w = int((x_max_wm - x_min_wm) / METERS_PER_PIXEL) + 1
grid_h = int((y_max_wm - y_min_wm) / METERS_PER_PIXEL) + 1
print(f"Grid: {grid_w} × {grid_h} px at {METERS_PER_PIXEL} Mercator-m/px")

count_grid = np.zeros((grid_h, grid_w), dtype=np.float32)
speed_sum  = np.zeros((grid_h, grid_w), dtype=np.float32)
speed_n    = np.zeros((grid_h, grid_w), dtype=np.float32)
hr_sum     = np.zeros((grid_h, grid_w), dtype=np.float32)
hr_n       = np.zeros((grid_h, grid_w), dtype=np.float32)
grad_sum   = np.zeros((grid_h, grid_w), dtype=np.float32)
grad_n     = np.zeros((grid_h, grid_w), dtype=np.float32)
elev_sum   = np.zeros((grid_h, grid_w), dtype=np.float32)
elev_n     = np.zeros((grid_h, grid_w), dtype=np.float32)


def paint_segment(x1, y1, x2, y2, speed_val, hr_val, grad_val, elev_val):
    dx, dy  = x2 - x1, y2 - y1
    n_steps = max(int(max(abs(dx), abs(dy))) + 1, 1)
    h, w    = speed_sum.shape
    for i in range(n_steps + 1):
        t  = i / n_steps
        xi = int(round(x1 + t * dx))
        yi = int(round(y1 + t * dy))
        if not (0 <= xi < w and 0 <= yi < h):
            continue
        if speed_val is not None:
            speed_sum[yi, xi] += speed_val
            speed_n[yi, xi]   += 1
        if hr_val is not None:
            hr_sum[yi, xi] += hr_val
            hr_n[yi, xi]   += 1
        if grad_val is not None:
            grad_sum[yi, xi] += grad_val
            grad_n[yi, xi]   += 1
        if elev_val is not None:
            elev_sum[yi, xi] += elev_val
            elev_n[yi, xi]   += 1


for label, pts in tracks:
    lats_a = np.array([p[0] for p in pts])
    lons_a = np.array([p[1] for p in pts])
    xs_utm, ys_utm = to_utm.transform(lons_a, lats_a)
    xs_wm,  ys_wm  = to_wm.transform(lons_a, lats_a)

    if _clip_m is not None:
        _mask = ((xs_utm - _home_x_utm)**2 + (ys_utm - _home_y_utm)**2) <= _clip_m**2
        if not _mask.any():
            continue
        pts    = [pts[i] for i in range(len(pts)) if _mask[i]]
        xs_utm = xs_utm[_mask]
        ys_utm = ys_utm[_mask]
        xs_wm  = xs_wm[_mask]
        ys_wm  = ys_wm[_mask]

    px = (xs_wm - x_min_wm) / METERS_PER_PIXEL
    py = (y_max_wm - ys_wm)  / METERS_PER_PIXEL

    for i in range(len(pts)):
        xi = int(round(px[i]))
        yi = int(round(py[i]))
        if 0 <= xi < grid_w and 0 <= yi < grid_h:
            count_grid[yi, xi] += 1

    for i in range(len(pts) - 1):
        s0, s1 = pts[i][2], pts[i+1][2]
        h0, h1 = pts[i][3], pts[i+1][3]
        a0, a1 = pts[i][4], pts[i+1][4]

        seg_speed = (s0 + s1) / 2 if s0 is not None and s1 is not None else (s0 if s0 is not None else s1)
        seg_hr    = (h0 + h1) / 2 if h0 is not None and h1 is not None else (h0 if h0 is not None else h1)

        if a0 is not None and a1 is not None:
            d_dist = math.sqrt((xs_utm[i+1] - xs_utm[i])**2 + (ys_utm[i+1] - ys_utm[i])**2)
            if d_dist >= 0.5:
                seg_grad = abs(a1 - a0) / d_dist
                seg_elev = a1 - a0
            else:
                seg_grad = seg_elev = None
        else:
            seg_grad = seg_elev = None

        paint_segment(px[i], py[i], px[i+1], py[i+1], seg_speed, seg_hr, seg_grad, seg_elev)

print(f"Count grid — max GPS pts/px: {count_grid.max():.0f}, "
      f"non-zero: {(count_grid > 0).sum():,}")
print(f"Speed data — {(speed_n > 0).sum():,} pixels")
print(f"HR data    — {(hr_n > 0).sum():,} pixels")
print(f"Gradient   — {(grad_n > 0).sum():,} pixels")
print(f"Elev change — {(elev_n > 0).sum():,} pixels")

# ---------------------------------------------------------------------------
# STEP 4 — Blur and normalise
# ---------------------------------------------------------------------------

sigma = BLUR_SIGMA_PX

# Helper: gaussian_filter pinned to float32 (scipy promotes float32 input to float64
# internally on some builds, so we cast the output back immediately).
def gf32(arr, sigma):
    return gaussian_filter(arr.astype(np.float32), sigma=sigma).astype(np.float32)

def safe_div(a, b):
    """float32 division; returns 0 where b == 0."""
    out = np.zeros_like(a, dtype=np.float32)
    mask = b > 0
    out[mask] = a[mask] / b[mask]
    return out

# Alpha mask helper — defined here, used inline below
def presence_alpha(sample_count_grid, blur_sigma, pct=10):
    binary  = (sample_count_grid > 0).astype(np.float32)
    blurred = gf32(binary, blur_sigma)
    sat     = float(np.percentile(blurred[binary > 0], pct))
    return np.clip(blurred / sat, 0, 1).astype(np.float32) if sat > 0 else blurred

# --- Count grid ---
count_grid_max = int(count_grid.max())
b_count        = gf32(count_grid, sigma)
del count_grid
count_norm     = (b_count / b_count.max()).astype(np.float32)
count_log_norm = (np.log1p(b_count) / np.log1p(b_count.max())).astype(np.float32)
del b_count

# --- Speed (average) grid ---
b_speed_sum = gf32(speed_sum, sigma);  del speed_sum
b_speed_n   = gf32(speed_n,   sigma)
alpha_speed = presence_alpha(speed_n, sigma);  del speed_n         # derive alpha before del
mean_speed  = safe_div(b_speed_sum, b_speed_n);  del b_speed_sum
visited_speeds = mean_speed[b_speed_n > 0.01]
if len(visited_speeds):
    s_lo = SPEED_MIN_MS if SPEED_MIN_MS is not None else float(np.percentile(visited_speeds, AUTO_RANGE_PCT))
    s_hi = SPEED_MAX_MS if SPEED_MAX_MS is not None else float(np.percentile(visited_speeds, 100 - AUTO_RANGE_PCT))
    speed_norm = np.clip((mean_speed - s_lo) / (s_hi - s_lo), 0, 1).astype(np.float32)
    del mean_speed, visited_speeds
    mask_s = (b_speed_n > 0.01).astype(np.float32);  del b_speed_n
    speed_norm *= mask_s                                            # zero outside visited pixels
    _sw = gf32(speed_norm * mask_s, sigma)
    _sn = gf32(mask_s, sigma);  del mask_s
    speed_norm = safe_div(_sw, _sn);  del _sw, _sn
    print(f"Pace (average) range: {s_lo:.2f}–{s_hi:.2f} m/s  "
          f"({'auto' if SPEED_MIN_MS is None else 'fixed'})  "
          f"≈ {1000/s_hi:.0f}–{1000/s_lo:.0f} sec/km")
else:
    s_lo, s_hi = 1.0, 5.0
    speed_norm = np.zeros_like(mean_speed, dtype=np.float32)
    del mean_speed, visited_speeds, b_speed_n
    print("Pace:          no speed data")

# --- HR (average) grid ---
b_hr_sum = gf32(hr_sum, sigma);  del hr_sum
b_hr_n   = gf32(hr_n,   sigma)
alpha_hr = presence_alpha(hr_n, sigma);  del hr_n
mean_hr  = safe_div(b_hr_sum, b_hr_n);  del b_hr_sum
visited_hrs = mean_hr[b_hr_n > 0]
if len(visited_hrs):
    hr_lo = HR_MIN_BPM if HR_MIN_BPM is not None else float(np.percentile(visited_hrs, AUTO_RANGE_PCT))
    hr_hi = HR_MAX_BPM if HR_MAX_BPM is not None else float(np.percentile(visited_hrs, 100 - AUTO_RANGE_PCT))
    hr_norm = np.clip((mean_hr - hr_lo) / (hr_hi - hr_lo), 0, 1).astype(np.float32)
    del mean_hr, visited_hrs
    mask_h = (b_hr_n > 0).astype(np.float32);  del b_hr_n
    hr_norm *= mask_h
    _hw = gf32(hr_norm * mask_h, sigma)
    _hn = gf32(mask_h, sigma);  del mask_h
    hr_norm = safe_div(_hw, _hn);  del _hw, _hn
    print(f"HR (average) range:   {hr_lo:.0f}–{hr_hi:.0f} bpm  "
          f"({'auto' if HR_MIN_BPM is None else 'fixed'})")
else:
    hr_lo, hr_hi = 100, 180
    hr_norm = np.zeros_like(mean_hr, dtype=np.float32)
    del mean_hr, visited_hrs, b_hr_n
    print("HR:            no heart rate data")

# --- Gradient grid ---
n_grad_px  = (grad_n > 0).sum()
b_grad_sum = gf32(grad_sum, sigma);  del grad_sum
b_grad_n   = gf32(grad_n,   sigma)
_pres_grad = presence_alpha(grad_n, sigma);  del grad_n
mean_grad  = safe_div(b_grad_sum, b_grad_n);  del b_grad_sum
visited_grads = mean_grad[b_grad_n > 0.01]
if n_grad_px and len(visited_grads):
    g_lo = float(np.percentile(visited_grads, AUTO_RANGE_PCT))
    g_hi = float(np.percentile(visited_grads, 100 - AUTO_RANGE_PCT))
    grad_norm = np.clip((mean_grad - g_lo) / (g_hi - g_lo), 0, 1).astype(np.float32)
    del mean_grad
    grad_norm *= (b_grad_n > 0).astype(np.float32);  del b_grad_n
    observed_grads = visited_grads * 100
    print(f"Gradient:    {g_lo*100:.1f}%–{g_hi*100:.1f}% (auto range)  "
          f"median {np.median(observed_grads):.1f}%  "
          f"95th pct {np.percentile(observed_grads, 95):.1f}%")
    del visited_grads, observed_grads
else:
    grad_norm = np.zeros_like(mean_grad, dtype=np.float32)
    del mean_grad, visited_grads, b_grad_n
    g_lo = g_hi = 0.0
    print("Gradient:    no altitude data")
alpha_grad = _pres_grad * (np.float32(0.15) + np.float32(0.85) * grad_norm)
del _pres_grad

# --- Elevation change grid (signed) ---
n_elev_px  = (elev_n > 0).sum()
b_elev_sum = gf32(elev_sum, sigma);  del elev_sum
b_elev_n   = gf32(elev_n,   sigma)
alpha_elev = presence_alpha(elev_n, sigma) if n_elev_px else None;  del elev_n
mean_elev  = safe_div(b_elev_sum, b_elev_n);  del b_elev_sum
if n_elev_px:
    visited_elevs = mean_elev[b_elev_n > 0.01]
    e_abs_hi = float(max(abs(np.percentile(visited_elevs, AUTO_RANGE_PCT)),
                         abs(np.percentile(visited_elevs, 100 - AUTO_RANGE_PCT))))
    elev_norm = np.clip(mean_elev / e_abs_hi, -1, 1).astype(np.float32)
    del mean_elev
    mask_e = (b_elev_n > 0.01).astype(np.float32);  del b_elev_n
    elev_norm *= mask_e
    _ew = gf32(elev_norm * mask_e, sigma)
    _en = gf32(mask_e, sigma);  del mask_e
    elev_norm = safe_div(_ew, _en);  del _ew, _en
    print(f"Elev change: ±{e_abs_hi*100:.1f}% range  "
          f"median {np.median(visited_elevs)*100:.1f}%")
    del visited_elevs
else:
    elev_norm = np.zeros_like(mean_elev, dtype=np.float32)
    del mean_elev, b_elev_n
    alpha_elev = np.zeros_like(elev_norm)
    print("Elev change: no altitude data")

# ---------------------------------------------------------------------------
# STEP 5 — Colourmaps
# ---------------------------------------------------------------------------

def build_cmap(name, nodes):
    """Build a LinearSegmentedColormap from a list of (position, (R,G,B,A)) nodes."""
    pos   = [n[0] for n in nodes]
    cdict = {}
    for ci, ch in enumerate(("red", "green", "blue", "alpha")):
        vals = [n[1][ci] for n in nodes]
        cdict[ch] = [(pos[i], vals[i], vals[i]) for i in range(len(pos))]
    return mcolors.LinearSegmentedColormap(name, cdict, N=512)


# Orange — frequency
cmap_count = build_cmap("count", [
    (0.00, (0.00, 0.00, 0.00, 0.00)),
    (0.01, (0.40, 0.10, 0.00, 0.55)),
    (0.20, (0.99, 0.30, 0.01, 0.80)),
    (0.50, (1.00, 0.65, 0.00, 0.92)),
    (0.80, (1.00, 0.92, 0.20, 0.97)),
    (1.00, (1.00, 1.00, 0.80, 1.00)),
])

# Blue — pace
cmap_speed_rgb = build_cmap("speed", [
    (0.00, (0.00, 0.10, 0.40, 1.00)),
    (0.35, (0.05, 0.30, 0.80, 1.00)),
    (0.65, (0.20, 0.55, 1.00, 1.00)),
    (0.85, (0.55, 0.75, 1.00, 1.00)),
    (1.00, (0.85, 0.92, 1.00, 1.00)),
])

# Red — heart rate
cmap_hr_rgb = build_cmap("hr", [
    (0.00, (0.40, 0.05, 0.05, 1.00)),
    (0.35, (0.70, 0.12, 0.12, 1.00)),
    (0.65, (0.92, 0.28, 0.28, 1.00)),
    (0.85, (1.00, 0.65, 0.65, 1.00)),
    (1.00, (1.00, 0.90, 0.90, 1.00)),
])

# Diverging — gradient (change): green = descending, purple = ascending
cmap_elev_rgb = build_cmap("elev", [
    (0.00, (0.12, 0.80, 0.22, 1.00)),
    (0.25, (0.06, 0.52, 0.16, 1.00)),
    (0.45, (0.06, 0.20, 0.10, 1.00)),
    (0.50, (0.18, 0.18, 0.18, 1.00)),
    (0.55, (0.22, 0.08, 0.30, 1.00)),
    (0.75, (0.52, 0.06, 0.75, 1.00)),
    (1.00, (0.82, 0.22, 1.00, 1.00)),
])

print("Colormaps built.")

# ---------------------------------------------------------------------------
# STEP 6 — Build the interactive Folium map
# ---------------------------------------------------------------------------

def _to_uri(rgba_u8):
    buf = BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def _count_uri(norm):
    return _to_uri((cmap_count(norm) * 255).clip(0, 255).astype(np.uint8))

def _rgba_uri(rgb_norm, alpha_norm, cmap_rgb):
    arr = cmap_rgb(rgb_norm).copy()
    arr[:, :, 3] = alpha_norm
    return _to_uri((arr * 255).clip(0, 255).astype(np.uint8))

def _white_uri(alpha_norm):
    h, w = alpha_norm.shape
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :, :3] = 255
    arr[:, :, 3] = (alpha_norm * 255).clip(0, 255).astype(np.uint8)
    return _to_uri(arr)

lon_nw, lat_nw = from_wm.transform(x_min_wm, y_max_wm)
lon_se, lat_se = from_wm.transform(x_max_wm, y_min_wm)
bounds = [[lat_se, lon_nw], [lat_nw, lon_se]]
centre = [(lat_nw + lat_se) / 2, (lon_nw + lon_se) / 2]

print("Rendering layers…")
# Encode one layer at a time and immediately free the source arrays —
# each RGBA grid is ~270 MB at this resolution; the base64 URI is much smaller.
layers = []
layers.append(("Frequency (linear)",   _count_uri(count_norm),   True));   del count_norm
layers.append(("Frequency (log)",      _count_uri(count_log_norm), False)); del count_log_norm
layers.append(("Pace (average)",       _rgba_uri(speed_norm, alpha_speed, cmap_speed_rgb),  False)); del speed_norm, alpha_speed
layers.append(("Heart rate (average)", _rgba_uri(hr_norm,    alpha_hr,    cmap_hr_rgb),     False)); del hr_norm,    alpha_hr
layers.append(("Gradient (absolute)",  _white_uri(alpha_grad),                              False)); del alpha_grad
layers.append(("Gradient (change)",    _rgba_uri((elev_norm + 1) / 2, alpha_elev, cmap_elev_rgb), False)); del elev_norm, alpha_elev
print(f"Done — {len(layers)} layers encoded.")

# Legend
def cmap_to_css(cmap, n=14):
    stops = []
    for i in range(n):
        t = i / (n - 1)
        r, g, b, a = cmap(t)
        stops.append(f"rgba({int(r*255)},{int(g*255)},{int(b*255)},{a:.2f})")
    return f"linear-gradient(to right, {', '.join(stops)})"

def pace_str(ms):
    secs = 1000 / ms
    return f"{int(secs // 60)}:{int(secs % 60):02d}/km"

def legend_row(row_id, title, grad_css, label_lo, label_hi, visible=False):
    display = "block" if visible else "none"
    return f"""
    <div id="{row_id}" style="display:{display}">
      <div style="font-weight:600;margin-bottom:3px;color:#eee">{title}</div>
      <div style="height:10px;border-radius:3px;background:{grad_css};
                  border:1px solid rgba(255,255,255,0.08)"></div>
      <div style="display:flex;justify-content:space-between;
                  margin-top:3px;color:#aaa;font-size:11px">
        <span>{label_lo}</span><span>{label_hi}</span>
      </div>
    </div>"""

freq_css = cmap_to_css(cmap_count)
pace_css = cmap_to_css(cmap_speed_rgb)
hr_css   = cmap_to_css(cmap_hr_rgb)

legend_html = f"""
<div id="heatmap-legend" style="
    position:fixed; bottom:28px; right:10px; z-index:9999;
    background:rgba(15,15,15,0.88);
    padding:13px 16px 14px; border-radius:9px;
    color:#ddd; font-family:sans-serif; font-size:12px;
    min-width:210px; line-height:1.4;
    border:1px solid rgba(255,255,255,0.10);
    box-shadow:0 2px 8px rgba(0,0,0,0.6);
">
  {legend_row("legend-frequency",      "Frequency (linear)",   freq_css, "1 pass", f"{count_grid_max} passes", visible=True)}
  {legend_row("legend-frequency-log",  "Frequency (log)",      freq_css, "1 pass", f"{count_grid_max} passes (log scale)")}
  {legend_row("legend-pace-avg",       "Pace (average)",       pace_css, pace_str(s_lo), pace_str(s_hi))}
  {legend_row("legend-heart-rate-avg", "Heart rate (average)", hr_css,   f"{hr_lo:.0f} bpm", f"{hr_hi:.0f} bpm")}
  {legend_row("legend-gradient",       "Gradient (absolute)",
      "linear-gradient(to right, rgba(0,0,0,0), rgba(255,255,255,1))",
      f"{g_lo*100:.1f}%", f"{g_hi*100:.1f}% grade")}
  {legend_row("legend-elev-change",    "Gradient (change)",
      cmap_to_css(cmap_elev_rgb), "descending", "ascending")}
</div>
"""

layer_control_css = """
<style>
  .leaflet-control-layers {
    background: rgba(15,15,15,0.88) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.6) !important;
    color: #ddd !important;
    font-family: sans-serif !important;
    font-size: 12px !important;
  }
  .leaflet-control-layers-expanded { padding: 11px 14px 13px !important; }
  .leaflet-control-layers label {
    color: #eee !important;
    font-weight: 600 !important;
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    margin: 4px 0 !important;
  }
  .leaflet-control-layers-separator {
    border-color: rgba(255,255,255,0.12) !important;
    margin: 6px 0 !important;
  }
  .leaflet-control-layers-toggle {
    background-color: rgba(15,15,15,0.88) !important;
    border-radius: 9px !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
  }
</style>
"""

exclusive_js = """
<script>
(function() {
    var exclusiveNames = [
        "Frequency (linear)", "Frequency (log)",
        "Pace (average)", "Heart rate (average)",
        "Gradient (absolute)", "Gradient (change)"
    ];
    var legendIds = {
        "Frequency (linear)":   "legend-frequency",
        "Frequency (log)":      "legend-frequency-log",
        "Pace (average)":       "legend-pace-avg",
        "Heart rate (average)": "legend-heart-rate-avg",
        "Gradient (absolute)":  "legend-gradient",
        "Gradient (change)":    "legend-elev-change"
    };
    function showLegend(activeName) {
        Object.keys(legendIds).forEach(function(name) {
            var el = document.getElementById(legendIds[name]);
            if (el) el.style.display = (name === activeName) ? "block" : "none";
        });
    }
    function setup() {
        var mapObj = null, overlays = null;
        for (var k in window) {
            try {
                if (!mapObj   && window[k] instanceof L.Map) mapObj = window[k];
                if (!overlays && window[k] && window[k].overlays && window[k].base_layers)
                    overlays = window[k].overlays;
            } catch(e) {}
        }
        if (!mapObj || !overlays) { setTimeout(setup, 100); return; }
        mapObj.on('overlayadd', function(e) {
            if (!exclusiveNames.includes(e.name)) return;
            exclusiveNames.forEach(function(name) {
                if (name !== e.name && overlays[name] && mapObj.hasLayer(overlays[name]))
                    mapObj.removeLayer(overlays[name]);
            });
            showLegend(e.name);
        });
    }
    document.addEventListener('DOMContentLoaded', setup);
})();
</script>
"""

# Build map
m = folium.Map(location=centre, zoom_start=14, tiles=None, control_scale=True)
folium.TileLayer(
    "CartoDB.DarkMatterNoLabels",
    name="Basemap",
    control=False,
    show=True,
).add_to(m)

track_group = folium.FeatureGroup(name="Raw GPS tracks", show=False)
for label, pts in tracks:
    folium.PolyLine(
        locations=[(p[0], p[1]) for p in pts],
        color="#fc4c02", weight=1, opacity=0.4, tooltip=label,
    ).add_to(track_group)
track_group.add_to(m)

for name, uri, visible in layers:
    fg = folium.FeatureGroup(name=name, show=visible)
    folium.raster_layers.ImageOverlay(
        image=uri, bounds=bounds,
        opacity=MAP_OPACITY, interactive=False,
        cross_origin=False, zindex=1,
    ).add_to(fg)
    fg.add_to(m)

folium.LayerControl(collapsed=False).add_to(m)
m.get_root().html.add_child(folium.Element(layer_control_css))
m.get_root().html.add_child(folium.Element(legend_html))
m.get_root().html.add_child(folium.Element(exclusive_js))

m.save(OUTPUT_HTML)
print(f"Saved: {OUTPUT_HTML}")
print(f"Open:  file://{os.path.abspath(OUTPUT_HTML)}")