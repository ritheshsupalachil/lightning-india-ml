"""
ERA5 + ISS-LIS FUSION PIPELINE — v11
======================================
Usage:
  python era5_iss_fusion_v11.py --task fuse     --year 2019 [--rebuild]
  python era5_iss_fusion_v11.py --task fuse     --year 2020 [--rebuild]
  python era5_iss_fusion_v11.py --task fuse     --year 2021 [--rebuild]
  python era5_iss_fusion_v11.py --task finalize             (after all 3 years done)

--rebuild : Deletes existing shards for the given year before starting.
            Only pass this on the FIRST submission of a year.
            Omit on restarts — the script resumes from where it left off.

Changes from v10:
  - Year-based processing so each year fits within the 24h SLURM limit
  - Resume-safe: individual daily parquet shards are skipped if they exist
  - Step completion markers (.stepN_YEAR_done) prevent repeated work on restart
  - data_version.txt written after finalize so ml_pipeline detects stale cache
  - NaN report saved to data/fused/nan_report.csv
  - All prints include UTC timestamps
"""

import gc, shutil, calendar, warnings, json, argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

import builtins
_orig_print = builtins.print
def print(*args, **kwargs):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    kwargs.setdefault("flush", True)
    _orig_print(f"[{ts}]", *args, **kwargs)

# ============================================================
#  ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="ERA5 + ISS-LIS Fusion Pipeline v11")
    parser.add_argument("--task", choices=["fuse", "finalize"], required=True,
                        help="'fuse' processes one year; 'finalize' runs sanity+ML splits")
    parser.add_argument("--year", type=int, choices=[2019, 2020, 2021],
                        help="Year to process (required for --task fuse)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Delete existing shards for this year before starting")
    return parser.parse_args()

# ============================================================
#  PATHS
# ============================================================

PAPER_DIR    = Path("/home/rithesh/RESEARCH/PAPER/PAPER1_CODING")
ERA5_BASE    = Path.home() / "RESEARCH/DATA/ERA5/raw/ERA5_FIXED"
ISS_GRID_DIR = Path.home() / "RESEARCH/DATA/ISS_LIS/gridded_v2"
FUSED_DIR    = PAPER_DIR / "data" / "fused"
LOG_DIR      = PAPER_DIR / "logs"
ALL_YEARS    = [2019, 2020, 2021]
JUNK_COLS    = {"expver", "number"}

FUSED_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
#  STEP MARKERS  (resume support)
# ============================================================

def _marker(step: str, year: int = 0) -> Path:
    name = f".{step}_{year}_done" if year else f".{step}_done"
    return FUSED_DIR / name

def mark_done(step: str, year: int = 0):
    m = _marker(step, year)
    m.write_text(datetime.now(timezone.utc).isoformat())

def is_done(step: str, year: int = 0) -> bool:
    return _marker(step, year).exists()


# ============================================================
#  HELPERS
# ============================================================

def _normalise_ds(ds):
    if "valid_time" in ds.dims and "time" not in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    elif "valid_time" in ds.coords and "time" not in ds.coords:
        ds = ds.assign_coords(time=ds["valid_time"])
    rn = {}
    if "latitude" in ds.coords and "lat" not in ds.coords:
        rn["latitude"] = "lat"
    if "longitude" in ds.coords and "lon" not in ds.coords:
        rn["longitude"] = "lon"
    if rn:
        ds = ds.rename(rn)
    ds = ds.drop_vars([c for c in JUNK_COLS
                       if c in ds.coords or c in ds.data_vars], errors="ignore")
    if "time" in ds.dims:
        ds = ds.sortby("time")
    if "lat" in ds.dims:
        ds = ds.sortby("lat")
    return ds


def _safe_open(fpath):
    try:
        return _normalise_ds(xr.open_dataset(str(fpath), engine="netcdf4"))
    except Exception:
        return None


def _filter_to_date(ds, year, month, day):
    if "time" not in ds.dims:
        return None
    times = pd.to_datetime(ds["time"].values)
    mask  = np.array([(t.year == year and t.month == month and t.day == day)
                      for t in times])
    if not mask.any():
        return None
    ds_day    = ds.isel(time=mask)
    new_times = pd.to_datetime(ds_day["time"].values).floor("h")
    return ds_day.assign_coords(time=("time", new_times.values))


def _regrid(ds, target_lat, target_lon):
    asc  = np.sort(target_lat)
    ds_i = ds.interp(lat=asc, lon=target_lon, method="linear")
    return ds_i.reindex(lat=target_lat)


def flatten_pressure_levels(ds_pl):
    level_dim = next(
        (d for d in ds_pl.dims if "level" in d.lower() or "pressure" in d.lower()),
        None)
    if level_dim is None:
        return ds_pl
    new_vars = {}
    for var in ds_pl.data_vars:
        da = ds_pl[var]
        if level_dim in da.dims:
            for lv in da[level_dim].values:
                new_vars[f"{var}_{int(lv)}hPa"] = da.sel({level_dim: lv}, drop=True)
        else:
            new_vars[var] = da
    return xr.Dataset(new_vars,
                      coords={k: v for k, v in ds_pl.coords.items()
                              if k != level_dim})


# ============================================================
#  STEP 0 — CLEANUP (year-specific)
# ============================================================

def step0_preflight(year: int, rebuild: bool):
    print(f"\n{'='*65}")
    print(f"STEP 0 — PRE-FLIGHT  year={year}  rebuild={rebuild}")
    print(f"{'='*65}")

    lis_files = list(ISS_GRID_DIR.rglob("flash_*.nc"))
    if not lis_files:
        raise SystemExit(f"No ISS-LIS files in {ISS_GRID_DIR}")
    print(f"  ISS-LIS files found : {len(lis_files):,}")

    if rebuild:
        # Delete only this year's shards and markers
        yr_dir = FUSED_DIR / str(year)
        if yr_dir.exists():
            n = len(list(yr_dir.glob("*.parquet")))
            shutil.rmtree(str(yr_dir))
            print(f"  DELETED year shards : {yr_dir}  ({n} files)")

        # Delete merged ERA5 files for this year (force re-merge)
        for f in (ERA5_BASE / str(year) / "pressure_level").glob("*.nc"):
            f.unlink(); print(f"  DELETED PL merged   : {f.name}")
        for f in (ERA5_BASE / str(year) / "single_level").glob("*.nc"):
            f.unlink(); print(f"  DELETED SL merged   : {f.name}")

        # Clear step markers for this year
        for step in ["step1", "step3"]:
            m = _marker(step, year)
            if m.exists():
                m.unlink(); print(f"  DELETED marker      : {m.name}")

        # ML splits are now stale — delete them so they are rebuilt in finalize
        for split in ["ml_train.parquet", "ml_val.parquet", "ml_test.parquet"]:
            fp = FUSED_DIR / split
            if fp.exists():
                fp.unlink(); print(f"  DELETED ML split    : {fp.name}")

        # Also clear data_version.txt to signal ML pipeline data changed
        ver = FUSED_DIR / "data_version.txt"
        if ver.exists():
            ver.unlink(); print(f"  DELETED             : data_version.txt")

    existing = len(list((FUSED_DIR / str(year)).glob("fused_*.parquet"))
                   if (FUSED_DIR / str(year)).exists() else [])
    print(f"  Existing shards ({year}): {existing}")


# ============================================================
#  STEP 1 — MERGE ERA5 CHUNKS
# ============================================================

def _merge_single_month(year, month):
    """
    Two-pass merge (mirrors _merge_pressure_month) to avoid the NaN bug.

    Root cause of the old bug
    -------------------------
    Calling xr.merge(all_25_chunks, compat="override") in one pass does NOT
    concatenate day-chunks that contain the same variables at different time
    ranges.  xr.merge aligns on coordinates: if V0_D1 and V0_D2 both contain
    t2m but at non-overlapping time ranges, `override` keeps only one copy's
    time values and fills NaN for the other, producing ~77% NaN even though
    all 24 hours are present in the raw chunk files.

    Fix
    ---
    (i)  Group chunk files by variable-group prefix (V0, V1, …).
    (ii) Concatenate day-chunks along the time dimension for each group.
    (iii) Merge the time-complete variable-group datasets.

    This is identical to the strategy already used in _merge_pressure_month,
    which achieves 0% NaN on pressure-level data.
    """
    chunk_dir = ERA5_BASE / str(year) / "single_chunks"
    out_dir   = ERA5_BASE / str(year) / "single_level"
    out_file  = out_dir / f"single_{year}_{month:02d}_merged.nc"
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        return True

    # Collect original + REDOWNLOAD files
    files = sorted(set(
        list(chunk_dir.glob(f"single_{month:02d}_V*_D*.nc")) +
        list(chunk_dir.glob(f"single_{month:02d}_V*_D*_REDOWNLOAD.nc"))
    ))
    if not files:
        print(f"    {year}-{month:02d} single: no chunks found")
        return False

    print(f"    {year}-{month:02d} single: {len(files)} chunks → {out_file.name}")

    # ── Pass 1: group by variable group (V0, V1, …) ──────────────────────
    groups = defaultdict(list)
    for f in files:
        parts = Path(f).stem.split("_")
        try:
            v = next(p for p in parts if p.startswith("V"))
        except StopIteration:
            v = "V0"          # fallback for files without V-prefix
        groups[v].append(f)

    # ── Pass 2: concatenate day-chunks along time for each variable group ─
    v_datasets = []
    for v, day_files in sorted(groups.items()):
        ds_list = [d for d in [_safe_open(f) for f in sorted(day_files)]
                   if d is not None]
        if not ds_list:
            continue
        try:
            combined = (xr.concat(ds_list, dim="time").sortby("time")
                        if len(ds_list) > 1 else ds_list[0])
            v_datasets.append(combined)
            for d in ds_list:
                d.close()
        except Exception as e:
            print(f"      concat error (V={v}): {e}")
            v_datasets.extend(ds_list)   # fall back to flat list

    if not v_datasets:
        return False

    # ── Pass 3: merge variable groups (non-overlapping variables) ─────────
    try:
        merged = xr.merge(v_datasets, compat="override")
        # Spot-check NaN on key instantaneous variables
        for var in ["t2m", "d2m", "sp", "msl", "blh", "cape"]:
            if var in merged:
                nan_pct = float(
                    np.isnan(merged[var].values.astype(float)).mean() * 100)
                flag = "OK" if nan_pct < 5 else "STILL HIGH"
                print(f"      {var}: NaN%={nan_pct:.1f}% [{flag}]")
        print(f"      vars ({len(merged.data_vars)}): {sorted(merged.data_vars)}")
        merged.to_netcdf(str(out_file))
        for ds in v_datasets:
            try: ds.close()
            except Exception: pass
        merged.close()
        gc.collect()
        return True
    except Exception as e:
        print(f"      merge error: {e}")
        return False


def _merge_pressure_month(year, month):
    chunk_dir = ERA5_BASE / str(year) / "pressure_chunks"
    out_dir   = ERA5_BASE / str(year) / "pressure_level"
    out_file  = out_dir / f"pressure_{year}_{month:02d}_merged.nc"
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        return True

    all_chunks = sorted(chunk_dir.glob(f"pressure_{month:02d}_V*_L*_D*.nc"))
    if not all_chunks:
        return False

    print(f"    {year}-{month:02d} pressure: {len(all_chunks)} chunks → {out_file.name}")
    groups = defaultdict(list)
    for f in all_chunks:
        parts = f.stem.split("_")
        try:
            v = next(p for p in parts if p.startswith("V"))
            l = next(p for p in parts if p.startswith("L"))
            groups[(v, l)].append(f)
        except StopIteration:
            continue

    vl_datasets = {}
    for (v, l), day_files in sorted(groups.items()):
        ds_list = [d for d in [_safe_open(f) for f in sorted(day_files)] if d is not None]
        if not ds_list: continue
        try:
            combined = xr.concat(ds_list, dim="time").sortby("time")
            vl_datasets[(v, l)] = combined
            for d in ds_list: d.close()
        except Exception as e:
            print(f"      concat error ({v},{l}): {e}")

    if not vl_datasets: return False

    v_groups = defaultdict(list)
    for (v, l), ds in vl_datasets.items():
        v_groups[v].append(ds)

    var_datasets = []
    for v, level_list in sorted(v_groups.items()):
        try:
            var_datasets.append(
                xr.concat(level_list, dim="pressure_level").sortby("pressure_level"))
        except Exception as e:
            print(f"      level concat error ({v}): {e}")

    if not var_datasets: return False
    try:
        merged = xr.merge(var_datasets, compat="override")
        for var in list(merged.data_vars)[:2]:
            nan_pct = np.isnan(merged[var].values.astype(float)).mean() * 100
            print(f"      {var}: NaN%={nan_pct:.1f}%")
        merged.to_netcdf(str(out_file))
        for ds in var_datasets: ds.close()
        merged.close(); gc.collect()
        return True
    except Exception as e:
        print(f"      merge error: {e}"); return False


def step1_merge_chunks(year: int):
    if is_done("step1", year):
        print(f"\n  Step 1 already complete for {year} — skipping")
        return

    print(f"\n{'='*65}")
    print(f"STEP 1 — MERGING ERA5 CHUNKS  year={year}")
    print(f"{'='*65}")

    sl_done = len(list(
        (ERA5_BASE / str(year) / "single_level").glob(f"single_{year}_??_merged.nc")))
    if sl_done == 12:
        print(f"  {year} single: all 12 merged — skipping")
    else:
        print(f"  {year} single: {sl_done}/12 present — merging missing months")
        for month in range(1, 13):
            _merge_single_month(year, month)

    pl_done = len(list(
        (ERA5_BASE / str(year) / "pressure_level").glob(f"pressure_{year}_??_merged.nc")))
    if pl_done == 12:
        print(f"  {year} pressure: all 12 merged — skipping")
    else:
        print(f"  {year} pressure: {pl_done}/12 present — merging missing months")
        for month in range(1, 13):
            _merge_pressure_month(year, month)

    sl_final = len(list(
        (ERA5_BASE / str(year) / "single_level").glob(f"single_{year}_??_merged.nc")))
    pl_final = len(list(
        (ERA5_BASE / str(year) / "pressure_level").glob(f"pressure_{year}_??_merged.nc")))
    print(f"\n  {year} result: SL={sl_final}/12  PL={pl_final}/12  "
          f"[{'OK' if sl_final==12 and pl_final==12 else 'INCOMPLETE'}]")

    if sl_final == 12 and pl_final == 12:
        mark_done("step1", year)


# ============================================================
#  STEP 2 — QUICK VERIFY
# ============================================================

def step2_verify(year: int):
    print(f"\n{'='*65}")
    print(f"STEP 2 — VERIFICATION  year={year}")
    print(f"{'='*65}")

    fp_sl = ERA5_BASE / str(year) / "single_level" / f"single_{year}_05_merged.nc"
    fp_pl = ERA5_BASE / str(year) / "pressure_level" / f"pressure_{year}_05_merged.nc"

    if fp_pl.exists():
        ds = _normalise_ds(xr.open_dataset(str(fp_pl)))
        for var in list(ds.data_vars)[:2]:
            arr = ds[var].values.astype(float)
            print(f"  PL {var}: NaN%={np.isnan(arr).mean()*100:.1f}%  "
                  f"mean={np.nanmean(arr):.1f}")
        ds.close()

    if fp_sl.exists():
        ds = _normalise_ds(xr.open_dataset(str(fp_sl)))
        key_sl = ["cape","cin","blh","kx","totalx","t2m","d2m","msl","sp"]
        print(f"  SL vars available: {sorted(ds.data_vars)}")
        for var in key_sl:
            if var in ds.data_vars:
                arr     = ds[var].values.astype(float)
                nan_pct = np.isnan(arr).mean() * 100
                flag    = "OK" if nan_pct < 5 else "STILL HIGH"
                print(f"  SL {var:10s}: NaN%={nan_pct:.1f}%  [{flag}]")
            else:
                print(f"  SL {var:10s}: NOT IN FILE")
        ds.close()
    else:
        print(f"  single_{year}_05_merged.nc not found — check Step 1")


# ============================================================
#  STEP 3 — DAY LOADERS + FUSE
# ============================================================

LAG_KEYWORDS = [
    "cape","cin","kx","totalx","blh","tcwv","tp","cp","vimd",
    "total_precipitation","convective_precipitation",
]


def _load_day(year, month, day, kind):
    subdir = "single_level" if kind == "single" else "pressure_level"
    fp     = ERA5_BASE / str(year) / subdir / f"{kind}_{year}_{month:02d}_merged.nc"
    if fp.exists():
        try:
            ds     = _normalise_ds(xr.open_dataset(str(fp), engine="netcdf4"))
            ds_day = _filter_to_date(ds, year, month, day)
            ds.close()
            if ds_day is None or ds_day.time.size == 0:
                return None
            return ds_day.load()
        except Exception as e:
            print(f"    [{kind} load] {year}-{month:02d}-{day:02d}: {e}")

    chunk_dir = ERA5_BASE / str(year) / f"{kind}_chunks"
    pat       = (f"single_{month:02d}_V*_D*.nc" if kind == "single"
                 else f"pressure_{month:02d}_V*_L*_D*.nc")
    files = sorted(chunk_dir.glob(pat))
    if not files:
        return None

    if kind == "pressure":
        return _load_pressure_day_from_chunks(files, year, month, day)

    datasets = []
    for f in files:
        ds  = _safe_open(f)
        if ds is None: continue
        ds_d = _filter_to_date(ds, year, month, day)
        ds.close()
        if ds_d is not None and ds_d.time.size > 0:
            datasets.append(ds_d.load())
    if not datasets: return None
    try:
        return xr.merge(datasets, compat="override")
    except Exception:
        return None


def _load_pressure_day_from_chunks(files, year, month, day):
    groups = defaultdict(list)
    for f in files:
        parts = Path(f).stem.split("_")
        try:
            v = next(p for p in parts if p.startswith("V"))
            l = next(p for p in parts if p.startswith("L"))
        except StopIteration:
            continue
        ds  = _safe_open(Path(f))
        if ds is None: continue
        ds_d = _filter_to_date(ds, year, month, day)
        ds.close()
        if ds_d is not None and ds_d.time.size > 0:
            groups[(v, l)].append(ds_d.load())

    if not groups: return None
    v_groups = defaultdict(list)
    for (v, l), ds_list in groups.items():
        try:
            v_groups[v].append(xr.concat(ds_list, dim="time").sortby("time")
                               if len(ds_list) > 1 else ds_list[0])
        except Exception:
            v_groups[v].extend(ds_list)

    var_datasets = []
    for v, level_list in sorted(v_groups.items()):
        try:
            var_datasets.append(
                xr.concat(level_list, dim="pressure_level").sortby("pressure_level"))
        except Exception:
            var_datasets.extend(level_list)

    if not var_datasets: return None
    try:
        return xr.merge(var_datasets, compat="override")
    except Exception:
        return None


def fuse_one_day(year, month, day):
    """Returns number of rows written, 0 if skipped or failed."""
    date_str = f"{year}{month:02d}{day:02d}"
    out_path = FUSED_DIR / str(year) / f"fused_{date_str}.parquet"
    if out_path.exists():
        return 0   # already done — resume-safe
    out_path.parent.mkdir(parents=True, exist_ok=True)

    flash_nc = ISS_GRID_DIR / str(year) / f"flash_{date_str}.nc"
    if not flash_nc.exists():
        return 0

    ds_lis     = xr.open_dataset(str(flash_nc), engine="netcdf4")
    target_lat = ds_lis["lat"].values
    target_lon = ds_lis["lon"].values

    ds_sl = _load_day(year, month, day, "single")
    ds_pl = _load_day(year, month, day, "pressure")

    if ds_sl is None and ds_pl is None:
        ds_lis.close(); return 0

    parts = [ds_lis]
    if ds_sl is not None:
        try:
            parts.append(_regrid(ds_sl, target_lat, target_lon))
        except Exception as e:
            print(f"    [SL regrid] {date_str}: {e}")
    if ds_pl is not None:
        try:
            parts.append(_regrid(flatten_pressure_levels(ds_pl), target_lat, target_lon))
        except Exception as e:
            print(f"    [PL regrid] {date_str}: {e}")

    if len(parts) == 1:
        ds_lis.close(); return 0

    try:
        ds_day = xr.merge(parts, compat="override")
    except Exception as e:
        print(f"    [merge] {date_str}: {e}")
        ds_lis.close(); return 0

    df = ds_day.to_dataframe().reset_index()
    df.drop(columns=[c for c in JUNK_COLS if c in df.columns],
            inplace=True, errors="ignore")
    df = df[df["observed"] == 1].copy()
    df = df.dropna(subset=["lightning"])
    if len(df) == 0:
        ds_lis.close(); return 0

    df["lightning"] = df["lightning"].astype(np.int8)
    df.drop(columns=["observed"], inplace=True, errors="ignore")
    df = df.sort_values(["lat", "lon", "time"]).reset_index(drop=True)

    # Derived convective features (paper §4.1)
    if "t_850hPa" in df.columns and "t_500hPa" in df.columns:
        df["delta_t_850_500"] = df["t_850hPa"] - df["t_500hPa"]
    if all(c in df.columns for c in ["q_850hPa","u_850hPa","v_850hPa"]):
        df["q_wind_850"] = df["q_850hPa"] * np.sqrt(
            df["u_850hPa"]**2 + df["v_850hPa"]**2)
    if all(c in df.columns for c in ["u_200hPa","u_850hPa","v_200hPa","v_850hPa"]):
        df["bulk_shear_850_200"] = np.sqrt(
            (df["u_200hPa"] - df["u_850hPa"])**2 +
            (df["v_200hPa"] - df["v_850hPa"])**2)

    # Lag features for single-level variables (kept in Parquet, not in FEATURE_COLS)
    lag_cols = [c for c in df.columns
                if any(kw in c.lower() for kw in LAG_KEYWORDS)]
    for lag in [1, 2, 3]:
        for var in lag_cols:
            df[f"{var}_lag{lag}h"] = df.groupby(["lat","lon"])[var].shift(lag)

    f64 = df.select_dtypes("float64").columns
    df[f64] = df[f64].astype(np.float32)
    df.to_parquet(str(out_path), index=False, compression="snappy")
    n = len(df)

    for ds in parts:
        try: ds.close()
        except Exception: pass
    del df, ds_day; gc.collect()
    return n


def step3_fuse_year(year: int):
    if is_done("step3", year):
        year_pqs = sorted(FUSED_DIR.glob(f"{year}/fused_*.parquet"))
        df_y = pd.concat(
            [pd.read_parquet(str(f), columns=["lightning"]) for f in year_pqs],
            ignore_index=True)
        pos  = int(df_y["lightning"].sum())
        rate = pos / len(df_y) * 100
        print(f"\n  Step 3 already complete for {year}: "
              f"{len(year_pqs)} days | {len(df_y):,} rows | "
              f"lightning={pos:,} ({rate:.3f}%)")
        return

    print(f"\n{'='*65}")
    print(f"STEP 3 — FUSING ERA5 + ISS-LIS → PARQUET  year={year}")
    print(f"{'='*65}")

    total_rows = total_days = 0
    for month in range(1, 13):
        for day in range(1, calendar.monthrange(year, month)[1] + 1):
            n = fuse_one_day(year, month, day)
            if n > 0:
                total_rows += n
                total_days += 1
                if total_days % 30 == 0:
                    print(f"  [{total_days:3d} days done]  "
                          f"{year}-{month:02d}-{day:02d}  "
                          f"cumulative rows: {total_rows:,}")

    year_pqs = sorted(FUSED_DIR.glob(f"{year}/fused_*.parquet"))
    if year_pqs:
        df_y = pd.concat(
            [pd.read_parquet(str(f), columns=["lightning"]) for f in year_pqs],
            ignore_index=True)
        pos  = int(df_y["lightning"].sum())
        rate = pos / len(df_y) * 100
        print(f"\n  {year} TOTAL: {len(year_pqs)} days | "
              f"{len(df_y):,} rows | lightning={pos:,} ({rate:.3f}%)")
        del df_y
        mark_done("step3", year)
    gc.collect()


# ============================================================
#  FINALIZE — STEP 4 (sanity) + STEP 5 (ML splits)
# ============================================================

def step4_sanity_check():
    print(f"\n{'='*65}")
    print("STEP 4 — SANITY CHECK (all years)")
    print(f"{'='*65}")

    all_pqs = sorted(FUSED_DIR.glob("*/fused_*.parquet"))
    if not all_pqs:
        print("  No shards found — check Step 3 completed for all years")
        return

    sample = all_pqs[::max(1, len(all_pqs) // 20)][:20]
    df     = pd.concat([pd.read_parquet(str(p)) for p in sample], ignore_index=True)
    print(f"  Total shards : {len(all_pqs)}")
    print(f"  Sampled      : {len(sample)} shards  ({len(df):,} rows)")
    print(f"  Columns      : {len(df.columns)}")

    pos_rate = df["lightning"].mean() * 100
    imbal    = int((df["lightning"]==0).sum()) // max(int(df["lightning"].sum()),1)
    print(f"  Lightning    : {pos_rate:.3f}%  imbalance 1:{imbal:,}")

    cape_col = next((c for c in df.columns
                     if "cape" in c.lower() and "lag" not in c and "cin" not in c.lower()),
                    None)
    if cape_col:
        lt0 = df[df["lightning"]==0][cape_col].mean()
        lt1 = df[df["lightning"]==1][cape_col].mean()
        flag = "OK" if lt1 > lt0 else "CHECK"
        print(f"\n  {cape_col}: no-lt={lt0:.0f}  lt={lt1:.0f}  "
              f"ratio={lt1/max(lt0,1):.2f}x  [{flag}]")

    sl_vars = ["cape","cin","kx","totalx","blh","vimd","t2m","d2m","msl","sp","tcwv","tp"]
    print(f"\n  Single-level NaN% (target <5% after re-download):")
    nan_report = {}
    all_ok = True
    for c in sl_vars:
        if c in df.columns:
            nan_pct = df[c].isnull().mean() * 100
            flag    = "OK" if nan_pct < 5 else "STILL HIGH"
            if nan_pct >= 5: all_ok = False
            print(f"    {c:12s}: {nan_pct:5.1f}%  [{flag}]")
            nan_report[c] = round(nan_pct, 2)

    pl_cols = [c for c in df.columns if "hPa" in c and "lag" not in c]
    nans    = df[pl_cols].isnull().mean() * 100 if pl_cols else pd.Series()
    bad     = nans[nans > 0.05] if len(nans) else pd.Series()
    print(f"\n  Pressure columns: {len(pl_cols)}  "
          f"[{'All NaN<0.05% — OK' if len(bad)==0 else f'{len(bad)} still >0.05%'}]")

    pd.DataFrame(list(nan_report.items()),
                 columns=["variable","nan_pct"]).to_csv(
        FUSED_DIR / "nan_report.csv", index=False)
    print(f"\n  NaN report → {FUSED_DIR/'nan_report.csv'}")
    if not all_ok:
        print("\n  WARNING: Some single-level NaN > 5% — re-download may be incomplete")
    else:
        print("\n  All single-level NaN <5% — re-download verified OK")


def step5_build_ml_splits():
    print(f"\n{'='*65}")
    print("STEP 5 — ML SPLITS  (anchor = t_850hPa)")
    print(f"{'='*65}")

    split_map = {2019:"train", 2020:"val", 2021:"test"}
    for year, split in split_map.items():
        out = FUSED_DIR / f"ml_{split}.parquet"
        if out.exists():
            df_ex = pd.read_parquet(str(out), columns=["lightning"])
            print(f"  {split:5s}: already exists  {len(df_ex):,} rows  "
                  f"{df_ex['lightning'].mean()*100:.3f}%")
            continue

        pqs = sorted(FUSED_DIR.glob(f"{year}/fused_*.parquet"))
        if not pqs:
            print(f"  {split} ({year}): no shards — run fuse task first")
            continue

        print(f"  {split} ({year}): loading {len(pqs)} shards ...")
        df = pd.concat([pd.read_parquet(str(p)) for p in pqs], ignore_index=True)

        before  = len(df)
        df      = df.dropna(subset=["t_850hPa"])
        dropped = before - len(df)
        if dropped:
            print(f"    Dropped {dropped:,} rows (no ERA5 pressure backbone)")

        df["lightning"] = df["lightning"].astype(np.int8)
        f64             = df.select_dtypes("float64").columns
        df[f64]         = df[f64].astype(np.float32)
        df.to_parquet(str(out), index=False, compression="snappy")

        pos  = int(df["lightning"].sum())
        rate = pos / len(df) * 100
        mb   = out.stat().st_size / 1e6
        print(f"  {split:5s}: {len(df):>10,} rows  "
              f"lightning={pos:,} ({rate:.3f}%)  {mb:.0f} MB")
        del df; gc.collect()

    # Write data version marker — ml_pipeline uses this for stale-cache detection
    version_info = {
        "created"       : datetime.now(timezone.utc).isoformat(),
        "years"         : ALL_YEARS,
        "fusion_script" : "era5_iss_fusion_v11.py",
        "step1_markers" : [is_done("step1", y) for y in ALL_YEARS],
        "step3_markers" : [is_done("step3", y) for y in ALL_YEARS],
    }
    ver_file = FUSED_DIR / "data_version.txt"
    ver_file.write_text(json.dumps(version_info, indent=2))
    print(f"\n  data_version.txt → {ver_file}")

    print("\n  Summary:")
    for split in ["train","val","test"]:
        fp = FUSED_DIR / f"ml_{split}.parquet"
        if fp.exists():
            df  = pd.read_parquet(str(fp), columns=["lightning"])
            pos = int(df["lightning"].sum())
            print(f"    {split:5s}: {len(df):>10,} rows  "
                  f"lightning={pos/len(df)*100:.3f}%  "
                  f"imbalance=1:{(len(df)-pos)//max(pos,1):,}")
    print("\n  Done.")


# ============================================================
#  MAIN
# ============================================================

if __name__ == "__main__":
    args = parse_args()
    t0   = datetime.now(timezone.utc)
    print(f"\nStarted : {t0.isoformat()}")
    print(f"Task    : {args.task}  Year: {args.year}  Rebuild: {args.rebuild}")
    print(f"Paths   : PAPER_DIR={PAPER_DIR}")
    print(f"          ERA5_BASE={ERA5_BASE}  (exists={ERA5_BASE.exists()})")
    print(f"          ISS_GRID ={ISS_GRID_DIR}  (exists={ISS_GRID_DIR.exists()})")
    print(f"          FUSED_DIR={FUSED_DIR}")

    if args.task == "fuse":
        if args.year is None:
            raise SystemExit("--year is required for --task fuse")
        step0_preflight(args.year, args.rebuild)
        step1_merge_chunks(args.year)
        step2_verify(args.year)
        step3_fuse_year(args.year)

    elif args.task == "finalize":
        # Check all three years are done
        missing = [y for y in ALL_YEARS if not is_done("step3", y)]
        if missing:
            raise SystemExit(
                f"Step 3 not complete for years: {missing}\n"
                f"Run --task fuse --year <Y> for each missing year first.")
        step4_sanity_check()
        step5_build_ml_splits()

    elapsed = (datetime.now(timezone.utc) - t0).total_seconds() / 3600
    print(f"\nFinished. Elapsed: {elapsed:.2f} hours")
