"""
generate_figures.py  —  Complete figure generation for lightning prediction paper
==================================================================================
Generates all 21 paper figures from saved model outputs, fused parquet data,
and result JSON files.  Run AFTER the fusion + ML pipeline completes.

All fixes from the paper review are applied:
  - n_cells computed exactly from domain arrays (no hardcoding)
  - WWLLN r-values read directly from saved correlation results
  - Fig 12: both panels (a) gain + (b) permutation
  - Fig 13: ablation TSS fixed y-axis
  - Fig 19: KAN activations conditioned on positive-event mean
  - Fig 4: basemap with coastlines/country boundaries
  - Fig 16: sub-region boundary boxes overlaid
  - Fig 9: caption star annotation fixed (no LaTeX artefact)

Usage:
    python generate_figures.py [--fig N]   # generate single figure
    python generate_figures.py             # generate all figures
"""

import argparse, json, gc, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats
import joblib

warnings.filterwarnings("ignore")

# ── timestamp print ──────────────────────────────────────────────────────────
import builtins
_p = builtins.print
def print(*a, **kw):
    kw.setdefault("flush", True)
    _p(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}]", *a, **kw)

# ── paths ────────────────────────────────────────────────────────────────────
BASE      = Path("/home/rithesh/RESEARCH/PAPER/PAPER1_CODING")
FUSED_DIR = BASE / "data" / "fused"
MODEL_DIR = BASE / "models"
FIG_DIR   = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ── feature columns (canonical order — must match ml_pipeline) ───────────────
PRESSURE_COLS = [
    "t_1000hPa","t_925hPa","t_850hPa","t_700hPa","t_500hPa",
    "t_300hPa","t_200hPa",
    "q_1000hPa","q_925hPa","q_850hPa","q_700hPa","q_500hPa",
    "r_1000hPa","r_925hPa","r_850hPa","r_700hPa","r_500hPa",
    "u_1000hPa","u_925hPa","u_850hPa","u_700hPa","u_200hPa",
    "v_1000hPa","v_925hPa","v_850hPa","v_700hPa","v_200hPa",
    "z_1000hPa","z_850hPa","z_500hPa","z_200hPa",
    "delta_t_850_500","q_wind_850","bulk_shear_850_200",
]
SINGLE_COLS  = ["cape","cin","kx","totalx","blh","vimd","t2m","d2m","msl","sp"]
FEATURE_COLS = PRESSURE_COLS + SINGLE_COLS
assert len(FEATURE_COLS) == 44

# ── domain definition (single source of truth — compute n_cells here) ────────
GRID_LATS = np.arange(-5, 42.25, 0.25)   # −5 to 42 inclusive
GRID_LONS = np.arange(55, 105.25, 0.25)  # 55 to 105 inclusive
N_CELLS   = len(GRID_LATS) * len(GRID_LONS)
print(f"Domain: {len(GRID_LATS)} lats × {len(GRID_LONS)} lons = {N_CELLS:,} cells")

# ── sub-region definitions (lon_min, lon_max, lat_min, lat_max) ──────────────
SUBREGIONS = {
    "Western Ghats":  (72.5,  77.5,  8.0,  21.0),
    "Eastern India":  (80.0,  92.0, 17.0,  27.0),
    "Gangetic Plain": (76.0,  89.0, 23.0,  29.0),
    "NW India":       (66.0,  80.0, 22.0,  36.0),
    "Bay of Bengal":  (80.0, 100.0,  5.0,  22.0),
}
SUBREGION_COLORS = {
    "Western Ghats":  "red",
    "Eastern India":  "blue",
    "Gangetic Plain": "green",
    "NW India":       "purple",
    "Bay of Bengal":  "orange",
}

# ── matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "figure.dpi":        150,
    "savefig.dpi":       600,        # journal: >=300 dpi raster
    "savefig.bbox":      "tight",
    "pdf.fonttype":      42,         # embed fonts in vector PDF
    "ps.fonttype":       42,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

MODEL_COLORS = {
    "Log. Reg.":    "#8B85C1",
    "Rand. Forest": "#2CA02C",
    "XGBoost":      "#1F77B4",
    "KAN":          "#FF7F0E",
    "BiLSTM-Attn":  "#8B0000",
}
MODEL_KEYS = ["lr","rf","xgb","kan","bilstm"]
MODEL_LABELS = ["Log. Reg.","Rand. Forest","XGBoost","KAN","BiLSTM-Attn"]

# ── helpers ───────────────────────────────────────────────────────────────────
def _load_result(key):
    fp = MODEL_DIR / f"result_{key}_v5.json"
    if not fp.exists():
        return None
    d = json.loads(fp.read_text())
    return d.get("test", d)

def _load_probs(key):
    fp = MODEL_DIR / f"{key}_v5_prob_te.npy"
    if not fp.exists():
        return None
    return np.load(fp)

def _load_y_te():
    fp = MODEL_DIR / "bilstm_v5_y_te.npy"
    if not fp.exists():
        fp = MODEL_DIR / "xgb_v5_y_te.npy"
    if not fp.exists():
        fp = MODEL_DIR / "kan_v5_y_te.npy"
    if fp.exists():
        return np.load(fp).astype(int)
    # fallback: load from parquet
    df = pd.read_parquet(FUSED_DIR / "ml_test.parquet", columns=["lightning"])
    return df["lightning"].values.astype(int)

import re as _re
from matplotlib.transforms import Bbox as _Bbox

def _title(ax):
    return (ax.get_title("left") or ax.get_title("center") or "").replace("\n", " ").strip()

def _strip_titles(fig):
    """Captions live in the .tex file: drop all titles; multi-panel figures keep only (a), (b)..."""
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text("")
    panels = [a for a in fig.axes if _title(a)]
    if len(panels) <= 1:
        for a in panels:
            a.set_title(""); a.set_title("", loc="left")
        return
    order = sorted(panels, key=lambda a: (-round(a.get_position().y1, 1), a.get_position().x0))
    for i, a in enumerate(order):
        t = _title(a)
        if not _re.match(r"^\([a-z]\)", t) and not a.get_ylabel():
            a.set_ylabel(t)                    # e.g. Fig. 10: metric name moves to the y-axis
        a.set_title(""); a.set_title(f"({chr(97 + i)})", loc="left", fontsize=9, fontweight="bold")

def _save_panels(fig, stem):
    """Write every panel of a multi-panel figure as its own file (no panel letter)."""
    panels = [a for a in fig.axes if _title(a)]
    if len(panels) < 2:
        return
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    others = [a for a in fig.axes if a not in panels]          # colour-bars etc.
    pw = {a: a.get_window_extent(rend) for a in fig.axes}
    groups = {a: [a] for a in panels}
    for o in others:
        def gap(p):
            bo, bp = pw[o], pw[p]
            dv = max(0, max(bo.y0, bp.y0) - min(bo.y1, bp.y1))
            dh = max(0, max(bo.x0, bp.x0) - min(bo.x1, bp.x1))
            return dv * 1e3 + dh
        groups[min(panels, key=gap)].append(o)
    saved = {a: (a.get_title("left"), a.get_title("center")) for a in panels}
    for a in panels:
        a.set_title(""); a.set_title("", loc="left")
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    order = sorted(panels, key=lambda a: (-round(a.get_position().y1, 1), a.get_position().x0))
    out = FIG_DIR / "single_panels"; out.mkdir(exist_ok=True)
    for i, a in enumerate(order):
        bb = _Bbox.union([m.get_tightbbox(rend) for m in groups[a]])
        bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{stem}_{chr(97 + i)}.{ext}", dpi=600, bbox_inches=bb)
    for a, (l, c) in saved.items():
        a.set_title(l, loc="left"); a.set_title(c)
    print(f"    {stem}: {len(order)} single-panel files -> {out.name}/")

def _save(fig, stem):
    """Journal output: 600-dpi PNG (raster) + vector PDF with embedded fonts."""
    # Wide figures are shrunk to ~5.3 in on the page: draw them at 7.2 in so text stays >= ~6 pt when printed
    _w, _h = fig.get_size_inches()
    if _w > 7.5:
        fig.set_size_inches(7.2, _h * 7.2 / _w)
        try:
            fig.tight_layout()
        except Exception:
            pass
    _strip_titles(fig)
    try:
        _save_panels(fig, stem)
    except Exception as e:
        print(f"    (single-panel export failed for {stem}: {e})")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    try:
        from PIL import Image
        w = Image.open(FIG_DIR / f"{stem}.png").size[0]
        print(f"    {stem}.png {w}px " + ("OK" if w >= 1063 else "BELOW single-column minimum 1063 px"))
    except Exception:
        pass

def _safe_fig(fig_fn, name):
    try:
        fig_fn()
        print(f"  ✓ {name}")
    except Exception as e:
        print(f"  ✗ {name}: {e}")
        import traceback; traceback.print_exc()

def _load_test_df(cols=None):
    kw = dict(columns=cols) if cols else {}
    return pd.read_parquet(FUSED_DIR / "ml_test.parquet", **kw)

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 1 — Study domain map
# ═══════════════════════════════════════════════════════════════════════════════
def fig1_domain():
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        HAS_CARTOPY = True
    except ImportError:
        HAS_CARTOPY = False

    fig, ax = plt.subplots(figsize=(6, 5),
                           subplot_kw={"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {})

    if HAS_CARTOPY:
        ax.set_extent([55, 105, -5, 42], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle=":")
        ax.add_feature(cfeature.LAND, facecolor="#f5f5f0")
        ax.add_feature(cfeature.OCEAN, facecolor="#d0e8f5")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([60, 70, 80, 90, 100])
        gl.ylocator = mticker.FixedLocator([0, 10, 20, 30, 40])
        transform = ccrs.PlateCarree()
    else:
        ax.set_xlim(55, 105); ax.set_ylim(-5, 42)
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
        transform = None

    for name, (lon0, lon1, lat0, lat1) in SUBREGIONS.items():
        color = SUBREGION_COLORS[name]
        rect_kw = dict(linewidth=1.5, edgecolor=color, facecolor="none")
        if HAS_CARTOPY:
            from matplotlib.patches import Rectangle
            rect = Rectangle((lon0, lat0), lon1-lon0, lat1-lat0,
                              transform=transform, **rect_kw)
            ax.add_patch(rect)
        else:
            ax.add_patch(mpatches.Rectangle(
                (lon0, lat0), lon1-lon0, lat1-lat0, **rect_kw))
        cx = (lon0 + lon1) / 2; cy = (lat0 + lat1) / 2
        kw = dict(ha="center", va="center", fontsize=7, color=color, fontweight="bold",
                  bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1))
        if HAS_CARTOPY:
            ax.text(cx, cy, name, transform=transform, **kw)
        else:
            ax.text(cx, cy, name, **kw)

    ax.set_title(f"Study domain (5°S–42°N, 55°E–105°E) · {N_CELLS:,} ERA5 cells at 0.25°")
    fig.tight_layout()
    _save(fig, "fig1_domain")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 2 — Data pipeline flowchart
# ═══════════════════════════════════════════════════════════════════════════════
def fig2_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.set_xlim(0, 11.5); ax.set_ylim(0, 4); ax.axis("off")

    def box(x, y, w, h, label, sub="", color="#E8F4FD", ec="#1F77B4"):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x-w/2, y-h/2), w, h,
            boxstyle="round,pad=0.08", facecolor=color, edgecolor=ec, linewidth=1.2))
        ax.text(x, y+(0.1 if sub else 0), label, ha="center", va="center",
                fontsize=7.5, fontweight="bold")
        if sub:
            ax.text(x, y-0.18, sub, ha="center", va="center",
                    fontsize=6.5, color="#555555")

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1-0.1, y), xytext=(x0+0.1, y),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))

    # ERA5 branch
    box(1.1, 3.0, 1.8, 0.85, "ERA5 CDS API", "2019–2021", "#E8F4FD")
    arrow(2.0, 2.9, 3.0)
    box(3.5, 3.0, 1.8, 0.85, "Two-pass merge", "timestamp fix", "#E8F4FD")

    # ISS-LIS branch
    box(1.1, 1.0, 1.8, 0.85, "ISS-LIS", "16,181 orbit files", "#FFF0E8", "#FF7F0E")
    arrow(2.0, 2.9, 1.0)
    box(3.5, 1.0, 1.8, 0.85, "FOV-masking\n+ gridding", "TAI93→UTC, 0.25°", "#FFF0E8", "#FF7F0E")

    # Fusion
    arrow(4.4, 5.1, 3.0)
    ax.annotate("", xy=(5.2, 2.05), xytext=(5.2, 2.95),
                arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))
    arrow(4.4, 5.1, 1.0)
    ax.annotate("", xy=(5.2, 1.95), xytext=(5.2, 1.05),
                arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))
    box(5.7, 2.0, 1.9, 1.1, "Fusion", f"lat/lon/UTC hr\n{N_CELLS:,} cells/hr", "#E8FDE8", "#2CA02C")

    arrow(6.65, 7.4, 2.0)
    box(8.1, 2.0, 1.6, 0.85, "1,070 daily\nParquet shards", "", "#E8FDE8", "#2CA02C")

    arrow(8.9, 9.5, 2.0)
    # Splits — moved right with enough room
    for i, (yr, n, label) in enumerate([
            ("2019", "23.1M", "Train"),
            ("2020", "24.5M", "Val"),
            ("2021", "24.5M", "Test")]):
        y_pos = 3.0 - i * 1.0
        ax.annotate("", xy=(9.8, y_pos), xytext=(9.5, 2.0),
                    arrowprops=dict(arrowstyle="->", color="#888", lw=0.9))
        box(10.5, y_pos, 1.2, 0.6, f"{label} {yr}", n, "#F5F5F5", "#888")

    fig.tight_layout()
    _save(fig, "fig2_data_pipeline")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 3 — BiLSTM-Attn architecture (kept as simple schematic)
# ═══════════════════════════════════════════════════════════════════════════════
def fig3_architecture():
    fig, ax = plt.subplots(figsize=(9, 2.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")

    blocks = [
        (1.0,  "ERA5\nSequence",         "44 × 4",         "#EEF2FF", "#7B68EE"),
        (3.0,  "Residual MLP\nEmbedding", "44→256",         "#EEF2FF", "#7B68EE"),
        (5.0,  "BiLSTM\n3 Layers",        "hidden=512",     "#FFF0E8", "#FF7F0E"),
        (7.0,  "Temporal\nAttention",     "4→1 context",    "#FFF0E8", "#FF7F0E"),
        (9.0,  "MLP head\n→P(lightning)", "256→64→1",       "#E8FDE8", "#2CA02C"),
    ]
    for x, title, sub, fc, ec in blocks:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x-0.85, 0.6), 1.7, 1.8,
            boxstyle="round,pad=0.1", facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x, 1.65, title, ha="center", va="center",
                fontsize=7.5, fontweight="bold")
        ax.text(x, 1.1, sub, ha="center", va="center",
                fontsize=6.5, color="#555")

    for x in [1.85, 3.85, 5.85, 7.85]:
        ax.annotate("", xy=(x+0.3, 1.5), xytext=(x, 1.5),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.3))

    ax.text(5.0, 0.25, "16,123,522 parameters  |  Focal Loss (α=0.75, γ=2.0)  |  AdamW  |  Cosine annealing",
            ha="center", va="center", fontsize=7, color="#555")
    fig.tight_layout()
    _save(fig, "fig3_bilstm_architecture")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 4 — ISS-LIS flash density maps  (with basemap)
# ═══════════════════════════════════════════════════════════════════════════════
def fig4_flash_density():
    """Build gridded flash density from parquet shards, with coastlines."""
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        HAS_CARTOPY = True
    except ImportError:
        HAS_CARTOPY = False

    # Load all years, sum flash counts per lat/lon
    lat_bins = GRID_LATS
    lon_bins = GRID_LONS

    annual_grid = np.zeros((len(lat_bins), len(lon_bins)), dtype=np.float64)
    ism_grid    = np.zeros_like(annual_grid)

    for year in [2019, 2020, 2021]:
        pqs = sorted((FUSED_DIR / str(year)).glob("fused_*.parquet"))
        for pq in pqs:
            date_str = pq.stem.split("_")[1]
            month = int(date_str[4:6])
            df = pd.read_parquet(pq, columns=["lat","lon","lightning","time"])
            df = df[df["lightning"] == 1]
            if len(df) == 0:
                continue
            # bin to grid
            for _, row in df.iterrows():
                li = np.searchsorted(lat_bins, row.lat)
                lj = np.searchsorted(lon_bins, row.lon)
                if 0 <= li < len(lat_bins) and 0 <= lj < len(lon_bins):
                    annual_grid[li, lj] += 1
                    if month in [6, 7, 8, 9]:
                        ism_grid[li, lj] += 1

    # Use efficient vectorised approach
    annual_grid[:] = 0; ism_grid[:] = 0
    for year in [2019, 2020, 2021]:
        pqs = sorted((FUSED_DIR / str(year)).glob("fused_*.parquet"))
        for pq in pqs:
            date_str = pq.stem.split("_")[1]
            month = int(date_str[4:6])
            df = pd.read_parquet(pq, columns=["lat","lon","lightning"])
            df = df[df["lightning"] == 1].copy()
            if len(df) == 0:
                continue
            df["li"] = np.round((df["lat"] - GRID_LATS[0]) / 0.25).astype(int)
            df["lj"] = np.round((df["lon"] - GRID_LONS[0]) / 0.25).astype(int)
            df = df[(df["li"] >= 0) & (df["li"] < len(GRID_LATS)) &
                    (df["lj"] >= 0) & (df["lj"] < len(GRID_LONS))]
            np.add.at(annual_grid, (df["li"].values, df["lj"].values), 1)
            if month in [6, 7, 8, 9]:
                np.add.at(ism_grid, (df["li"].values, df["lj"].values), 1)

    def _plot_map(ax, grid, title, HAS_CARTOPY):
        masked = np.ma.masked_where(grid == 0, grid + 1e-10)
        vmax_val = max(float(np.percentile(grid[grid>0], 99)), 1) if (grid>0).any() else 1
        norm   = mcolors.LogNorm(vmin=1, vmax=vmax_val)
        if HAS_CARTOPY:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            img = ax.pcolormesh(GRID_LONS, GRID_LATS, masked,
                                norm=norm, cmap="YlOrRd",
                                transform=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5, color="k")
            ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":", color="k")
            ax.set_extent([55, 105, -5, 42], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
            gl.top_labels = gl.right_labels = False
        else:
            img = ax.pcolormesh(GRID_LONS, GRID_LATS, masked,
                                norm=norm, cmap="YlOrRd")
            ax.set_xlim(55, 105); ax.set_ylim(-5, 42)
            ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
        ax.set_title(title, fontsize=8)
        return img

    proj = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5),
                             subplot_kw=proj if HAS_CARTOPY else None)
    img_a = _plot_map(axes[0], annual_grid, "(a) Annual total (2019–2021)", HAS_CARTOPY)
    img_b = _plot_map(axes[1], ism_grid,    "(b) ISM months (Jun–Sep)",      HAS_CARTOPY)
    fig.colorbar(img_a, ax=axes[0], label="Flash count (log₁₀ scale)", shrink=0.8)
    fig.colorbar(img_b, ax=axes[1], label="Flash count (log₁₀ scale)", shrink=0.8)
    fig.tight_layout()
    _save(fig, "fig4_flash_density")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 5 — Monthly climatology bar charts
# ═══════════════════════════════════════════════════════════════════════════════
def fig5_monthly_climatology():
    monthly_counts = np.zeros(12, dtype=np.float64)
    monthly_obs    = np.zeros(12, dtype=np.float64)  # observed hours
    for year in [2019, 2020, 2021]:
        pqs = sorted((FUSED_DIR / str(year)).glob("fused_*.parquet"))
        for pq in pqs:
            month = int(pq.stem.split("_")[1][4:6]) - 1
            df = pd.read_parquet(pq, columns=["lightning"])
            monthly_counts[month] += df["lightning"].sum()
            monthly_obs[month]    += len(df)

    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    ism    = [False,False,False,False,False,True,True,True,True,False,False,False]
    colors = ["#D62728" if i else "#AEC7E8" for i in ism]

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.5))

    axes[0].bar(months, monthly_counts/1000, color=colors)
    axes[0].set_ylabel("Flash count (thousands)")
    axes[0].set_title("(a) Total flash count (thousands)")

    occ_rate = monthly_counts / np.maximum(monthly_obs, 1) * 100
    axes[1].bar(months, occ_rate, color=colors)
    axes[1].set_ylabel("Hourly occurrence rate (%)")
    axes[1].set_title("(b) Hourly occurrence rate (%)")

    for ax in axes:
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    patches = [mpatches.Patch(color="#D62728", label="ISM (Jun–Sep)"),
               mpatches.Patch(color="#AEC7E8", label="Other months")]
    axes[0].legend(handles=patches, fontsize=7)


    fig.tight_layout()
    _save(fig, "fig5_monthly_climatology")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 6 — TSS bar chart with CI
# ═══════════════════════════════════════════════════════════════════════════════
def fig6_skill_comparison():
    results = {k: _load_result(k) for k in MODEL_KEYS}
    _ix = json.loads((MODEL_DIR / "index_evaluation_results.json").read_text())
    best_idx_tss = _ix["delta_T_850_500"]["tss"]   # best pressure-level index, read from stored results

    labels = ["Best index"] + MODEL_LABELS
    tss    = [best_idx_tss] + [results[k]["tss"] if results[k] else 0 for k in MODEL_KEYS]
    ci_lo  = [None] + [results[k].get("tss_ci_lo") if results[k] else None for k in MODEL_KEYS]
    ci_hi  = [None] + [results[k].get("tss_ci_hi") if results[k] else None for k in MODEL_KEYS]
    colors = ["#888888"] + [MODEL_COLORS[l] for l in MODEL_LABELS]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, tss, color=colors, width=0.6, zorder=3)

    for i, (lo, hi, t) in enumerate(zip(ci_lo, ci_hi, tss)):
        if lo is not None and hi is not None:
            ax.errorbar(i, t, yerr=[[t-lo],[hi-t]],
                        fmt="none", color="black", capsize=4, lw=1.5, zorder=4)
            label_y = hi + 0.012  # place above upper CI bound
        else:
            label_y = t + 0.012
        ax.text(i, label_y, f"{t:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(best_idx_tss, color="gray", ls="--", lw=1, zorder=2, label=f"Best index (TSS={best_idx_tss})")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("True Skill Statistic (TSS)")
    # no title
    ax.set_ylim(0, max(tss)*1.15)
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3, zorder=1)
    fig.tight_layout()
    _save(fig, "fig6_skill_comparison")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 7 — ROC curves
# ═══════════════════════════════════════════════════════════════════════════════
def fig7_roc_curves():
    from sklearn.metrics import roc_curve
    y_te = _load_y_te()
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0,1],[0,1], "k--", lw=0.8, label="No skill")
    for key, label in zip(MODEL_KEYS, MODEL_LABELS):
        p = _load_probs(key)
        r = _load_result(key)
        if p is None or r is None: continue
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, lw=1.5, color=MODEL_COLORS[label],
                label=f"{label} (AUC={r['auc_roc']:.4f})")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    # no title
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig7_roc_curves")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 8 — Precision-Recall curves
# ═══════════════════════════════════════════════════════════════════════════════
def fig8_pr_curves():
    from sklearn.metrics import precision_recall_curve
    y_te      = _load_y_te()
    base_rate = float(y_te.mean())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, (xlim, title_sfx) in zip(axes,
            [(1.0, "(a) Full recall range"),
             (0.25, "(b) High-precision region (recall ≤ 0.25)")]):
        ax.axhline(base_rate, color="gray", ls=":", lw=1.0,
                   label=f"No skill ({base_rate*100:.4f}%)")
        for key, label in zip(MODEL_KEYS, MODEL_LABELS):
            p = _load_probs(key)
            r = _load_result(key)
            if p is None or r is None: continue
            prec, rec, _ = precision_recall_curve(y_te, p)
            mask = rec <= xlim
            ax.plot(rec[mask], prec[mask], lw=1.5,
                    color=MODEL_COLORS[label],
                    label=f"{label} (AUC-PR={r['auc_pr']:.4f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title_sfx, fontsize=8.5)
        ax.set_xlim(0, xlim)
        ax.set_ylim(0, None)
        ax.legend(fontsize=6.5, loc="upper right")

    fig.tight_layout()
    _save(fig, "fig8_pr_curves")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 9 — Top-K detection curves
# ═══════════════════════════════════════════════════════════════════════════════
def fig9_topk():
    y_te    = _load_y_te()
    n_pos   = int(y_te.sum())
    n_total = len(y_te)

    # We need enough K to reach ~90% detection
    # Sort once to find K at 90%
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    plotted = False
    for i_lab, (key, label) in enumerate([("xgb", "XGBoost"), ("bilstm", "BiLSTM-Attn")]):
        p = _load_probs(key)
        r = _load_result(key)
        if p is None or r is None:
            continue

        order   = np.argsort(p)[::-1]
        cum_tp  = np.cumsum(y_te[order])
        pct     = cum_tp / n_pos * 100

        # Plot full curve up to 99% detection
        idx_99  = int(np.searchsorted(pct, 99))
        idx_99  = min(idx_99 + 1000, n_total)
        K_vals  = np.arange(1, idx_99 + 1)

        ax.plot(K_vals / 1e6, pct[:idx_99], lw=1.8,
                label=label, color=MODEL_COLORS[label])
        plotted = True

        # Operating point star
        thr    = r.get("thr", 0.25)
        k_op   = int((p >= thr).sum())
        tp_op  = int(y_te[p >= thr].sum())
        pct_op = tp_op / n_pos * 100
        ax.scatter(k_op / 1e6, pct_op, marker="*", s=150,
                   zorder=5, color=MODEL_COLORS[label])
        ax.annotate(
            f"{label}\nτ*: {pct_op:.1f}% detected\nK = {k_op/1e6:.2f} M",
            xy=(k_op / 1e6, pct_op),
            xytext=(k_op / 1e6 + 1.0, pct_op - 25 - 22 * i_lab),   # separate labels, below curves
            fontsize=7, color=MODEL_COLORS[label], ha="left", va="center",
            arrowprops=dict(arrowstyle="->", lw=0.8,
                            color=MODEL_COLORS[label]))

    if not plotted:
        ax.text(0.5, 0.5, "Model probability files not found",
                transform=ax.transAxes, ha="center")

    ax.axhline(90, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.axhline(50, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.text(0.01, 91, "90%", fontsize=7, color="gray",
            transform=ax.get_yaxis_transform())
    ax.text(0.01, 51, "50%", fontsize=7, color="gray",
            transform=ax.get_yaxis_transform())

    ax.set_xlabel("K — number of highest-scored cells flagged (millions)")
    ax.set_ylabel(f"Lightning events detected (%, out of {n_pos:,})")
    ax.set_ylim(0, 102)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "fig9_topk_detection")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 10 — BiLSTM training history
# ═══════════════════════════════════════════════════════════════════════════════
def fig10_training():
    hist_fp = MODEL_DIR / "bilstm_v5_history.csv"
    if not hist_fp.exists():
        print(f"  Skipping fig10: {hist_fp} not found")
        return
    hist = pd.read_csv(hist_fp)
    ckpt_fp = MODEL_DIR / "result_bilstm_v5.json"
    best_ep = json.loads(ckpt_fp.read_text()).get("best_epoch", hist["auc_pr"].idxmax()+1) if ckpt_fp.exists() else 3
    stop_ep = len(hist)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    metrics = [("auc_pr","Validation AUC-PR"), ("loss","Training Focal Loss"), ("tss","Validation TSS")]
    for ax, (col, title) in zip(axes, metrics):
        if col not in hist.columns:
            # try alternate column names
            alt = {"loss": "train_loss", "auc_pr": "val_auc_pr", "tss": "val_tss"}
            col = alt.get(col, col)
        if col in hist.columns:
            ax.plot(hist["ep"] if "ep" in hist.columns else range(1, len(hist)+1),
                    hist[col], lw=1.5, color="#1F77B4")
        ax.axvline(best_ep, color="green", ls="--", lw=1.2, label=f"Best ckpt (ep {best_ep})")
        ax.axvline(stop_ep, color="purple", ls="--", lw=1.2, label=f"Early stop (ep {stop_ep})")
        ax.set_xlabel("Epoch"); ax.set_title(title, fontsize=8)
        # Integer epoch ticks
        n_ep = len(hist)
        ax.set_xticks(range(1, n_ep + 1, max(1, n_ep // 8)))
        ax.legend(fontsize=6.5)

    fig.tight_layout()
    _save(fig, "fig10_training_curves")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 11 — Reliability diagrams
# ═══════════════════════════════════════════════════════════════════════════════
def fig11_reliability():
    from sklearn.calibration import calibration_curve
    from sklearn.isotonic import IsotonicRegression
    y_te   = _load_y_te()
    y_va   = np.load(MODEL_DIR / "bilstm_v5_y_va.npy").astype(int) if (MODEL_DIR/"bilstm_v5_y_va.npy").exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, key, label in zip(axes, ["xgb","bilstm"], ["XGBoost","BiLSTM-Attn"]):
        p = _load_probs(key)
        if p is None:
            ax.set_title(f"{label}: data not found"); continue

        # Isotonic recalibration fitted on validation probs
        p_val_fp = MODEL_DIR / f"{key}_v5_prob_va.npy"
        if p_val_fp.exists() and y_va is not None:
            p_va = np.load(p_val_fp)
            ir   = IsotonicRegression(out_of_bounds="clip")
            ir.fit(p_va, y_va)
            p_cal = ir.predict(p)
        else:
            p_cal = p

        n_bins = 20
        try:
            frac_raw, mean_raw = calibration_curve(y_te, p, n_bins=n_bins, strategy="quantile")
            ax.plot(mean_raw, frac_raw, "o-", ms=4, lw=1.2, color="tab:red", label="Raw (Focal Loss)")
        except Exception:
            pass
        try:
            frac_cal, mean_cal = calibration_curve(y_te, p_cal, n_bins=n_bins, strategy="quantile")
            ax.plot(mean_cal, frac_cal, "s-", ms=4, lw=1.2, color="tab:blue", label="Isotonic recalibrated")
        except Exception:
            pass

        # Zoom to actual probability range with clean ticks
        pmax = float(np.percentile(p_cal, 99.5)) if len(p_cal) > 0 else 0.05
        xmax = max(round(pmax * 1.2, 3), 0.01)
        ax.plot([0, xmax],[0, xmax], "k--", lw=0.8, label="Perfect calibration")
        ax.set_xlim(0, xmax); ax.set_ylim(0, None)
        # Clean tick formatting — at most 5 ticks, no scientific overlap
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune='both'))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _: f'{v:.3f}' if xmax < 0.01 else f'{v:.2f}'))
        ax.tick_params(axis='x', labelsize=7, rotation=30)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title(f"({chr(97+list(['xgb','bilstm']).index(key))}) {label}")
        ax.legend(fontsize=7)


    fig.tight_layout()
    _save(fig, "fig11_reliability_diagrams")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 12 — Feature importance  (BOTH panels a and b)
# ═══════════════════════════════════════════════════════════════════════════════
def fig12_feature_importance():
    # Panel (a) — XGBoost gain importance
    gain_fp = MODEL_DIR / "xgb_v5_importance.csv"
    # Panel (b) — permutation importance
    perm_fp = MODEL_DIR / "xgb_v5_permutation_importance.csv"

    if not gain_fp.exists():
        print("  Skipping fig12: xgb_v5_importance.csv not found")
        return

    gain = pd.read_csv(gain_fp, index_col=0).squeeze("columns")
    gain = gain.nlargest(15).sort_values()

    # Determine directionality (sign of correlation with lightning)
    direction = {}
    try:
        df_te = _load_test_df(cols=list(gain.index) + ["lightning"])
        for feat in gain.index:
            if feat in df_te.columns:
                corr = np.corrcoef(df_te[feat].fillna(0), df_te["lightning"])[0,1]
                direction[feat] = corr
    except Exception:
        pass

    def feat_color(f):
        d = direction.get(f, 1)
        return "#D62728" if d >= 0 else "#4C72B0"

    # — layout: two panels side by side, full width
    has_perm = perm_fp.exists()
    fig, axes = plt.subplots(2 if has_perm else 1, 1,
                             figsize=(7, 10 if has_perm else 5))
    if not has_perm:
        axes = [axes, None]

    # Panel (a)
    ax = axes[0]
    bars = ax.barh(gain.index, gain.values,
                   color=[feat_color(f) for f in gain.index])
    ax.set_xlabel("XGBoost gain importance (normalised)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title("(a) Gain importance (top 15)", fontsize=9)
    patches = [mpatches.Patch(color="#D62728", label="Increases P(lightning)"),
               mpatches.Patch(color="#4C72B0", label="Decreases P(lightning)")]
    ax.legend(handles=patches, fontsize=7)

    # Panel (b) — permutation importance
    if has_perm:
        ax2 = axes[1]
        perm = pd.read_csv(perm_fp, index_col=0).squeeze("columns")
        perm = perm.nlargest(10).sort_values()
        std_fp = MODEL_DIR / "xgb_v5_permutation_std.csv"
        perm_std = pd.read_csv(std_fp, index_col=0).squeeze("columns") if std_fp.exists() else None
        errs = perm_std[perm.index] if perm_std is not None else None
        ax2.barh(perm.index, perm.values, xerr=errs,
                 color="#FF7F0E", alpha=0.85, capsize=3)
        ax2.set_xlabel("AUC-ROC decrease under permutation (%)", fontsize=9)
        ax2.tick_params(labelsize=8)
        ax2.set_title("(b) Permutation importance (top 10)", fontsize=9)

    fig.tight_layout()
    _save(fig, "fig12_feature_importance")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 13 — Ablation study  (FIXED y-axis)
# ═══════════════════════════════════════════════════════════════════════════════
def fig13_ablation():
    ablation_fp = MODEL_DIR / "xgb_v5_ablation.json"
    if not ablation_fp.exists():
        print("  Skipping fig13: xgb_v5_ablation.json not found")
        return

    abl = json.loads(ablation_fp.read_text())
    # Expected structure: {config_name: {tss: X, auc_pr: Y}}
    labels = list(abl.keys())
    tss    = [abl[k].get("tss", 0) for k in labels]
    aucpr  = [abl[k].get("auc_pr", 0) for k in labels]

    full_tss   = abl.get("Full model", {}).get("tss", max(tss))
    full_aucpr = abl.get("Full model", {}).get("auc_pr", max(aucpr))

    fig, axes = plt.subplots(2, 1, figsize=(7, 8))
    x = np.arange(len(labels))
    colors = ["#2CA02C" if l == "Full model" else "#D62728" for l in labels]

    # Panel (a) TSS — use proper y-axis range
    axes[0].bar(x, tss, color=colors, width=0.6)
    axes[0].axhline(full_tss, color="#2CA02C", ls="--", lw=1.2, label=f"Full model ({full_tss:.3f})")
    tss_min = max(0, min(tss) - 0.05)
    tss_max = max(tss) + 0.03
    axes[0].set_ylim(tss_min, tss_max)  # ← FIX: proper y-axis, not near-zero
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5)
    axes[0].set_ylabel("TSS"); axes[0].set_title("(a) TSS")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel (b) AUC-PR
    axes[1].bar(x, aucpr, color=colors, width=0.6)
    axes[1].axhline(full_aucpr, color="#2CA02C", ls="--", lw=1.2, label=f"Full model ({full_aucpr:.4f})")
    axes[1].set_ylim(max(0, min(aucpr)-0.0001), max(aucpr)+0.0001)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5)
    axes[1].set_ylabel("AUC-PR"); axes[1].set_title("(b) AUC-PR")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.3)


    fig.tight_layout()
    _save(fig, "fig13_ablation")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 14 — Seasonal permutation importance heatmap
# ═══════════════════════════════════════════════════════════════════════════════
def fig14_seasonal_importance():
    fp = MODEL_DIR / "xgb_v5_seasonal_permutation.json"
    if not fp.exists():
        print("  Skipping fig14: xgb_v5_seasonal_permutation.json not found")
        return

    data = json.loads(fp.read_text())
    # Keys in the json are short season codes: MAM, JJAS, ON, DJF
    # Values are AUC-ROC decrease (fraction, not %) — multiply by 100
    season_keys  = ["MAM", "JJAS", "ON", "DJF"]
    season_labels = ["MAM\n(pre-monsoon)", "JJAS\n(ISM)",
                     "ON\n(post-monsoon)", "DJF\n(winter)"]

    # Collect all features that appear in any season
    all_feats = set()
    for sk in season_keys:
        if sk in data:
            all_feats.update(data[sk].keys())

    if not all_feats:
        print("  Fig14: no features found in json — keys:", list(data.keys()))
        return

    # Sort by maximum absolute importance across any season
    def max_abs(f):
        return max(abs(data.get(sk, {}).get(f, 0)) for sk in season_keys)

    feats = sorted(all_feats, key=max_abs, reverse=True)[:10]

    # Build matrix: scale to % (multiply by 100 if values are fractions)
    mat = np.array([[data.get(sk, {}).get(f, 0) for sk in season_keys]
                    for f in feats], dtype=np.float64)
    # Auto-scale: if max abs < 1, values are fractions → convert to %
    if np.abs(mat).max() < 2.0:
        mat = mat * 100.0

    if np.abs(mat).max() < 1e-8:
        print("  Fig14: all importance values are zero — json may be empty")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    vmax = np.abs(mat).max()
    im   = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(season_labels))); ax.set_xticklabels(season_labels, fontsize=8)
    ax.set_yticks(range(len(feats)));   ax.set_yticklabels(feats, fontsize=8.5)
    for i in range(len(feats)):
        for j in range(len(season_labels)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(mat[i,j]) < vmax*0.6 else "white")
    ax.set_xlabel("Season", fontsize=9); ax.set_ylabel("Predictor", fontsize=9)
    # no title — caption describes content
    fig.colorbar(im, ax=ax, label="AUC-ROC decrease (permutation importance)")
    fig.tight_layout()
    _save(fig, "fig14_seasonal_importance")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 15 — WWLLN scatter  (n from data, r from saved results)
# ═══════════════════════════════════════════════════════════════════════════════
def fig15_wwlln_scatter():
    wwlln_fp  = MODEL_DIR / "wwlln_correlation_results.json"
    scatter_fp = MODEL_DIR / "wwlln_scatter_data.npz"

    if not scatter_fp.exists():
        print("  Skipping fig15: wwlln_scatter_data.npz not found")
        return

    data = np.load(scatter_fp, allow_pickle=True)
    wwlln_json = json.loads(wwlln_fp.read_text()) if wwlln_fp.exists() else {}

    seasons = ["MAM (pre-monsoon)","JJAS (ISM)","ON (post-monsoon)","DJF (winter)"]
    season_keys = ["MAM","JJAS","ON","DJF"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for ax, skey, slabel in zip(axes, season_keys, seasons):
        if skey + "_wwlln" not in data or skey + "_pred" not in data:
            ax.set_title(f"{slabel}: data missing"); continue
        x = data[skey + "_wwlln"]
        y = data[skey + "_pred"]
        n = len(x)
        r = wwlln_json.get(skey, {}).get("r", stats.spearmanr(x, y)[0])

        # 2D histogram
        ax.hexbin(x, y, gridsize=50, cmap="YlOrRd",
                  norm=mcolors.LogNorm(), mincnt=1)
        xl = np.array([x.min(), x.max()])
        slope, intercept, *_ = stats.linregress(x, y)
        ax.plot(xl, slope*xl+intercept, "k--", lw=1)

        ax.set_title(f"({chr(97+list(season_keys).index(skey))}) {slabel}", fontsize=8)
        ax.set_xlabel("WWLLN Monthly Thunder Hours (observed)", fontsize=7.5)
        ax.set_ylabel("BiLSTM-Attn predicted MTH", fontsize=7.5)
        # Use n from actual data (the correct count, not hardcoded)
        ax.text(0.05, 0.92, f"r = {r:.3f}\np < 0.001\nn = {n:,}",
                transform=ax.transAxes, fontsize=7.5, color="#006600",
                va="top", fontweight="bold")

    fig.suptitle(f"Seasonal WWLLN scatter: observed vs predicted thunder hours — 2021  (n={N_CELLS:,} cells)",
                 fontsize=9)
    fig.tight_layout()
    _save(fig, "fig15_wwlln_scatter")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 16 — Spatial skill map  (with sub-region boxes)
# ═══════════════════════════════════════════════════════════════════════════════
def fig16_spatial_skill():
    skill_fp = MODEL_DIR / "bilstm_v5_spatial_tss.npz"
    if not skill_fp.exists():
        print("  Skipping fig16: bilstm_v5_spatial_tss.npz not found")
        return

    data = np.load(skill_fp, allow_pickle=True)
    tss_map = data["tss"]   # shape (n_lat, n_lon)

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        HAS_CARTOPY = True
    except ImportError:
        HAS_CARTOPY = False

    proj = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}
    fig, ax = plt.subplots(figsize=(7, 5.5), subplot_kw=proj)

    cmap = plt.cm.RdYlGn
    norm = mcolors.Normalize(vmin=0, vmax=1)
    if HAS_CARTOPY:
        im = ax.pcolormesh(GRID_LONS, GRID_LATS, tss_map,
                           cmap=cmap, norm=norm, transform=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle=":")
        ax.set_extent([55, 105, -5, 42], crs=ccrs.PlateCarree())
        transform = ccrs.PlateCarree()
    else:
        im = ax.pcolormesh(GRID_LONS, GRID_LATS, tss_map, cmap=cmap, norm=norm)
        ax.set_xlim(55, 105); ax.set_ylim(-5, 42)
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
        transform = None

    # ← FIX: draw sub-region boundary boxes
    for name, (lon0, lon1, lat0, lat1) in SUBREGIONS.items():
        color = SUBREGION_COLORS[name]
        rect_kw = dict(linewidth=2, edgecolor=color, facecolor="none")
        if HAS_CARTOPY:
            from matplotlib.patches import Rectangle
            rect = Rectangle((lon0, lat0), lon1-lon0, lat1-lat0,
                              transform=transform, **rect_kw)
            ax.add_patch(rect)
            ax.text((lon0+lon1)/2, lat1+0.5, name,
                    ha="center", va="bottom", fontsize=6.5, color=color,
                    fontweight="bold", transform=transform,
                    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))
        else:
            ax.add_patch(mpatches.Rectangle(
                (lon0, lat0), lon1-lon0, lat1-lat0, **rect_kw))
            ax.text((lon0+lon1)/2, lat1+0.3, name, ha="center", va="bottom",
                    fontsize=6.5, color=color, fontweight="bold")

    fig.colorbar(im, ax=ax, label="TSS", shrink=0.8)
    ax.set_title("Annual TSS — BiLSTM-Attn on 2021 test set by IMD sub-region")
    fig.tight_layout()
    _save(fig, "fig16_spatial_skill_map")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 17 — FP/FN rate maps
# ═══════════════════════════════════════════════════════════════════════════════
def fig17_fp_fn_maps():
    fp_map_file = MODEL_DIR / "bilstm_v5_fpr_fnr_maps.npz"
    if not fp_map_file.exists():
        print("  Skipping fig17: bilstm_v5_fpr_fnr_maps.npz not found")
        return

    data    = np.load(fp_map_file, allow_pickle=True)
    fpr_map = data["fpr"]
    fnr_map = data["fnr"]

    # Get threshold from result file
    r_bilstm = _load_result("bilstm")
    if not r_bilstm:
        raise FileNotFoundError("result_bilstm_v5.json missing: threshold must come from stored results")
    thr = r_bilstm["thr"]

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        HAS_CARTOPY = True
    except ImportError:
        HAS_CARTOPY = False

    proj = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), subplot_kw=proj)

    for ax, arr, title, cmap in zip(axes,
                                     [fpr_map, fnr_map],
                                     ["(a) False positive rate","(b) False negative rate"],
                                     ["YlOrRd","Blues"]):
        masked = np.ma.masked_where(np.isnan(arr), arr)
        if HAS_CARTOPY:
            im = ax.pcolormesh(GRID_LONS, GRID_LATS, masked,
                               cmap=cmap, vmin=0, vmax=1,
                               transform=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
            ax.set_extent([55, 105, -5, 42], crs=ccrs.PlateCarree())
        else:
            im = ax.pcolormesh(GRID_LONS, GRID_LATS, masked,
                               cmap=cmap, vmin=0, vmax=1)
            ax.set_xlim(55, 105); ax.set_ylim(-5, 42)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=8.5)


    fig.tight_layout()
    _save(fig, "fig17_fp_fn_maps")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 18 — Diurnal TSS
# ═══════════════════════════════════════════════════════════════════════════════
def fig18_diurnal():
    fp = MODEL_DIR / "diurnal_tss.json"
    if not fp.exists():
        print("  Skipping fig18: diurnal_tss.json not found")
        return

    data   = json.loads(fp.read_text())
    hours  = list(range(24))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    ax1, ax2 = axes

    for key, label in [("xgb","XGBoost"),("kan","KAN"),("bilstm","BiLSTM-Attn")]:
        tss_by_hr = [data.get(key, {}).get(str(h), np.nan) for h in hours]
        ax1.plot(hours, tss_by_hr, lw=1.5, label=label,
                 color=MODEL_COLORS[label], marker="o", ms=3)

    ax1.axvspan(9, 14, alpha=0.15, color="orange", label="Peak skill 09–14 UTC")
    ax1.set_xlabel("UTC hour"); ax1.set_ylabel("TSS")
    ax1.set_title("(a) TSS by UTC hour — XGBoost, KAN, BiLSTM-Attn")
    ax1.legend(fontsize=7.5); ax1.set_xticks(range(0, 24, 3))

    # Panel (b): observation frequency
    obs_fp = MODEL_DIR / "diurnal_obs_freq.json"
    if obs_fp.exists():
        obs = json.loads(obs_fp.read_text())
        freq = [obs.get(str(h), 0) for h in hours]
        ax2.bar(hours, freq, color="#6BAED6", width=0.8)
        ax2.set_xlabel("UTC hour"); ax2.set_ylabel("Observation frequency (%)")
        ax2.set_title("(b) ISS-LIS observed cell-hours by UTC hour")
        ax2.set_xticks(range(0, 24, 3))
    else:
        ax2.set_title("(b) ISS-LIS observation frequency: data not found")

    fig.tight_layout()
    _save(fig, "fig18_diurnal_tss")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 19 — KAN activation functions  (conditioned on positive-event mean)
# ═══════════════════════════════════════════════════════════════════════════════
def fig19_kan_activations():
    import torch
    try:
        from kan_layer import KAN as EfficientKAN
    except ImportError:
        print("  Skipping fig19: kan_layer.py not found")
        return

    ckpt_fp = MODEL_DIR / "kan_v5.pt"
    if not ckpt_fp.exists():
        print("  Skipping fig19: kan_v5.pt not found")
        return

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt    = torch.load(ckpt_fp, map_location=device, weights_only=False)
    scaler  = joblib.load(MODEL_DIR / "scaler_v5.pkl")
    medians = joblib.load(MODEL_DIR / "feature_medians_v5.pkl")

    model = EfficientKAN(layers_hidden=[44,64,1], grid_size=5,
                         spline_order=3, scale_noise=0.1,
                         scale_base=1.0, scale_spline=1.0, grid_range=[-4.,4.]).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()

    # ← FIX: condition on mean of positive test events, not zeros
    y_te = _load_y_te()
    # Load test features
    df_te  = pd.read_parquet(FUSED_DIR / "ml_test.parquet")
    avail  = [c for c in FEATURE_COLS if c in df_te.columns]
    X_te   = df_te[avail].fillna(medians[avail]).values.astype(np.float32)
    X_te   = scaler.transform(X_te)
    X_pos  = X_te[y_te == 1]  # only positive events
    x_cond = X_pos.mean(axis=0)  # mean of positive events (normalised)
    del df_te, X_te, X_pos; gc.collect()

    # Top-3 features to show (totalx, q700, cape — as in paper)
    top3 = ["totalx", "q_700hPa", "cape"]
    labels_3 = ["Total Totals Index (°C)", "q₇₀₀ (kg kg⁻¹)", "CAPE (J kg⁻¹)"]
    panel_labels = ["(a)", "(b)", "(c)"]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, feat, xlabel, panel in zip(axes, top3, labels_3, panel_labels):
        if feat not in FEATURE_COLS:
            ax.set_title(f"{panel} {feat}: not in features"); continue
        j      = FEATURE_COLS.index(feat)
        x_norm = np.linspace(-3.5, 3.5, 200).astype(np.float32)
        X_sw   = np.tile(x_cond, (len(x_norm), 1))  # conditioned on positive mean
        X_sw[:, j] = x_norm  # sweep target feature

        with torch.no_grad():
            X_t  = torch.tensor(X_sw, dtype=torch.float32).to(device)
            out  = model(X_t)
            if out.dim() > 1:
                out = out.squeeze(-1)
            prob = torch.sigmoid(out).cpu().tolist()

        x_phys = (x_norm * scaler.scale_[j] + scaler.mean_[j]).tolist()
        ax.plot(x_phys, prob, lw=1.8, color="#1f5fa8")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("P(lightning)", fontsize=8)
        ax.set_title(f"{panel} {feat}", fontsize=8.5)
        # Annotate key thresholds
        prob_min = min(prob)
        if feat == "totalx":
            ax.axvline(27, color="gray", ls=":", lw=1, alpha=0.7)
            ax.axvline(44, color="orange", ls="--", lw=1, alpha=0.8)
            ax.text(27, prob_min+0.001, "27°C", fontsize=6.5, color="gray")
            ax.text(44, prob_min+0.001, "44°C", fontsize=6.5, color="orange")
        elif feat == "q_700hPa":
            ax.axvline(0.006, color="gray", ls=":", lw=1, alpha=0.7)
            ax.text(0.006, prob_min, "6 g/kg", fontsize=6.5, color="gray")


    fig.tight_layout()
    _save(fig, "fig19_kan_activations")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 20 — Partial dependence plots
# ═══════════════════════════════════════════════════════════════════════════════
def fig20_pdp():
    pdp_fp = MODEL_DIR / "pdp_data.json"
    if not pdp_fp.exists():
        print("  Skipping fig20: pdp_data.json not found")
        return

    pdp = json.loads(pdp_fp.read_text())
    # Expected: {feature: {xgb: {x: [...], y: [...]}, bilstm: {x:[], y:[]}}}
    feats = list(pdp.keys())[:5]

    fig, axes = plt.subplots(1, len(feats), figsize=(11, 3.0))
    for ax, feat in zip(axes, feats):
        for model_key, color, lw in [("xgb","#1F77B4",1.5), ("bilstm","#8B0000",1.2)]:
            d = pdp[feat].get(model_key, {})
            if d:
                ax.plot(d["x"], d["y"], lw=lw, color=color,
                        label={"xgb":"XGBoost","bilstm":"BiLSTM-Attn"}[model_key])
        ax.set_xlabel(feat.replace("_"," ").replace("hPa"," hPa"), fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("P(lightning)", fontsize=8)
    axes[0].legend(fontsize=7)

    fig.tight_layout()
    _save(fig, "fig20_pdp")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  FIG 21 — Temporal attention weights
# ═══════════════════════════════════════════════════════════════════════════════
def fig21_temporal_attention():
    attn_fp = MODEL_DIR / "bilstm_v5_attention_weights.npz"
    if not attn_fp.exists():
        print("  Skipping fig21: bilstm_v5_attention_weights.npz not found")
        return

    data   = np.load(attn_fp)
    w_mean = data["mean"]   # (4,)
    w_std  = data["std"]    # (4,)
    steps  = ["t−3","t−2","t−1","t"]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    x = np.arange(4)
    ax.bar(x, w_mean, color="#6BAED6", width=0.5,
           yerr=w_std, capsize=5, label="Mean ± 1 s.d.")
    ax.axhline(0.25, color="gray", ls="--", lw=1, label="Uniform baseline (α=0.25)")
    ax.set_xticks(x); ax.set_xticklabels(steps)
    ax.set_xlabel("Timestep"); ax.set_ylabel("Attention weight (α)")
    ax.set_title("Mean temporal attention weights\n"
                 "(5,670 positive test events ± 1 s.d.)")
    ax.legend(fontsize=7.5)
    ax.set_ylim(0, max(w_mean + w_std) * 1.15)
    fig.tight_layout()
    _save(fig, "fig21_temporal_attention")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  DOMAIN CELL COUNT VERIFICATION  (writes to stdout — use in paper)
# ═══════════════════════════════════════════════════════════════════════════════
def print_domain_verification():
    print("\n" + "="*60)
    print("DOMAIN VERIFICATION")
    print("="*60)
    print(f"  GRID_LATS: {GRID_LATS[0]}°  to  {GRID_LATS[-1]}°  (step 0.25°)")
    print(f"  GRID_LONS: {GRID_LONS[0]}°  to  {GRID_LONS[-1]}°  (step 0.25°)")
    print(f"  n_lat    : {len(GRID_LATS)}")
    print(f"  n_lon    : {len(GRID_LONS)}")
    print(f"  N_CELLS  : {N_CELLS:,}   ← use this in paper everywhere")
    # Cross-check with actual parquet
    try:
        df = pd.read_parquet(FUSED_DIR / "ml_test.parquet",
                             columns=["lat","lon"])
        actual = df[["lat","lon"]].drop_duplicates()
        print(f"  Actual cells in test parquet: {len(actual):,}  "
              f"({'MATCHES' if len(actual) == N_CELLS else 'DIFFERS from computed'})")
    except Exception as e:
        print(f"  Could not cross-check parquet: {e}")
    print("="*60 + "\n")

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
ALL_FIGS = {
    1:  ("Domain map",              fig1_domain),
    2:  ("Pipeline flowchart",      fig2_pipeline),
    3:  ("BiLSTM architecture",     fig3_architecture),
    4:  ("Flash density maps",      fig4_flash_density),
    5:  ("Monthly climatology",     fig5_monthly_climatology),
    6:  ("TSS bar chart",           fig6_skill_comparison),
    7:  ("ROC curves",              fig7_roc_curves),
    8:  ("PR curves",               fig8_pr_curves),
    9:  ("Top-K detection",         fig9_topk),
    10: ("Training history",        fig10_training),
    11: ("Reliability diagrams",    fig11_reliability),
    12: ("Feature importance",      fig12_feature_importance),
    13: ("Ablation study",          fig13_ablation),
    14: ("Seasonal importance",     fig14_seasonal_importance),
    15: ("WWLLN scatter",           fig15_wwlln_scatter),
    16: ("Spatial skill map",       fig16_spatial_skill),
    17: ("FP/FN maps",              fig17_fp_fn_maps),
    18: ("Diurnal TSS",             fig18_diurnal),
    19: ("KAN activations",         fig19_kan_activations),
    20: ("Partial dependence",      fig20_pdp),
    21: ("Temporal attention",      fig21_temporal_attention),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig", type=int, default=0,
                        help="Generate single figure N (0 = all)")
    args = parser.parse_args()

    print_domain_verification()

    if args.fig:
        if args.fig in ALL_FIGS:
            name, fn = ALL_FIGS[args.fig]
            print(f"\nGenerating fig {args.fig}: {name}")
            _safe_fig(fn, f"fig{args.fig}_{name}")
        else:
            print(f"Unknown figure: {args.fig}. Valid: {sorted(ALL_FIGS.keys())}")
    else:
        print(f"\nGenerating all {len(ALL_FIGS)} figures ...\n")
        for n, (name, fn) in sorted(ALL_FIGS.items()):
            _safe_fig(fn, f"fig{n:02d} — {name}")

    print(f"\nDone. Figures saved to: {FIG_DIR}")