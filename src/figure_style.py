"""
figure_style.py - one place that makes every matplotlib figure meet Elsevier artwork rules.

Elsevier minimums (300 dpi): single column 90 mm = 1063 px, 1.5 column 140 mm, full page 190 mm = 2244 px.
Line art / vector: save as PDF (fonts embedded). Raster: PNG/TIFF at >=300 dpi (this module uses 600).

Use in any figure script:
    from figure_style import apply_style, new_fig, save_fig
    apply_style()
    fig, ax = new_fig("full", height_mm=100)          # "single" | "oneandhalf" | "full"
    ax.plot(...)
    save_fig(fig, "Figure_6_skill_comparison")        # writes .pdf (vector) and .png (600 dpi)

Replace existing  fig.savefig("x.png", dpi=...)  lines with  save_fig(fig, "x").
Check results:  python figure_style.py check <folder>
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
WIDTH_MM = {"single": 90, "oneandhalf": 140, "full": 190}
MIN_PX = {"single": 1063, "oneandhalf": 1654, "full": 2244}      # at 300 dpi
OUTDIR = Path("figures_journal")

def apply_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,           # embed fonts (journal requirement)
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "figure.dpi": 150,
    })

def new_fig(width="full", height_mm=100, **kw):
    """Figure at the exact journal width; returns (fig, ax). Pass nrows/ncols via kw."""
    fig, ax = plt.subplots(figsize=(WIDTH_MM[width] * MM, height_mm * MM), **kw)
    fig._jwidth = width
    return fig, ax

def save_fig(fig, name, outdir=None, formats=("pdf", "png")):
    out = Path(outdir) if outdir else OUTDIR
    out.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    if "png" in formats:
        from PIL import Image
        w = Image.open(out / f"{name}.png").size[0]
        need = MIN_PX[getattr(fig, "_jwidth", "single")]
        print(f"{name}.png  {w}px  ({'OK' if w >= need else 'BELOW journal minimum ' + str(need)})")

def check(folder):
    from PIL import Image
    for f in sorted(Path(folder).glob("*")):
        if f.suffix.lower() in (".pdf", ".eps", ".svg"): print(f"{f.name:28s} vector OK")
        elif f.suffix.lower() in (".png", ".tif", ".tiff", ".jpg"):
            w, h = Image.open(f).size
            print(f"{f.name:28s} {w}x{h}  " + ("OK full page" if w >= 2244 else "OK single column" if w >= 1063 else "TOO SMALL"))

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
    else:                       # self-test
        import numpy as np
        apply_style()
        fig, ax = new_fig("full", 80); x = np.linspace(0, 1, 50); ax.plot(x, x**2); ax.set_xlabel("x"); ax.set_ylabel("y")
        save_fig(fig, "selftest")
