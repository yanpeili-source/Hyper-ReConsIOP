
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from inference_for_PACE import ROOT, load_lake_erie

# column: (vmin, vmax, tick step, color bar label)
PARAMS = {
    "acdom_440": (0.0, 0.7, 0.1, r"$a_{\mathrm{CDOM}}$(440)" + "\n" + r"(m$^{-1}$)"),
    "anap_440":  (0.0, 0.1, 0.02, r"$a_{\mathrm{NAP}}$(440)" + "\n" + r"(m$^{-1}$)"),
    "aphy_440":  (0.0, 0.6, 0.1, r"$a_{\mathrm{phy}}$(440)" + "\n" + r"(m$^{-1}$)"),
    "chl":       (0.0, 10.0, 2.0, "Chl-a\n" + r"(mg m$^{-3}$)"),
    "tss":       (0.0, 6.0, 1.0, "TSS\n" + r"(g m$^{-3}$)"),
}
CMAP = "jet"
RESOLUTION_M = 1000
MAX_DIST_DEG = 0.06
MARGIN_DEG = 0.1

# figure layout in inches; three scenes give a 7.16-inch (two-column) figure
PANEL_W = (7.16 - 0.52 - 0.62 - 2 * 0.07) / 3
LEFT, RIGHT, TOP, BOTTOM = 0.52, 0.62, 0.22, 0.42
GAP, CB_W, CB_PAD = 0.07, 0.09, 0.05

plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})


def load_basemap(path, bbox):
    """Read the RGB basemap and crop it to bbox = (lon0, lon1, lat0, lat1)."""
    with rasterio.open(path) as ds:
        rgb = np.moveaxis(ds.read([1, 2, 3]), 0, -1)
        b = ds.bounds
    h, w = rgb.shape[:2]
    col = [int((x - b.left) / (b.right - b.left) * w) for x in bbox[:2]]
    row = [int((b.top - y) / (b.top - b.bottom) * h) for y in (bbox[3], bbox[2])]
    return rgb[max(row[0], 0):min(row[1], h), max(col[0], 0):min(col[1], w)]


def make_grid(bbox):
    res_lat = RESOLUTION_M / 111000
    res_lon = RESOLUTION_M / (111000 * np.cos(np.radians((bbox[2] + bbox[3]) / 2)))
    return np.meshgrid(np.arange(bbox[0], bbox[1], res_lon), np.arange(bbox[2], bbox[3], res_lat))


def grid_scene(df, mesh):
    """Return {parameter: 2-D grid} for one scene."""
    lonlat = df[["lon", "lat"]].to_numpy()
    dist, _ = cKDTree(lonlat).query(np.column_stack([mesh[0].ravel(), mesh[1].ravel()]))
    blank = (dist > MAX_DIST_DEG).reshape(mesh[0].shape)
    # all parameters share the same pixels, so they are interpolated in one call
    grid = griddata(lonlat, df[list(PARAMS)].to_numpy(), mesh, method="linear")
    return {p: np.where(blank, np.nan, grid[..., i]) for i, p in enumerate(PARAMS)}


def scene_date(name):
    m = re.search(r"PACE_OCI\.(\d{4})(\d{2})(\d{2})T", name)
    return "-".join(m.groups()) if m else name


def main():
    ap = argparse.ArgumentParser(description="Maps of the Hyper-ReConsIOP retrievals over Lake Erie")
    ap.add_argument("--input", type=Path, default=ROOT / "results" / "csv", help="folder with the inference CSV files")
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "erie_maps.png")
    ap.add_argument("--basemap", type=Path, default=ROOT / "data" / "great_lakes_basemap.tif")
    args = ap.parse_args()

    csv_files = sorted(args.input.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No CSV files found in {args.input}; run inference_for_PACE.py first")

    x0, y0, x1, y1 = load_lake_erie().bounds
    bbox = (x0 - MARGIN_DEG, x1 + MARGIN_DEG, y0 - MARGIN_DEG, y1 + MARGIN_DEG)
    basemap, mesh = load_basemap(args.basemap, bbox), make_grid(bbox)
    grids = [grid_scene(pd.read_csv(f), mesh) for f in csv_files]

    n_col, n_row = len(csv_files), len(PARAMS)
    panel_h = PANEL_W * (bbox[3] - bbox[2]) / (bbox[1] - bbox[0])
    map_w = n_col * PANEL_W + (n_col - 1) * GAP
    fig_w = LEFT + map_w + RIGHT
    fig_h = TOP + n_row * panel_h + (n_row - 1) * GAP + BOTTOM
    fig = plt.figure(figsize=(fig_w, fig_h))

    for r, (p, (vmin, vmax, step, label)) in enumerate(PARAMS.items()):
        bottom = BOTTOM + (n_row - 1 - r) * (panel_h + GAP)
        for c, (path, grid) in enumerate(zip(csv_files, grids)):
            left = LEFT + c * (PANEL_W + GAP)
            ax = fig.add_axes([left / fig_w, bottom / fig_h, PANEL_W / fig_w, panel_h / fig_h])
            ax.imshow(basemap, extent=bbox, origin="upper", aspect="auto")
            im = ax.imshow(grid[p], extent=bbox, origin="lower", aspect="auto", cmap=CMAP, vmin=vmin, vmax=vmax)
            ax.set_xlim(bbox[:2]); ax.set_ylim(bbox[2:])
            ax.set_xticks([-83, -82, -81, -80, -79]); ax.set_yticks([41.5, 42.0, 42.5])
            ax.tick_params(length=2, pad=1.5)
            if r < n_row - 1:
                ax.set_xticklabels([])
            if c > 0:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(scene_date(path.name), pad=2, fontweight="bold")
            if c == 0:
                ax.text(0.015, 0.95, f"({chr(97 + r)})", transform=ax.transAxes, color="white", fontsize=9,
                        fontweight="bold", va="top", path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
        cax = fig.add_axes([(LEFT + map_w + CB_PAD) / fig_w, bottom / fig_h, CB_W / fig_w, panel_h / fig_h])
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks(np.round(np.arange(vmin, vmax + step / 2, step), 6))
        cb.ax.tick_params(length=2, pad=1.5)
        cb.set_label(label, labelpad=3, fontsize=7.5, linespacing=1.0)

    fig.text((LEFT + map_w / 2) / fig_w, 0.04 / fig_h, "Longitude", ha="center", va="bottom")
    fig.text(0.04 / fig_w, (BOTTOM + (fig_h - TOP - BOTTOM) / 2) / fig_h, "Latitude", rotation=90, ha="left", va="center")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=400, bbox_inches="tight", pad_inches=0.02)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
