
import argparse
from pathlib import Path

import cartopy.io.shapereader as shpreader
import h5py
import numpy as np
import pandas as pd
import shapely
import torch
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

from model import HyperReConsIOP

ROOT = Path(__file__).resolve().parent
WAVELENGTHS = np.arange(400, 701, 1, dtype=float)
IDX_440 = int(np.argmin(np.abs(WAVELENGTHS - 440)))
BATCH_SIZE = 4096
SEED = 0

# Pixels with any of these Level-2 flags are excluded. Warning flags such as COASTZ, TURBIDW, MODGLINT
# and PRODWARN are not used: COASTZ alone is set for about 90% of the valid Lake Erie pixels.
MASK_FLAGS = ["ATMFAIL", "LAND", "HIGLINT", "HILT", "HISATZEN", "STRAYLIGHT", "CLDICE", "HISOLZEN",
              "LOWLW", "CHLFAIL", "NAVWARN", "NAVFAIL", "FILTER", "SEAICE", "ATMWARN", "MAXAERITER",
              "PRODFAIL"]


def read_pace_l2(nc_path):
    """Return wavelengths and line, pixel, lat, lon, Rrs of the quality-screened pixels."""
    with h5py.File(nc_path, "r") as f:
        geo, nav = f["geophysical_data"], f["navigation_data"]
        wavelength = geo["wavelength"][:].astype(float)
        rrs_ds, flag_ds = geo["Rrs"], geo["l2_flags"]
        raw = rrs_ds[:]
        attr = {k: rrs_ds.attrs[k][0] for k in ("scale_factor", "add_offset", "_FillValue", "valid_min", "valid_max")}
        flags = flag_ds[:].astype(np.int64)
        meanings = flag_ds.attrs["flag_meanings"]
        meanings = (meanings.decode() if isinstance(meanings, bytes) else meanings).split()
        bit = dict(zip(meanings, (int(m) for m in flag_ds.attrs["flag_masks"])))
        lat, lon = nav["latitude"][:], nav["longitude"][:]

    missing = [name for name in MASK_FLAGS if name not in bit]
    if missing:
        print(f"  warning: flags not found in this file: {missing}")
    bad_bits = 0
    for name in MASK_FLAGS:
        bad_bits |= bit.get(name, 0)

    ok = (raw != int(attr["_FillValue"])) & (raw >= int(attr["valid_min"])) & (raw <= int(attr["valid_max"]))
    keep = ok.all(axis=-1) & ((flags & bad_bits) == 0)
    line, pixel = np.nonzero(keep)
    rrs = raw[keep].astype(np.float32) * float(attr["scale_factor"]) + float(attr["add_offset"])
    # Rrs and coordinates are kept at 6 decimals, as in the processing used for the paper
    return wavelength, line, pixel, np.round(lat[keep], 6), np.round(lon[keep], 6), np.round(rrs.astype(float), 6)


def load_lake_erie():
    path = shpreader.natural_earth(resolution="10m", category="physical", name="lakes")
    for rec in shpreader.Reader(path).records():
        if rec.attributes.get("name") == "Lake Erie":
            return rec.geometry
    raise RuntimeError("Lake Erie not found in the Natural Earth lakes file")


def inside_lake(lake, lon, lat):
    x0, y0, x1, y1 = lake.bounds
    idx = np.nonzero((lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1))[0]
    return idx[shapely.contains(lake, shapely.points(lon[idx], lat[idx]))]


def interpolate_spectra(wavelength, rrs):
    """Interpolate to WAVELENGTHS (PCHIP) and smooth (Savitzky-Golay, window 11, order 3)."""
    order = np.argsort(wavelength)
    spectra = PchipInterpolator(wavelength[order], rrs[:, order], axis=1)(WAVELENGTHS)
    return np.round(savgol_filter(spectra, window_length=11, polyorder=3, axis=1), 6)


def repair_negative_bands(rrs):
    """Fill non-positive bands from the positive bands of the same pixel."""
    out, bad = rrs.copy(), rrs <= 0
    rows = np.nonzero(bad.any(axis=1))[0]
    for i in rows:
        good = ~bad[i]
        out[i, bad[i]] = np.interp(WAVELENGTHS[bad[i]], WAVELENGTHS[good], rrs[i, good]) if good.any() else 1e-6
    return out, len(rows)


def read_water(path):
    """Pure-water optical properties: first row wavelength (nm), second row value (m^-1)."""
    table = pd.read_csv(path, header=None).to_numpy(float)
    return torch.tensor(np.interp(WAVELENGTHS, table[0], table[1]), dtype=torch.float32).reshape(1, -1)


def load_model(checkpoint):
    if not Path(checkpoint).exists():
        raise SystemExit(f"Weights not found: {checkpoint} (they are not included in the repository, see README.md)")
    model = HyperReConsIOP(WAVELENGTHS)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model, rrs, awater, bbwater):
    torch.manual_seed(SEED)   # the latent vector is sampled; reseeding makes every scene reproducible
    out = {k: [] for k in ("chl", "tss", "aphy_440", "acdom_440", "anap_440")}
    for start in range(0, len(rrs), BATCH_SIZE):
        x = torch.tensor(np.log10(rrs[start:start + BATCH_SIZE]), dtype=torch.float32)
        y = model(x, awater.expand(len(x), -1), bbwater.expand(len(x), -1))
        for name in ("chl", "tss"):
            out[name].append(10 ** y[name])
        for name in ("aphy", "acdom", "anap"):
            out[f"{name}_440"].append(10 ** y[name][:, IDX_440])
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="Hyper-ReConsIOP inference for PACE-OCI Level-2 AOP files")
    ap.add_argument("--input", type=Path, default=ROOT / "pace", help="folder with .nc files (searched recursively)")
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "csv")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoint" / "hyper_reconsiop_erie.pth")
    args = ap.parse_args()

    nc_files = sorted(args.input.rglob("*.nc"))
    if not nc_files:
        raise SystemExit(f"No .nc files found in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)

    lake = load_lake_erie()
    model = load_model(args.checkpoint)
    awater = read_water(ROOT / "data" / "awater_400_700.csv")
    bbwater = read_water(ROOT / "data" / "bbwater_400_700.csv")

    for nc_path in nc_files:
        wavelength, line, pixel, lat, lon, rrs = read_pace_l2(nc_path)
        sel = inside_lake(lake, lon, lat)
        if len(sel) == 0:
            print(f"{nc_path.name}: no valid pixel in Lake Erie, skipped")
            continue
        spectra, n_repaired = repair_negative_bands(interpolate_spectra(wavelength, rrs[sel]))

        table = pd.DataFrame({"line": line[sel], "pixel": pixel[sel], "lat": lat[sel], "lon": lon[sel],
                              **predict(model, spectra, awater, bbwater)})
        table.to_csv(args.output / f"{nc_path.stem}.csv", index=False, float_format="%.6f")
        print(f"{nc_path.name}: {len(sel)} pixels, {n_repaired} with repaired bands")


if __name__ == "__main__":
    main()
