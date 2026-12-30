#!/usr/bin/env python3
"""Extract a spherical lat/lon quad from an equirectangular 2:1 panorama.

Four parameters:
  --lon          center longitude in degrees (0 = source image center, east/right positive)
  --lat          center latitude in degrees (0 = horizon, north/up positive)
  --width-px     horizontal span in pixels of the 2:1 source (3200 px = 360 deg for a 3200 source)
  --height-px    vertical span in pixels of the 2:1 source (1600 px = 180 deg for a 1600 source)

The quad is bounded by longitudes lon +/- dlon/2 and latitudes lat +/- dlat/2.
Output is the lat/lon quad flattened to a W x H rectangular image by uniform longitude/latitude
mapping (a local unwrap of the equirectangular source, not a rectilinear pinhole projection).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def bilinear_sample(src: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = src.shape[:2]
    xs = np.mod(xs, w)
    ys = np.clip(ys, 0, h - 1)
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = (x0 + 1) % w
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xs - x0)[..., None]
    fy = (ys - y0)[..., None]
    c00 = src[y0, x0].astype(np.float32)
    c10 = src[y0, x1].astype(np.float32)
    c01 = src[y1, x0].astype(np.float32)
    c11 = src[y1, x1].astype(np.float32)
    top = c00 * (1 - fx) + c10 * fx
    bot = c01 * (1 - fx) + c11 * fx
    return np.clip(np.rint(top * (1 - fy) + bot * fy), 0, 255).astype(np.uint8)


def extract_quad(
    src: np.ndarray,
    lon_deg: float,
    lat_deg: float,
    width_px: int,
    height_px: int,
) -> tuple[np.ndarray, dict]:
    sh, sw = src.shape[:2]
    if abs(sw / sh - 2.0) > 0.01:
        raise ValueError(f"source must be 2:1 equirectangular, got {sw}x{sh}")
    if not (-90 <= lat_deg <= 90):
        raise ValueError("latitude must be in [-90, 90]")
    if width_px <= 0 or height_px <= 0:
        raise ValueError("width_px and height_px must be positive")

    dlon = 360.0 * width_px / sw
    dlat = 180.0 * height_px / sh
    if dlon > 360.0 + 1e-9:
        raise ValueError(f"width_px spans {dlon:.3f} deg > 360 deg")
    if dlat > 180.0 + 1e-9:
        raise ValueError(f"height_px spans {dlat:.3f} deg > 180 deg")
    lat_top = lat_deg + dlat / 2.0
    lat_bottom = lat_deg - dlat / 2.0
    # A pole cannot be inside or on the boundary of the rectangular lat/lon patch.
    # Touching a pole makes the top/bottom edge degenerate (all longitudes meet),
    # so require a strictly positive margin.
    eps = 1e-7
    if lat_top >= 90.0 - eps:
        raise ValueError(
            f"north pole crossed/touched: quad latitude range "
            f"[{lat_bottom:.6f}, {lat_top:.6f}] must stay strictly below 90 deg; "
            f"reduce height_px or move center latitude south"
        )
    if lat_bottom <= -90.0 + eps:
        raise ValueError(
            f"south pole crossed/touched: quad latitude range "
            f"[{lat_bottom:.6f}, {lat_top:.6f}] must stay strictly above -90 deg; "
            f"reduce height_px or move center latitude north"
        )

    u = (np.arange(width_px, dtype=np.float64) + 0.5) / width_px
    v = (np.arange(height_px, dtype=np.float64) + 0.5) / height_px
    # output pixel centers -> target longitude/latitude
    lons = lon_deg - dlon / 2.0 + u * dlon
    lats = lat_top - v * dlat
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    xs = (lon_grid / 360.0 + 0.5) * sw - 0.5
    ys = (0.5 - lat_grid / 180.0) * sh - 0.5
    out = bilinear_sample(src, xs, ys)

    info = {
        "center_lon_deg": lon_deg,
        "center_lat_deg": lat_deg,
        "width_px": width_px,
        "height_px": height_px,
        "source_size": [sw, sh],
        "dlon_deg": dlon,
        "dlat_deg": dlat,
        "lon_left_deg": lon_deg - dlon / 2.0,
        "lon_right_deg": lon_deg + dlon / 2.0,
        "lat_top_deg": lat_top,
        "lat_bottom_deg": lat_bottom,
        "north_pole_clearance_deg": 90.0 - lat_top,
        "south_pole_clearance_deg": lat_bottom + 90.0,
        "corners_lon_lat_deg": {
            "top_left": [lon_deg - dlon / 2.0, lat_top],
            "top_right": [lon_deg + dlon / 2.0, lat_top],
            "bottom_left": [lon_deg - dlon / 2.0, lat_bottom],
            "bottom_right": [lon_deg + dlon / 2.0, lat_bottom],
        },
        "center_lat_small_circle_scale_cos": math.cos(math.radians(lat_deg)),
    }
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lon", type=float, required=True, help="center longitude (deg)")
    ap.add_argument("--lat", type=float, required=True, help="center latitude (deg)")
    ap.add_argument("--width-px", type=int, required=True, help="longitude span in source pixels")
    ap.add_argument("--height-px", type=int, required=True, help="latitude span in source pixels")
    args = ap.parse_args()

    src = np.asarray(Image.open(args.input).convert("RGB"))
    try:
        out, info = extract_quad(src, args.lon, args.lat, args.width_px, args.height_px)
    except ValueError as exc:
        raise SystemExit(f"rejected: {exc}") from None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(args.out)
    print(f"wrote {args.out} {out.shape[1]}x{out.shape[0]}")
    for k, v in info.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
