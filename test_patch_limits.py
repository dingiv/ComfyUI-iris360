#!/usr/bin/env python3
"""Accuracy/limit tests for the four-parameter equirectangular lat/lon patch extractor."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_latlon_patch import extract_quad  # noqa: E402

W, H = 3200, 1600
src = np.zeros((H, W, 3), dtype=np.uint8)


def expect_error(lon: float, lat: float, w: int, h: int, needle: str) -> None:
    try:
        extract_quad(src, lon, lat, w, h)
    except ValueError as exc:
        if needle not in str(exc):
            raise AssertionError(f"expected {needle!r} in error, got {exc!r}") from exc
        print(f"PASS reject ({needle}): {exc}")
        return
    raise AssertionError(f"expected ValueError containing {needle!r} for lat={lat} h={h}")


def main() -> int:
    # Geometry: 1 px = 0.1125 deg on both axes for 3200x1600.
    out, info = extract_quad(src, -10.0, 0.0, 1000, 563)
    assert out.shape == (563, 1000, 3)
    assert math.isclose(info["dlon_deg"], 112.5, abs_tol=1e-9)
    assert math.isclose(info["dlat_deg"], 63.3375, abs_tol=1e-9)
    assert math.isclose(info["lat_top_deg"], 31.66875, abs_tol=1e-9)
    assert math.isclose(info["lat_bottom_deg"], -31.66875, abs_tol=1e-9)
    assert math.isclose(info["north_pole_clearance_deg"], 58.33125, abs_tol=1e-9)
    assert math.isclose(info["south_pole_clearance_deg"], 58.33125, abs_tol=1e-9)
    print("PASS geometry 3200x1600: 1000x563 px -> 112.5 x 63.3375 deg")

    # Crossing / touching north pole: dlat/2 = 31.66875 deg.
    expect_error(0.0, 80.0, 1000, 563, "north pole")
    expect_error(0.0, 90.0 - 63.3375 / 2.0, 1000, 563, "north pole")

    # Crossing / touching south pole.
    expect_error(0.0, -80.0, 1000, 563, "south pole")
    expect_error(0.0, -90.0 + 63.3375 / 2.0, 1000, 563, "south pole")

    # Just inside both poles is valid.
    out, info = extract_quad(src, 0.0, 58.0, 1000, 563)
    assert info["lat_top_deg"] < 90.0 and info["lat_bottom_deg"] > -90.0
    assert out.shape == (563, 1000, 3)
    print(
        "PASS near-pole valid: lat=58, height=563 -> "
        f"range [{info['lat_bottom_deg']:.4f}, {info['lat_top_deg']:.4f}]"
    )

    # Span limits.
    expect_error(0.0, 0.0, 3201, 563, "360 deg")
    expect_error(0.0, 0.0, 1000, 1601, "180 deg")

    # Full 360 longitude at equator is valid (horizontal wrap).
    out, info = extract_quad(src, 180.0, 0.0, 3200, 563)
    assert out.shape == (563, 3200, 3)
    assert math.isclose(info["dlon_deg"], 360.0, abs_tol=1e-9)
    print("PASS full 360 longitude at lat=0, with wrap")

    # Non-square source must be rejected, not silently interpreted.
    try:
        extract_quad(np.zeros((1000, 1000, 3), dtype=np.uint8), 0.0, 0.0, 100, 100)
    except ValueError as exc:
        assert "2:1" in str(exc)
        print(f"PASS reject non-2:1 source: {exc}")
    else:
        raise AssertionError("non-2:1 source was accepted")

    print("ALL LIMIT/ACCURACY TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
