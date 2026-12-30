#!/usr/bin/env python3
"""Render an arbitrary rectilinear camera view from an equirectangular 360 image.

Coordinate convention:
  world +x = right at panorama center, +y = up, +z = forward at panorama center.
  yaw   > 0 turns the camera to the right.
  pitch > 0 looks up.
  roll  > 0 rotates the camera clockwise around its forward axis.
  
Given square pixels, horizontal FOV and output aspect ratio determine vertical FOV:
  f_px = (W / 2) / tan(hfov / 2)
  vfov = 2 * atan((H / 2) / f_px)
  W / H = tan(hfov / 2) / tan(vfov / 2)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def parse_aspect(s: str) -> float:
    s = s.strip()
    if ":" in s:
        a, b = s.split(":", 1)
        val = float(a) / float(b)
    else:
        val = float(s)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"invalid aspect ratio: {s!r}")
    return val


def derive_vfov(hfov_deg: float, width: int, height: int) -> float:
    if not (0 < hfov_deg < 180):
        raise ValueError("hfov must be in (0, 180) degrees")
    tan_h = math.tan(math.radians(hfov_deg) / 2)
    return math.degrees(2 * math.atan((height / width) * tan_h))


def derive_hfov(vfov_deg: float, width: int, height: int) -> float:
    if not (0 < vfov_deg < 180):
        raise ValueError("vfov must be in (0, 180) degrees")
    tan_v = math.tan(math.radians(vfov_deg) / 2)
    return math.degrees(2 * math.atan((width / height) * tan_v))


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


def render_view(
    src: np.ndarray,
    *,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    hfov_deg: float,
    width: int,
    height: int,
) -> np.ndarray:
    sh, sw = src.shape[:2]
    if abs(sw / sh - 2.0) > 0.01:
        raise ValueError(f"source must be 2:1 equirectangular, got {sw}x{sh}")

    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    u = np.arange(width, dtype=np.float64) + 0.5
    v = np.arange(height, dtype=np.float64) + 0.5
    xx, yy = np.meshgrid((u - width / 2.0) / f, -(v - height / 2.0) / f)
    zz = np.ones_like(xx)
    norm = np.sqrt(xx * xx + yy * yy + 1.0)
    dx_cam, dy_cam, dz_cam = xx / norm, yy / norm, zz / norm

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    # forward / right / up basis before roll
    forward = np.array([cp * sy, sp, cp * cy], dtype=np.float64)
    right0 = np.array([cy, 0.0, -sy], dtype=np.float64)
    up0 = np.cross(forward, right0)
    cr, sr = math.cos(roll), math.sin(roll)
    right = cr * right0 + sr * up0
    up = -sr * right0 + cr * up0

    dx = dx_cam * right[0] + dy_cam * up[0] + dz_cam * forward[0]
    dy = dx_cam * right[1] + dy_cam * up[1] + dz_cam * forward[1]
    dz = dx_cam * right[2] + dy_cam * up[2] + dz_cam * forward[2]
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    dx *= inv
    dy *= inv
    dz *= inv

    lon = np.arctan2(dx, dz)
    lat = np.arcsin(np.clip(dy, -1.0, 1.0))
    xs = (lon / (2 * np.pi) + 0.5) * sw - 0.5
    ys = (0.5 - lat / np.pi) * sh - 0.5
    return bilinear_sample(src, xs, ys)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="2:1 equirectangular source image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yaw", type=float, default=0.0, help="horizontal angle, + right (deg)")
    ap.add_argument("--pitch", type=float, default=0.0, help="elevation, + up (deg)")
    ap.add_argument("--roll", type=float, default=0.0, help="roll, + clockwise (deg)")
    ap.add_argument("--hfov", type=float, default=None, help="horizontal field of view (deg)")
    ap.add_argument("--vfov", type=float, default=None, help="vertical field of view (deg)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--aspect", default=None, help="e.g. 16:9, only used if --height is absent")
    args = ap.parse_args()

    if args.width <= 0:
        raise SystemExit("--width must be > 0")
    if args.height is None:
        aspect = parse_aspect(args.aspect or "16:9")
        height = max(1, round(args.width / aspect))
    else:
        if args.height <= 0:
            raise SystemExit("--height must be > 0")
        height = args.height
        if args.aspect is not None:
            aspect = parse_aspect(args.aspect)
            actual = args.width / height
            if abs(actual - aspect) / aspect > 0.005:
                raise SystemExit(
                    f"width/height ({actual:.4f}) does not match aspect {aspect:.4f}; "
                    "adjust dimensions or omit --aspect"
                )

    if args.hfov is None and args.vfov is None:
        raise SystemExit("specify one of --hfov or --vfov (aspect fixes the other)")
    if args.hfov is None:
        hfov = derive_hfov(args.vfov, args.width, height)
        vfov = args.vfov
    else:
        hfov = args.hfov
        vfov = derive_vfov(hfov, args.width, height)
        if args.vfov is not None:
            if abs(vfov - args.vfov) > 0.25:
                raise SystemExit(
                    f"aspect/FOV mismatch: hfov={hfov:.3f} with {args.width}x{height} "
                    f"gives vfov={vfov:.3f}, requested vfov={args.vfov:.3f}"
                )

    img = Image.open(args.input).convert("RGB")
    src = np.asarray(img)
    out = render_view(
        src,
        yaw_deg=args.yaw,
        pitch_deg=args.pitch,
        roll_deg=args.roll,
        hfov_deg=hfov,
        width=args.width,
        height=height,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(args.out)
    print(
        f"wrote {args.out} {args.width}x{height} aspect={args.width/height:.4f} "
        f"yaw={args.yaw} pitch={args.pitch} roll={args.roll} "
        f"hfov={hfov:.3f} vfov={vfov:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
