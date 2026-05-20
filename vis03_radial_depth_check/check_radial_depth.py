"""
Read erp_depth and erp_depth_radial, raycast both to 3D, save as .ply.

Usage:
    python check_radial_depth.py \
        --erp_depth erp_depth.npy \
        --erp_depth_radial erp_depth_radial.npy \
        --rgb erp_rgb.png
"""

import argparse
import numpy as np
from pathlib import Path
from PIL import Image


def build_rays(H, W):
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    lon = (u + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (v + 0.5) / H * np.pi
    cl = np.cos(lat)
    return np.stack([cl * np.sin(lon), np.sin(lat), -cl * np.cos(lon)], axis=-1)


def save_ply(path, depth, rays, colors=None, step=2):
    pts = (depth[..., None] * rays)[::step, ::step].reshape(-1, 3)
    if colors is not None:
        cols = colors[::step, ::step].reshape(-1, 3)
    else:
        cols = np.full_like(pts, 200, dtype=np.uint8)
    ok = np.isfinite(pts).all(1) & (np.abs(pts).max(1) > 1e-6)
    pts, cols = pts[ok], cols[ok]
    with open(path, 'w') as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
                f"property float x\nproperty float y\nproperty float z\n"
                f"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"end_header\n")
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
    print(f"  {path.name}: {len(pts)} pts")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--erp_depth", required=True)
    p.add_argument("--erp_depth_radial", required=True)
    p.add_argument("--rgb", default=None)
    p.add_argument("--out_dir", default=".")
    p.add_argument("--step", type=int, default=2)
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d_raw = np.load(a.erp_depth).astype(np.float32)
    d_rad = np.load(a.erp_depth_radial).astype(np.float32)
    rays = build_rays(*d_raw.shape)
    colors = np.array(Image.open(a.rgb))[..., :3] if a.rgb else None

    print(f"erp_depth:        range [{d_raw.min():.3f}, {d_raw.max():.3f}]")
    print(f"erp_depth_radial: range [{d_rad[d_rad>0].min():.3f}, {d_rad.max():.3f}]")

    save_ply(out / "erp_depth.ply", d_raw, rays, colors, a.step)
    save_ply(out / "erp_depth_radial.ply", d_rad, rays, colors, a.step)
    print("done")


if __name__ == "__main__":
    main()
