"""
Visualize GT ERP depth as a 3D point cloud.

Given an ERP depth map (H x W float32) and its matching ERP RGB image,
unprojects each pixel to a 3D point assuming depth is RADIAL (euclidean)
distance along each ray -- the standard Habitat-Sim ERP depth convention.

Outputs, per frame, into out_erpdepth_vis/<scene>/<frame>/:
    - pointcloud.ply           (colored point cloud)
    - depth_hist.png           (depth distribution)
    - depth_colorized.png      (ERP depth colorized with 'turbo' cmap)
    - topdown.png              (top-down XZ projection of the point cloud)
    - side.png                 (side XY projection)

Two unprojection modes are produced for every frame:

    mode = 'radial'   : point = depth * ray_unit
        (assumes depth is euclidean distance along the ray)

    mode = 'cubemap'  : point = depth * ray_unit / max(|rx|, |ry|, |rz|)
        (assumes depth is cubemap planar depth -- the value a pinhole camera
         on the dominant cube face would record; this is what Habitat's
         EquirectangularSensor actually emits because it resamples from six
         pinhole face renders. Walls come out FLAT under this mode.)

Convention used:
    ERP pixel (u, v), 0 <= u < W, 0 <= v < H
    longitude  lon = (u + 0.5) / W * 2pi - pi       in [-pi, +pi]
    latitude   lat = pi/2 - (v + 0.5) / H * pi      in [+pi/2, -pi/2]
    ray        = ( cos(lat)*sin(lon),  sin(lat),  -cos(lat)*cos(lon) )
                  ^ Habitat: Y up, -Z forward, +X right
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_DATASET_ROOT = Path("/home/rvi-lab/workspace/sound-spaces/dataset_simplified")
OUT_ROOT = Path("/home/rvi-lab/workspace/utils/out_erpdepth_vis")


def build_ray_dirs(H: int, W: int) -> np.ndarray:
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    lon = (u + 0.5) / W * 2.0 * np.pi - np.pi
    lat = np.pi / 2.0 - (v + 0.5) / H * np.pi
    cl = np.cos(lat)
    dx = cl * np.sin(lon)
    dy = np.sin(lat)
    dz = -cl * np.cos(lon)
    return np.stack([dx, dy, dz], axis=-1)


def unproject(depth: np.ndarray, mode: str = 'radial') -> np.ndarray:
    H, W = depth.shape
    rays = build_ray_dirs(H, W)
    if mode == 'radial':
        return rays * depth[..., None]
    if mode == 'cubemap':
        max_comp = np.max(np.abs(rays), axis=-1, keepdims=True)
        max_comp = np.clip(max_comp, 1e-6, None)
        return rays * (depth[..., None] / max_comp)
    raise ValueError(f"unknown mode: {mode}")


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    assert points.shape == colors.shape and points.shape[1] == 3
    n = points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    verts = np.empty(n, dtype=[
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('r', 'u1'), ('g', 'u1'), ('b', 'u1'),
    ])
    verts['x'] = points[:, 0]
    verts['y'] = points[:, 1]
    verts['z'] = points[:, 2]
    verts['r'] = colors[:, 0]
    verts['g'] = colors[:, 1]
    verts['b'] = colors[:, 2]
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(verts.tobytes())


def save_depth_colorized(depth: np.ndarray, path: Path) -> None:
    valid = depth > 0
    vmax = np.percentile(depth[valid], 99) if valid.any() else 1.0
    norm = np.clip(depth / max(vmax, 1e-6), 0, 1)
    cmap = matplotlib.colormaps.get_cmap('turbo')
    rgba = cmap(norm)
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = 0
    Image.fromarray(rgb).save(path)


def save_depth_hist(depth: np.ndarray, path: Path) -> None:
    valid = depth[depth > 0]
    plt.figure(figsize=(8, 4))
    plt.hist(valid, bins=80, color='steelblue', edgecolor='black', alpha=0.8)
    plt.xlabel('Depth (m)')
    plt.ylabel('Pixel count')
    plt.title(f'Depth distribution (n={valid.size}, min={valid.min():.2f}, '
              f'med={np.median(valid):.2f}, max={valid.max():.2f})')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_projection(points: np.ndarray, colors: np.ndarray,
                    axes: tuple, title: str, path: Path,
                    stride: int = 4) -> None:
    ax_x, ax_y = axes
    pts = points[::stride]
    cols = colors[::stride] / 255.0
    plt.figure(figsize=(8, 8))
    plt.scatter(pts[:, ax_x], pts[:, ax_y], s=0.3, c=cols, marker='.')
    plt.scatter([0], [0], s=80, c='red', marker='x', label='camera')
    plt.gca().set_aspect('equal')
    plt.xlabel('XYZ'[ax_x])
    plt.ylabel('XYZ'[ax_y])
    plt.title(title)
    plt.legend(loc='upper right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def process_frame(scene_dir: Path, frame_idx: int, out_dir: Path,
                  max_depth: float = 20.0) -> None:
    idx_str = f"{frame_idx:03d}"
    depth_path = scene_dir / "erp_depth" / f"erp_depth_{idx_str}.npy"
    rgb_path = scene_dir / "erp_rgb" / f"erp_{idx_str}.png"
    if not depth_path.exists():
        raise FileNotFoundError(depth_path)
    if not rgb_path.exists():
        raise FileNotFoundError(rgb_path)

    depth = np.load(depth_path).astype(np.float32)
    rgb = np.array(Image.open(rgb_path).convert('RGB'))
    if rgb.shape[:2] != depth.shape:
        rgb = np.array(Image.fromarray(rgb).resize(
            (depth.shape[1], depth.shape[0]), Image.BILINEAR))

    out_dir.mkdir(parents=True, exist_ok=True)

    save_depth_colorized(depth, out_dir / "depth_colorized.png")
    save_depth_hist(depth, out_dir / "depth_hist.png")

    flat_col = rgb.reshape(-1, 3)
    flat_d = depth.reshape(-1)

    for mode in ('radial', 'cubemap'):
        points_hw = unproject(depth, mode=mode)
        flat_pts = points_hw.reshape(-1, 3)
        mask = (flat_d > 0) & (flat_d < max_depth) & np.isfinite(flat_pts).all(axis=1)
        pts = flat_pts[mask]
        cols = flat_col[mask]

        ply_path = out_dir / f"pointcloud_{mode}.ply"
        write_ply(ply_path, pts, cols)
        save_projection(pts, cols, axes=(0, 2),
                        title=f'Top-down X-Z [{mode}]',
                        path=out_dir / f"topdown_{mode}.png")
        save_projection(pts, cols, axes=(0, 1),
                        title=f'Side X-Y [{mode}]',
                        path=out_dir / f"side_{mode}.png")
        print(f"  frame {idx_str} [{mode}]: {pts.shape[0]:,} pts -> {ply_path.name}")


def pick_scene(dataset_root: Path, explicit: str | None) -> Path:
    if explicit:
        p = dataset_root / explicit
        if not p.is_dir():
            raise SystemExit(f"scene not found: {p}")
        return p
    for cand in sorted(dataset_root.iterdir()):
        if (cand / "erp_depth").is_dir() and (cand / "erp_rgb").is_dir():
            return cand
    raise SystemExit(f"no usable scene under {dataset_root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT),
                    help="Dataset root directory containing scene subfolders")
    ap.add_argument("--scene", default=None,
                    help="Scene ID under dataset root (default: first available)")
    ap.add_argument("--frames", type=int, nargs='+', default=[0, 4, 8],
                    help="Frame indices to process")
    ap.add_argument("--max-depth", type=float, default=20.0)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    scene_dir = pick_scene(dataset_root, args.scene)
    scene_out = OUT_ROOT / scene_dir.name
    scene_out.mkdir(parents=True, exist_ok=True)
    print(f"scene: {scene_dir}")
    print(f"out:   {scene_out}")

    for idx in args.frames:
        out_dir = scene_out / f"frame_{idx:03d}"
        try:
            process_frame(scene_dir, idx, out_dir, max_depth=args.max_depth)
        except FileNotFoundError as e:
            print(f"  skip frame {idx:03d}: missing {e}")

    print("done.")


if __name__ == "__main__":
    main()
