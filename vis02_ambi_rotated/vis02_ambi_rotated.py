"""
Canonical-frame ambisonic directional energy visualization.

Problem
-------
Habitat-Sim ambisonics are captured in the WORLD frame, while the ERP RGB /
ERP depth sensors are captured in the AGENT (listener) frame. When the
agent rotates (scenario 1: fixed non-identity yaw; scenario 4: yaw sweep),
the ambi field no longer aligns with the ERP grid — energy peaks end up
rotated relative to the geometry they should correspond to.

Fix: before computing any covariance / energy / depth-SH, rotate the raw
ambi IR around the vertical axis by the agent's yaw (read from the scene's
`metadata.json` quaternion) so the ambi field is expressed in the same
agent-centered frame as the ERP images. This generalises the FOA
`rotate_foa_to_canonical` wrapper to arbitrary yaw and arbitrary ACN order.

Per-ACN-channel rotation (yaw α around vertical):
    W   (ℓ=0):                           invariant
    Y_{ℓ, m=0}:                          invariant
    (Y_{ℓ,-|m|}, Y_{ℓ,+|m|}) pair mixes with R(m·α):
        Y'_{-m} = Y_{-m} cos(m·α) - Y_{+m} sin(m·α)
        Y'_{+m} = Y_{-m} sin(m·α) + Y_{+m} cos(m·α)
The sign convention matches the FOA wrapper: for agent yaw -π/2, this
maps (Y, X) -> (X, -Y), i.e. view_mod=1 of the 4-view cycle.

Styling differences from visualize_ambi_corrected.py
----------------------------------------------------
- depth-SH and ambi-energy contours share the same palette (Spectral)
- contour linewidth is increased for legibility
- raw depth background uses viridis (not turbo)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import math
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image

import torch
import torch_harmonics as th

from scipy.stats import pearsonr, spearmanr, wasserstein_distance
from scipy.spatial.distance import jensenshannon


# ============================================================
# Style
# ============================================================

CONTOUR_CMAP = 'Spectral'
DEPTH_BG_CMAP = 'viridis'
CONTOUR_LW = 4.0
CONTOUR_LEVELS = 10


# ============================================================
# Ambi yaw rotation (ACN, any order)
# ============================================================

def yaw_from_quat_wxyz(q) -> float:
    """Extract yaw around +Y axis from a unit quaternion [w, x, y, z].

    Assumes rotation is pure Y-axis (as produced by the scenario scripts
    via `quaternion.from_rotation_vector([0, θ, 0])`).
    """
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return 2.0 * math.atan2(y, w)


def yaw_rotate_ambi(ir: np.ndarray, yaw_rad: float, max_order: int) -> np.ndarray:
    """Rotate an ACN ambisonic IR around the vertical axis by `yaw_rad`.

    Sign convention: for yaw_rad = -π/2, the order-1 (Y, X) pair maps to
    (X, -Y), matching the `rotate_foa_to_canonical` wrapper used for the
    4-view SoundSpaces cycle.
    """
    if yaw_rad == 0.0:
        return ir
    out = ir.copy()
    for l in range(1, max_order + 1):
        base = l * (l + 1)  # index of (l, 0)
        for m in range(1, l + 1):
            i_neg = base - m   # (l, -m) channel
            i_pos = base + m   # (l, +m) channel
            c = math.cos(m * yaw_rad)
            s = math.sin(m * yaw_rad)
            Yn = ir[i_neg]
            Yp = ir[i_pos]
            out[i_neg] = Yn * c - Yp * s
            out[i_pos] = Yn * s + Yp * c
    return out


# ============================================================
# SH Basis
# ============================================================

def build_sh_basis(max_order: int, H: int, W: int) -> np.ndarray:
    """Real SH basis (H*W, n_ch) in ACN ordering via torch_harmonics."""
    lmax = mmax = max_order + 1
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    isht = th.InverseRealSHT(H, W, lmax=lmax, mmax=mmax,
                              grid="legendre-gauss").to(device)
    basis_list = []
    for l in range(max_order + 1):
        for m in range(-l, l + 1):
            e = torch.zeros(1, lmax, mmax, dtype=torch.complex64, device=device)
            if m == 0:
                e[0, l, 0] = 1.0
            elif m > 0:
                e[0, l, m] = 1.0
            else:
                e[0, l, -m] = 1j
            pat = isht(e)[0].detach().cpu().numpy()
            basis_list.append(pat.ravel())
    return np.stack(basis_list, axis=1)  # (H*W, n_ch)


# ============================================================
# Covariance-based energy map
# ============================================================

def compute_covariance(ir: np.ndarray, sr: int = 48000,
                       window_ms: Optional[Tuple[float, float]] = None) -> np.ndarray:
    if window_ms is not None:
        s0 = int(window_ms[0] * sr / 1000)
        s1 = int(window_ms[1] * sr / 1000)
        s1 = min(s1, ir.shape[1])
        ir_win = ir[:, s0:s1]
    else:
        ir_win = ir
    T = ir_win.shape[1]
    if T == 0:
        return np.zeros((ir.shape[0], ir.shape[0]))
    return (ir_win @ ir_win.T) / T


def energy_map_from_cov(R: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    BR = B @ R
    E = np.sum(BR * B, axis=1)
    return E.reshape(H, W)


def reconstruct_energy_map(ir: np.ndarray, B: np.ndarray, H: int, W: int,
                           sr: int = 48000,
                           window_ms: Optional[Tuple[float, float]] = None) -> np.ndarray:
    n_ch = B.shape[1]
    R = compute_covariance(ir[:n_ch], sr=sr, window_ms=window_ms)
    return energy_map_from_cov(R, B, H, W)


def reconstruct_energy_map_old(ir: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    n_ch = B.shape[1]
    rms = np.sqrt(np.mean(ir[:n_ch] ** 2, axis=1))
    return (B @ rms).reshape(H, W)


# ============================================================
# Depth SH fitting
# ============================================================

def fit_depth_sh(depth: np.ndarray, B: np.ndarray, H: int, W: int,
                 eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    f_flat = depth.astype(np.float64).ravel()
    basis_norm_sq = np.sum(B ** 2, axis=0) + eps
    coeffs = np.dot(f_flat, B) / basis_norm_sq
    return (B @ coeffs).reshape(H, W), coeffs


# ============================================================
# Histogram utilities
# ============================================================

def flatten_valid(arr):
    arr = np.asarray(arr, dtype=np.float32).ravel()
    return arr[np.isfinite(arr)]

def make_common_hist(x, y, bins=64):
    all_v = np.concatenate([x, y])
    vmin, vmax = float(all_v.min()), float(all_v.max())
    if math.isclose(vmin, vmax): vmax = vmin + 1e-6
    hx, edges = np.histogram(x, bins=bins, range=(vmin, vmax), density=False)
    hy, _ = np.histogram(y, bins=edges, density=False)
    return hx.astype(np.float64), hy.astype(np.float64), edges

def safe_corr(x, y):
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan'), float('nan')
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])

def hist_metrics(hx, hy):
    out = {}
    if np.std(hx) > 1e-12 and np.std(hy) > 1e-12:
        out["hist_pearson"] = float(pearsonr(hx, hy)[0])
        out["hist_spearman"] = float(spearmanr(hx, hy)[0])
    else:
        out["hist_pearson"] = float('nan')
        out["hist_spearman"] = float('nan')
    px = hx / (hx.sum() + 1e-12)
    py = hy / (hy.sum() + 1e-12)
    try: out["js_distance"] = float(jensenshannon(px, py))
    except: out["js_distance"] = float('nan')
    bin_idx = np.arange(len(hx), dtype=np.float64)
    try: out["hist_wasserstein"] = float(wasserstein_distance(bin_idx, bin_idx, px, py))
    except: out["hist_wasserstein"] = float('nan')
    return out

def analyze_frame(energy_map, depth_sh_map, bins=64):
    e = flatten_valid(energy_map)
    d = flatten_valid(depth_sh_map)
    n = min(len(e), len(d))
    if n == 0:
        raise ValueError("Empty")
    e, d = e[:n], d[:n]
    vp, vs = safe_corr(e, d)
    hx, hy, edges = make_common_hist(e, d, bins=bins)
    hm = hist_metrics(hx, hy)
    metrics = {"n_pixels": int(n), "value_pearson": vp, "value_spearman": vs, **hm}
    return metrics, hx, hy, edges


# ============================================================
# Rendering
# ============================================================

def render_overlay(bg_rgb, contour_data, az_deg, el_deg, extent_deg, title='',
                   cmap_contour=CONTOUR_CMAP, levels=CONTOUR_LEVELS,
                   linewidth=CONTOUR_LW,
                   bg_is_depth=False, depth_data=None, cmap_fill='inferno'):
    """Contour overlay on RGB or depth background."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

    if bg_is_depth and depth_data is not None:
        d_norm = depth_data / (np.nanmax(depth_data) + 1e-12)
        ax.imshow(cm.get_cmap(DEPTH_BG_CMAP)(d_norm)[..., :3],
                  extent=extent_deg, aspect='auto')
    elif bg_rgb is not None:
        ax.imshow(bg_rgb, extent=extent_deg, aspect='auto')
    else:
        ax.imshow(contour_data, extent=extent_deg, aspect='auto',
                  cmap=cmap_fill, origin='upper')

    ax.contour(az_deg, el_deg, contour_data, levels=levels,
               cmap=cmap_contour, linewidths=linewidth)

    ax.set_title(title, fontsize=11, fontweight='bold', color='white',
                 bbox=dict(facecolor='black', alpha=0.6, pad=4))
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=0.93, bottom=0)
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)
    img = Image.fromarray(buf[..., :3])
    plt.close(fig)
    return img


def render_filled_map(data_2d, az_deg, el_deg, extent_deg, title='',
                      cmap='inferno', symmetric=False):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    if symmetric:
        vmax = np.nanmax(np.abs(data_2d))
        im = ax.imshow(data_2d, extent=extent_deg, aspect='auto',
                       cmap='RdBu_r', origin='upper', vmin=-vmax, vmax=vmax)
    else:
        im = ax.imshow(data_2d, extent=extent_deg, aspect='auto',
                       cmap=cmap, origin='upper')
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    ax.set_title(title, fontsize=11, fontweight='bold', color='white',
                 bbox=dict(facecolor='black', alpha=0.6, pad=4))
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=0.93, bottom=0)
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)
    img = Image.fromarray(buf[..., :3])
    plt.close(fig)
    return img


def plot_histogram(hx, hy, edges, metrics, title, out_path):
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.4
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.bar(centers - width/2, hx, width=width, alpha=0.7, label='Early Energy', color='steelblue')
    ax.bar(centers + width/2, hy, width=width, alpha=0.7, label='Depth SH', color='coral')
    ax.set_xlabel("Value"); ax.set_ylabel("Count")
    ax.set_title(f"Histogram — {title}"); ax.legend(fontsize=9)

    ax = axes[1]
    pe = hx / (hx.sum() + 1e-12)
    pd = hy / (hy.sum() + 1e-12)
    ax.plot(centers, pe, '-o', ms=3, label='Early Energy', color='steelblue')
    ax.plot(centers, pd, '-s', ms=3, label='Depth SH', color='coral')
    ax.fill_between(centers, pe, alpha=0.2, color='steelblue')
    ax.fill_between(centers, pd, alpha=0.2, color='coral')
    ax.set_xlabel("Value"); ax.set_ylabel("Probability")
    ax.set_title("Density"); ax.legend(fontsize=9)

    ax = axes[2]; ax.axis('off')
    lines = [
        f"Pixels:        {metrics.get('n_pixels','N/A')}",
        "", "--- Pixel-level ---",
        f"Pearson r:     {metrics.get('value_pearson',float('nan')):.4f}",
        f"Spearman rho:  {metrics.get('value_spearman',float('nan')):.4f}",
        "", "--- Histogram ---",
        f"Hist Pearson:  {metrics.get('hist_pearson',float('nan')):.4f}",
        f"Hist Spearman: {metrics.get('hist_spearman',float('nan')):.4f}",
        f"JS Distance:   {metrics.get('js_distance',float('nan')):.4f}",
        f"Wasserstein:   {metrics.get('hist_wasserstein',float('nan')):.4f}",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=10, fontfamily='monospace', verticalalignment='top',
            bbox=dict(facecolor='lightyellow', alpha=0.8, pad=8))
    ax.set_title("Metrics")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return Image.open(out_path)


def hconcat(imgs):
    h = min(im.height for im in imgs)
    resized = [im.resize((int(im.width * h / im.height), h), Image.LANCZOS) for im in imgs]
    total_w = sum(im.width for im in resized)
    out = Image.new('RGB', (total_w, h))
    x = 0
    for im in resized:
        out.paste(im, (x, 0)); x += im.width
    return out

def vconcat(imgs):
    w = max(im.width for im in imgs)
    resized = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in imgs]
    total_h = sum(im.height for im in resized)
    out = Image.new('RGB', (w, total_h))
    y = 0
    for im in resized:
        out.paste(im, (0, y)); y += im.height
    return out


# ============================================================
# Scene discovery
# ============================================================

def discover_scenes(base: Path, prefer_order: int = None):
    results = []
    # Check orders from highest to lowest; stop at the first found.
    search_orders = [prefer_order] if prefer_order else [9, 7, 5, 3, 1]
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        for order in search_orders:
            ambi_dir = f'ambi{order}_npy'
            if (d / ambi_dir).is_dir():
                results.append((d, order, ambi_dir))
                break
    return results

def discover_frames(scene_dir, ambi_dir_name, order):
    ambi_dir = scene_dir / ambi_dir_name
    originals = sorted(ambi_dir.glob(f'ambi{order}_*_original.npy'))
    frames = []
    for p in originals:
        fidx = int(p.stem.split('_')[1])
        tag = f'{fidx:03d}'
        rgb_path = scene_dir / 'erp_rgb' / f'erp_{tag}.png'
        depth_path = scene_dir / 'erp_depth' / f'erp_depth_{tag}.npy'
        if rgb_path.exists() and depth_path.exists():
            frames.append((fidx, p, rgb_path, depth_path))
    return frames


def load_metadata_by_step(scene_dir: Path):
    meta_path = scene_dir / 'metadata.json'
    if not meta_path.exists():
        return {}
    with open(meta_path) as f:
        records = json.load(f)
    return {int(r['step_idx']): r for r in records}


# ============================================================
# Process one scene
# ============================================================

def process_scene(scene_dir, data_order, viz_order, ambi_dir_name, out_scene,
                  B, H, W, az_deg, el_deg, extent_deg,
                  stride, max_frames, bins, sr, early_ms, mid_ms):

    scene_name = scene_dir.name
    frames = discover_frames(scene_dir, ambi_dir_name, data_order)
    frames = frames[::stride]
    if max_frames:
        frames = frames[:max_frames]

    if not frames:
        print(f"  [SKIP] {scene_name}: no valid frames")
        return []

    meta_by_step = load_metadata_by_step(scene_dir)

    dirs = {}
    for name in ['3_early_energy_rgb', '4_early_energy_depth',
                  '5_mid_energy_rgb', '6_mid_energy_depth',
                  '9_sh_depth_rgb', '10_sh_depth_depth',
                  '12_merged']:
        dirs[name] = out_scene / name
        dirs[name].mkdir(parents=True, exist_ok=True)

    merged_imgs = []

    for i, (fidx, ambi_path, rgb_path, depth_path) in enumerate(frames):
        tag = f'{fidx:03d}'

        ir_raw = np.load(ambi_path).astype(np.float64)
        bg_rgb = np.array(Image.open(rgb_path))[..., :3]
        erp_depth = np.load(depth_path)

        # ── Canonical-frame rotation ──
        meta = meta_by_step.get(fidx, None)
        if meta is not None and 'rotation' in meta:
            yaw_rad = yaw_from_quat_wxyz(meta['rotation'])
        else:
            yaw_rad = 0.0
        ir = yaw_rotate_ambi(ir_raw, yaw_rad, viz_order)
        yaw_deg = math.degrees(yaw_rad)

        # ── Energy maps (only what we need) ──
        E_early = reconstruct_energy_map(ir, B, H, W, sr=sr,
                                          window_ms=(0, early_ms))
        E_mid = reconstruct_energy_map(ir, B, H, W, sr=sr,
                                        window_ms=(early_ms, mid_ms))

        depth_sh, _ = fit_depth_sh(erp_depth, B, H, W)

        yaw_tag = f'yaw={yaw_deg:+.1f}°'

        # (3-4) Early energy on RGB & Depth
        img_early_rgb = render_overlay(
            bg_rgb, E_early, az_deg, el_deg, extent_deg,
            title=f'Early ({early_ms}ms) Energy — {scene_name}/{tag} ({yaw_tag})')
        img_early_depth = render_overlay(
            None, E_early, az_deg, el_deg, extent_deg,
            title=f'Early ({early_ms}ms) on Depth — {scene_name}/{tag} ({yaw_tag})',
            bg_is_depth=True, depth_data=erp_depth)
        img_early_rgb.save(dirs['3_early_energy_rgb'] / f'{tag}.png')
        img_early_depth.save(dirs['4_early_energy_depth'] / f'{tag}.png')

        # (5-6) Middle window energy on RGB & Depth
        img_mid_rgb = render_overlay(
            bg_rgb, E_mid, az_deg, el_deg, extent_deg,
            title=f'Mid ({early_ms}-{mid_ms}ms) Energy — {scene_name}/{tag} ({yaw_tag})')
        img_mid_depth = render_overlay(
            None, E_mid, az_deg, el_deg, extent_deg,
            title=f'Mid ({early_ms}-{mid_ms}ms) on Depth — {scene_name}/{tag} ({yaw_tag})',
            bg_is_depth=True, depth_data=erp_depth)
        img_mid_rgb.save(dirs['5_mid_energy_rgb'] / f'{tag}.png')
        img_mid_depth.save(dirs['6_mid_energy_depth'] / f'{tag}.png')

        # (9-10) Depth SH — same palette as ambi energy (Spectral contours)
        img_sh_rgb = render_overlay(
            bg_rgb, depth_sh, az_deg, el_deg, extent_deg,
            title=f'Depth SH(order{viz_order}) — {scene_name}/{tag}')
        img_sh_depth = render_overlay(
            None, depth_sh, az_deg, el_deg, extent_deg,
            title=f'Depth SH on Depth — {scene_name}/{tag}',
            bg_is_depth=True, depth_data=erp_depth)
        img_sh_rgb.save(dirs['9_sh_depth_rgb'] / f'{tag}.png')
        img_sh_depth.save(dirs['10_sh_depth_depth'] / f'{tag}.png')

        # (12) Merged strip of the retained panels
        row1 = hconcat([img_early_rgb, img_early_depth])   # 3, 4
        row2 = hconcat([img_mid_rgb, img_mid_depth])       # 5, 6
        row3 = hconcat([img_sh_rgb, img_sh_depth])         # 9, 10
        merged = vconcat([row1, row2, row3])
        merged.save(dirs['12_merged'] / f'{tag}.png')
        merged_imgs.append(merged)

        print(f"    [{i+1}/{len(frames)}] {tag}  yaw={yaw_deg:+.2f}°  "
              f"E_early=[{E_early.min():.2e},{E_early.max():.2e}]  "
              f"E_mid=[{E_mid.min():.2e},{E_mid.max():.2e}]")

    if merged_imgs:
        stacked = vconcat(merged_imgs)
        stacked.save(out_scene / '_stacked_all.png')
        print(f"  -> {out_scene / '_stacked_all.png'}")

    return merged_imgs


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Canonical-frame ambisonic energy + depth SH visualization")
    parser.add_argument("--base", type=str, nargs='+', required=True)
    parser.add_argument("--out_dir", type=str,
                        default=str(Path(__file__).resolve().parent / 'out'))
    parser.add_argument("--out_suffix", type=str, default='_rotated')
    parser.add_argument("--force_order", type=int, default=None,
                        help="Override SH order (e.g. 1 for FOA-only visualisation "
                             "even when ambi3 data is present).")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--sr", type=int, default=48000)
    parser.add_argument("--early_ms", type=float, default=20.0)
    parser.add_argument("--mid_ms", type=float, default=80.0,
                        help="End of middle window (after early_ms, before late tail)")
    parser.add_argument("--erp_h", type=int, default=512)
    parser.add_argument("--erp_w", type=int, default=1024)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    H, W = args.erp_h, args.erp_w

    az_deg = np.linspace(-180, 180, W)
    el_deg = np.linspace(90, -90, H)
    extent_deg = [-180, 180, -90, 90]

    # viz_order: SH order used for basis / energy / rotation.
    # data_order: the order of IR files on disk (governs discovery).
    all_scenes = []
    for base_str in args.base:
        base = Path(base_str)
        scenes = discover_scenes(base, prefer_order=args.force_order)
        print(f"Found {len(scenes)} scene(s) under {base.name}")
        for s, data_order, a in scenes:
            viz_order = args.force_order if args.force_order is not None else data_order
            all_scenes.append((s, data_order, viz_order, a, base.name))

    if not all_scenes:
        print("No scenes found.")
        return

    orders_needed = set(v for _, _, v, _, _ in all_scenes)
    basis_cache = {}
    for order in sorted(orders_needed):
        n_ch = (order + 1) ** 2
        print(f"Building SH basis (order {order}, {n_ch} ch) for {H}x{W} ...")
        basis_cache[order] = build_sh_basis(order, H, W)
        print(f"  shape: {basis_cache[order].shape}")

    for si, (scene_dir, data_order, viz_order, ambi_dir_name, scenario_tag) in enumerate(all_scenes):
        scene_name = scene_dir.name
        out_tag = scenario_tag.replace('dataset_', '') + args.out_suffix
        print(f"\n[{si+1}/{len(all_scenes)}] === {scenario_tag}/{scene_name} "
              f"(data order {data_order} → viz order {viz_order}) "
              f"→ out/{out_tag}/{scene_name} ===")

        out_scene = out_root / out_tag / scene_name
        B = basis_cache[viz_order]

        process_scene(scene_dir, data_order, viz_order, ambi_dir_name, out_scene,
                      B, H, W, az_deg, el_deg, extent_deg,
                      args.stride, args.max_frames, args.bins,
                      args.sr, args.early_ms, args.mid_ms)

    print(f"\nAll outputs: {out_root.resolve()}")


if __name__ == '__main__':
    main()
