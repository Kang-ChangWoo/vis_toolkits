"""
Corrected ambisonic directional energy visualization for co-located
source/receiver reverberant-field analysis.

Key difference from visualize_ambi_depth_hist.py:
  OLD (wrong): rms_per_channel → linear project onto SH → energy map
  NEW (correct): reconstruct pressure p(Ω,t) = Σ b_n(t) Y_n(Ω),
                 then E(Ω) = <p(Ω,t)²>_t = y(Ω)ᵀ R y(Ω)
                 where R = (1/T) b(t) b(t)ᵀ is the covariance matrix.

Produces per scene, per frame:
  (1) Full-IR energy map overlaid on RGB & Depth
  (2) Early-window energy map (first N ms) overlaid on RGB & Depth
  (3) Late-window energy map (after N ms) overlaid on RGB & Depth
  (4) Difference map (early − late, normalised) on RGB
  (5) SH-fitted depth overlaid on RGB & Depth
  (6) Histogram: early energy vs depth SH
  (7) Merged vertical strip

Usage:
  conda run -n ss_v2 python visualize_ambi_corrected.py \
      --base /home/rvi-lab/workspace/sound-spaces/dataset_scenario_1_renew \
             /home/rvi-lab/workspace/sound-spaces/dataset_scenario_2
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import math
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image

import torch
import torch_harmonics as th

from scipy.stats import pearsonr, spearmanr, wasserstein_distance
from scipy.spatial.distance import jensenshannon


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
# CORRECTED energy map: covariance-based
# ============================================================

def compute_covariance(ir: np.ndarray, sr: int = 48000,
                       window_ms: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Compute inter-channel covariance matrix R from ambisonic IR.

    R_nm = (1/T) Σ_t b_n(t) b_m(t)

    Args:
        ir: (n_ch, N_samples) ambisonic impulse response
        sr: sample rate
        window_ms: (start_ms, end_ms) time window, or None for full IR

    Returns:
        R: (n_ch, n_ch) covariance matrix
    """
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
    R = (ir_win @ ir_win.T) / T
    return R


def energy_map_from_cov(R: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    """Compute directional energy E(Ω) = y(Ω)ᵀ R y(Ω).

    Efficient: E = rowwise sum of (B @ R) * B

    Args:
        R: (n_ch, n_ch) covariance matrix
        B: (H*W, n_ch) SH basis
    Returns:
        E: (H, W) directional energy map
    """
    # (H*W, n_ch) @ (n_ch, n_ch) → (H*W, n_ch), then element-wise * B, sum
    BR = B @ R          # (H*W, n_ch)
    E = np.sum(BR * B, axis=1)  # (H*W,)
    return E.reshape(H, W)


def reconstruct_energy_map(ir: np.ndarray, B: np.ndarray, H: int, W: int,
                           sr: int = 48000,
                           window_ms: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Corrected directional energy map from ambisonic IR.

    Steps:
      1. Compute covariance R over time window
      2. E(Ω) = y(Ω)ᵀ R y(Ω) for each ERP direction
    """
    n_ch = B.shape[1]
    R = compute_covariance(ir[:n_ch], sr=sr, window_ms=window_ms)
    return energy_map_from_cov(R, B, H, W)


def reconstruct_energy_map_old(ir: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    """OLD (wrong) method for comparison: RMS-per-channel then linear project."""
    n_ch = B.shape[1]
    rms = np.sqrt(np.mean(ir[:n_ch] ** 2, axis=1))
    return (B @ rms).reshape(H, W)


# ============================================================
# Depth SH fitting
# ============================================================

def fit_depth_sh(depth: np.ndarray, B: np.ndarray, H: int, W: int,
                 eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """Project depth onto SH basis. Returns (depth_sh_2d, coeffs)."""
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

def normalize_01(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-12)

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
                   cmap_contour='hot', levels=10, bg_is_depth=False,
                   depth_data=None, cmap_fill='inferno'):
    """Contour overlay on RGB or depth background."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

    if bg_is_depth and depth_data is not None:
        d_norm = depth_data / (np.nanmax(depth_data) + 1e-12)
        ax.imshow(cm.turbo(d_norm)[..., :3], extent=extent_deg, aspect='auto')
    elif bg_rgb is not None:
        ax.imshow(bg_rgb, extent=extent_deg, aspect='auto')
    else:
        ax.imshow(contour_data, extent=extent_deg, aspect='auto',
                  cmap=cmap_fill, origin='upper')

    ax.contour(az_deg, el_deg, contour_data, levels=levels,
               cmap=cmap_contour, linewidths=1.2)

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
    """Filled color map (no contour, for difference maps etc.)."""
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
    """3-panel histogram plot."""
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

def discover_scenes(base: Path):
    results = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        if (d / 'ambi3_npy').is_dir():
            results.append((d, 3, 'ambi3_npy'))
        elif (d / 'ambi1_npy').is_dir():
            results.append((d, 1, 'ambi1_npy'))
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


# ============================================================
# Process one scene
# ============================================================

def process_scene(scene_dir, ambi_order, ambi_dir_name, out_scene,
                  B, H, W, az_deg, el_deg, extent_deg,
                  stride, max_frames, bins, sr, early_ms):

    scene_name = scene_dir.name
    frames = discover_frames(scene_dir, ambi_dir_name, ambi_order)
    frames = frames[::stride]
    if max_frames:
        frames = frames[:max_frames]

    if not frames:
        print(f"  [SKIP] {scene_name}: no valid frames")
        return []

    # Output dirs
    dirs = {}
    for name in ['1_full_energy_rgb', '2_full_energy_depth',
                  '3_early_energy_rgb', '4_early_energy_depth',
                  '5_late_energy_rgb', '6_late_energy_depth',
                  '7_diff_early_late', '8_old_vs_new',
                  '9_sh_depth_rgb', '10_sh_depth_depth',
                  '11_histograms', '12_merged']:
        dirs[name] = out_scene / name
        dirs[name].mkdir(parents=True, exist_ok=True)

    merged_imgs = []

    # Use first frame as reference for difference maps
    ref_energy_early = None

    for i, (fidx, ambi_path, rgb_path, depth_path) in enumerate(frames):
        tag = f'{fidx:03d}'

        ir = np.load(ambi_path)
        bg_rgb = np.array(Image.open(rgb_path))[..., :3]
        erp_depth = np.load(depth_path)

        # ── Corrected energy maps ──
        E_full = reconstruct_energy_map(ir, B, H, W, sr=sr)
        E_early = reconstruct_energy_map(ir, B, H, W, sr=sr,
                                          window_ms=(0, early_ms))
        E_late = reconstruct_energy_map(ir, B, H, W, sr=sr,
                                         window_ms=(early_ms, ir.shape[1] / sr * 1000))

        # Old method for comparison
        E_old = reconstruct_energy_map_old(ir, B, H, W)

        # Difference: early − late (normalised)
        E_early_n = E_early / (np.max(np.abs(E_early)) + 1e-12)
        E_late_n = E_late / (np.max(np.abs(E_late)) + 1e-12)
        E_diff = E_early_n - E_late_n

        # Depth SH
        depth_sh, depth_coeffs = fit_depth_sh(erp_depth, B, H, W)

        # ── (1-2) Full energy on RGB & Depth ──
        img_full_rgb = render_overlay(
            bg_rgb, E_full, az_deg, el_deg, extent_deg,
            title=f'Full Energy (cov) — {scene_name}/{tag}')
        img_full_depth = render_overlay(
            None, E_full, az_deg, el_deg, extent_deg,
            title=f'Full Energy (cov) on Depth — {scene_name}/{tag}',
            bg_is_depth=True, depth_data=erp_depth)
        img_full_rgb.save(dirs['1_full_energy_rgb'] / f'{tag}.png')
        img_full_depth.save(dirs['2_full_energy_depth'] / f'{tag}.png')

        # ── (3-4) Early energy on RGB & Depth ──
        img_early_rgb = render_overlay(
            bg_rgb, E_early, az_deg, el_deg, extent_deg,
            title=f'Early ({early_ms}ms) Energy — {scene_name}/{tag}',
            cmap_contour='hot')
        img_early_depth = render_overlay(
            None, E_early, az_deg, el_deg, extent_deg,
            title=f'Early ({early_ms}ms) on Depth — {scene_name}/{tag}',
            bg_is_depth=True, depth_data=erp_depth)
        img_early_rgb.save(dirs['3_early_energy_rgb'] / f'{tag}.png')
        img_early_depth.save(dirs['4_early_energy_depth'] / f'{tag}.png')

        # ── (5-6) Late energy on RGB & Depth ──
        img_late_rgb = render_overlay(
            bg_rgb, E_late, az_deg, el_deg, extent_deg,
            title=f'Late (>{early_ms}ms) Energy — {scene_name}/{tag}',
            cmap_contour='cool')
        img_late_depth = render_overlay(
            None, E_late, az_deg, el_deg, extent_deg,
            title=f'Late (>{early_ms}ms) on Depth — {scene_name}/{tag}',
            bg_is_depth=True, depth_data=erp_depth, cmap_contour='cool')
        img_late_rgb.save(dirs['5_late_energy_rgb'] / f'{tag}.png')
        img_late_depth.save(dirs['6_late_energy_depth'] / f'{tag}.png')

        # ── (7) Difference map ──
        img_diff = render_filled_map(
            E_diff, az_deg, el_deg, extent_deg,
            title=f'Early−Late (norm) — {scene_name}/{tag}',
            symmetric=True)
        img_diff.save(dirs['7_diff_early_late'] / f'{tag}.png')

        # ── (8) Old vs New comparison ──
        img_old = render_overlay(
            bg_rgb, E_old, az_deg, el_deg, extent_deg,
            title=f'OLD (rms-project) — {scene_name}/{tag}',
            cmap_contour='Reds')
        img_new = render_overlay(
            bg_rgb, E_full, az_deg, el_deg, extent_deg,
            title=f'NEW (cov-based) — {scene_name}/{tag}',
            cmap_contour='hot')
        img_cmp = hconcat([img_old, img_new])
        img_cmp.save(dirs['8_old_vs_new'] / f'{tag}.png')

        # ── (9-10) Depth SH on RGB & Depth ──
        img_sh_rgb = render_overlay(
            bg_rgb, depth_sh, az_deg, el_deg, extent_deg,
            title=f'Depth SH(order{ambi_order}) — {scene_name}/{tag}',
            cmap_contour='viridis')
        img_sh_depth = render_overlay(
            None, depth_sh, az_deg, el_deg, extent_deg,
            title=f'Depth SH on Depth — {scene_name}/{tag}',
            bg_is_depth=True, depth_data=erp_depth, cmap_contour='viridis')
        img_sh_rgb.save(dirs['9_sh_depth_rgb'] / f'{tag}.png')
        img_sh_depth.save(dirs['10_sh_depth_depth'] / f'{tag}.png')

        # ── (11) Histogram: early energy vs depth SH ──
        img_hist = None
        try:
            metrics, hx, hy, edges = analyze_frame(E_early, depth_sh, bins=bins)
            hist_path = dirs['11_histograms'] / f'{tag}.png'
            img_hist = plot_histogram(hx, hy, edges, metrics,
                                      f"{scene_name}/{tag}", hist_path)
        except ValueError:
            pass

        # ── (12) Merged strip ──
        row1 = hconcat([img_full_rgb, img_full_depth])         # full energy
        row2 = hconcat([img_early_rgb, img_late_rgb])          # early vs late
        row3 = hconcat([img_diff, img_cmp])                    # diff + old-vs-new
        row4 = hconcat([img_sh_rgb, img_sh_depth])             # depth SH
        parts = [row1, row2, row3, row4]
        if img_hist is not None:
            parts.append(img_hist)
        merged = vconcat(parts)
        merged.save(dirs['12_merged'] / f'{tag}.png')
        merged_imgs.append(merged)

        print(f"    [{i+1}/{len(frames)}] {tag}  "
              f"E_full=[{E_full.min():.2e},{E_full.max():.2e}]  "
              f"E_early=[{E_early.min():.2e},{E_early.max():.2e}]")

    # Stacked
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
        description="Corrected ambisonic energy + depth SH visualization")
    parser.add_argument("--base", type=str, nargs='+', required=True)
    parser.add_argument("--out_dir", type=str,
                        default=str(Path(__file__).resolve().parent / 'out'))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--sr", type=int, default=48000,
                        help="Audio sample rate")
    parser.add_argument("--early_ms", type=float, default=20.0,
                        help="Early reflection window in ms")
    parser.add_argument("--erp_h", type=int, default=512)
    parser.add_argument("--erp_w", type=int, default=1024)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    H, W = args.erp_h, args.erp_w

    az_deg = np.linspace(-180, 180, W)
    el_deg = np.linspace(90, -90, H)
    extent_deg = [-180, 180, -90, 90]

    # Gather scenes
    all_scenes = []
    for base_str in args.base:
        base = Path(base_str)
        scenes = discover_scenes(base)
        print(f"Found {len(scenes)} scene(s) under {base.name}")
        all_scenes.extend([(s, o, a, base.name) for s, o, a in scenes])

    if not all_scenes:
        print("No scenes found.")
        return

    # Build SH bases
    orders_needed = set(o for _, o, _, _ in all_scenes)
    basis_cache = {}
    for order in sorted(orders_needed):
        n_ch = (order + 1) ** 2
        print(f"Building SH basis (order {order}, {n_ch} ch) for {H}x{W} ...")
        basis_cache[order] = build_sh_basis(order, H, W)
        print(f"  shape: {basis_cache[order].shape}")

    # Process scene by scene
    for si, (scene_dir, ambi_order, ambi_dir_name, scenario_tag) in enumerate(all_scenes):
        scene_name = scene_dir.name
        out_tag = scenario_tag.replace('dataset_', '') + '_corrected'
        print(f"\n[{si+1}/{len(all_scenes)}] === {scenario_tag}/{scene_name} "
              f"(order {ambi_order}) → out/{out_tag}/{scene_name} ===")

        out_scene = out_root / out_tag / scene_name
        B = basis_cache[ambi_order]

        process_scene(scene_dir, ambi_order, ambi_dir_name, out_scene,
                      B, H, W, az_deg, el_deg, extent_deg,
                      args.stride, args.max_frames, args.bins,
                      args.sr, args.early_ms)

    print(f"\nAll outputs: {out_root.resolve()}")


if __name__ == '__main__':
    main()
