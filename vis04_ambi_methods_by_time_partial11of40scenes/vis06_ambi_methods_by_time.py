"""
Ambi per-sample comparison (6 panels × 3000 frames).

For each sample index i in [0, 3000):

    [a] cov over FULL cut (3000 samp)   - static
    [b] cov over 100-samp interval containing i   (index i//100)
    [c] cov over 50-samp  interval containing i   (index i//50)
    [d] RMS-project over FULL cut                - static
    [e] RMS-project over 50-samp interval containing i
    [f] single sample at i  (projection B @ ir[:, i], squared to energy)

All 6 maps share one dB scale vs a global peak (max of every panel over the sample).

Waveform strip at the bottom with pointers:
    gray axvspan   = [b] 100-sample interval
    yellow axvspan = [c] / [e] 50-sample interval
    lime green line = [f] current sample index i

Layout (3x2 panel grid + waveform):
    +-----+-----+-----+
    |  a  |  b  |  c  |
    +-----+-----+-----+
    |  d  |  e  |  f  |
    +-----+-----+-----+
    |    waveform     |
    +-----------------+

Run one example (single IR, all 3000 frames):
    python visualize_ambi_compare.py \
        --base /home/rvi-lab/workspace/sound-spaces/dataset_scenario_1_renew \
        --out_dir /home/rvi-lab/workspace/utils/out_ambi_compare \
        --example

Run full (10 sequences × 5 samples):
    python visualize_ambi_compare.py \
        --base <4 scenario dirs> \
        --n_sequences 10 --n_samples_per_seq 5 --random_samples
"""

import argparse
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import imageio.v2 as imageio

import torch
import torch_harmonics as th


# ───── Config ─────
SR = 48000
N_CUT = 3000
INTERVAL_B = 100            # [b] interval
INTERVAL_C = 50             # [c] and [e] interval
ORDER = 1
ERP_H, ERP_W = 192, 384   # dropped a touch for 3000-frame speed
EXTENT = [-180, 180, -90, 90]
DB_FLOOR = -40.0
CONTOUR_CMAP = "Spectral"
CONTOUR_LW = 2.0
CONTOUR_LEVELS = 8

COLOR_B_SPAN = "#888888"       # gray bound
COLOR_CE_SPAN = "#ffd60a"      # yellow bound
COLOR_F_LINE = "#32cd32"       # lime green pointer


# ───── SH basis ─────
def build_sh_basis(order: int, H: int, W: int) -> np.ndarray:
    lmax = mmax = order + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isht = th.InverseRealSHT(H, W, lmax=lmax, mmax=mmax,
                              grid="legendre-gauss").to(device)
    out = []
    for l in range(order + 1):
        for m in range(-l, l + 1):
            e = torch.zeros(1, lmax, mmax, dtype=torch.complex64, device=device)
            if m == 0:   e[0, l, 0] = 1.0
            elif m > 0:  e[0, l, m] = 1.0
            else:        e[0, l, -m] = 1j
            out.append(isht(e)[0].detach().cpu().numpy().ravel())
    return np.stack(out, axis=1)   # (H*W, n_ch)


# ───── Yaw rotation ─────
def yaw_from_quat_wxyz(q) -> float:
    w, _x, y, _z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return 2.0 * math.atan2(y, w)


def yaw_rotate_ambi(ir: np.ndarray, yaw_rad: float, order: int) -> np.ndarray:
    if yaw_rad == 0.0:
        return ir
    out = ir.copy()
    for l in range(1, order + 1):
        base = l * (l + 1)
        for m in range(1, l + 1):
            c, s = math.cos(m * yaw_rad), math.sin(m * yaw_rad)
            yn, yp = ir[base - m], ir[base + m]
            out[base - m] = yn * c - yp * s
            out[base + m] = yn * s + yp * c
    return out


# ───── Energy maps ─────
def cov_energy(ir_int: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    T = ir_int.shape[1]
    if T == 0:
        return np.zeros((H, W))
    R = (ir_int @ ir_int.T) / T
    return np.sum((B @ R) * B, axis=1).reshape(H, W)


def rms_energy(ir_int: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    """Previous method, squared so it's energy-like."""
    if ir_int.shape[1] == 0:
        return np.zeros((H, W))
    v = np.sqrt(np.mean(ir_int ** 2, axis=1))
    return (np.abs(B @ v) ** 2).reshape(H, W)


def sample_energy(ir_vec: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    """Single-sample projection, squared to energy."""
    return (np.abs(B @ ir_vec) ** 2).reshape(H, W)


# ───── Display ─────
def to_db(energy: np.ndarray, peak: float) -> np.ndarray:
    eps = 1e-20
    return np.clip(10.0 * np.log10(np.maximum(energy, eps) / max(peak, eps)),
                   DB_FLOOR, 0.0)


def draw_panel(ax, data_db: np.ndarray, bg_rgb: Optional[np.ndarray], title: str,
               overlay_alpha: float = 0.45):
    if bg_rgb is not None:
        ax.imshow(bg_rgb, extent=EXTENT, aspect="auto")
        # Semi-transparent filled colormap so low-energy regions still show a tint,
        # not just bare RGB (eliminates "none-data regions").
        ax.imshow(data_db, extent=EXTENT, aspect="auto", cmap="inferno",
                  origin="upper", vmin=DB_FLOOR, vmax=0.0, alpha=overlay_alpha)
    else:
        ax.imshow(data_db, extent=EXTENT, aspect="auto", cmap="inferno",
                  origin="upper", vmin=DB_FLOOR, vmax=0.0)
    levels = np.linspace(DB_FLOOR, 0.0, CONTOUR_LEVELS)
    az = np.linspace(EXTENT[0], EXTENT[1], data_db.shape[1])
    el = np.linspace(EXTENT[3], EXTENT[2], data_db.shape[0])
    ax.contour(az, el, data_db, levels=levels,
               cmap=CONTOUR_CMAP, linewidths=CONTOUR_LW)
    ax.set_title(title, fontsize=9, fontweight="bold", color="white",
                 bbox=dict(facecolor="black", alpha=0.7, pad=3))
    ax.axis("off")


def draw_waveform(ax, ir_cut: np.ndarray, i: int,
                  b_start: int, c_start: int, title_tail: str):
    n_cut = ir_cut.shape[1]
    t_ms = np.arange(n_cut) / SR * 1000.0
    labels = ["W", "Y", "Z", "X"]
    colors = ["#222222", "#c1121f", "#2a9d8f", "#1d3557"]
    n_show = min(4, ir_cut.shape[0])
    amp = float(np.max(np.abs(ir_cut[:n_show]))) or 1e-12

    for ci in range(n_show):
        ax.plot(t_ms, ir_cut[ci], color=colors[ci], lw=0.6,
                label=labels[ci], alpha=0.9)
    ax.set_ylim(-amp * 1.1, amp * 1.1)
    ax.set_xlim(t_ms[0], t_ms[-1])

    # [b] 100-sample interval -> gray
    tb0 = b_start / SR * 1000.0
    tb1 = (b_start + INTERVAL_B) / SR * 1000.0
    ax.axvspan(tb0, tb1, color=COLOR_B_SPAN, alpha=0.22, lw=0, label="[b] 100")

    # [c]/[e] 50-sample interval -> yellow
    tc0 = c_start / SR * 1000.0
    tc1 = (c_start + INTERVAL_C) / SR * 1000.0
    ax.axvspan(tc0, tc1, color=COLOR_CE_SPAN, alpha=0.35, lw=0, label="[c]/[e] 50")

    # [f] sample i -> lime green vertical line
    ti = i / SR * 1000.0
    ax.axvline(ti, color=COLOR_F_LINE, lw=1.4, label=f"[f] i={i}")

    ax.set_xlabel(f"time (ms)   |   {title_tail}", fontsize=9)
    ax.set_ylabel("amp", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper right", ncol=7, frameon=False)


def render_frame(panels: List[Tuple[str, np.ndarray, str]],
                 ir_cut: np.ndarray, i: int, b_start: int, c_start: int,
                 bg_rgb: Optional[np.ndarray],
                 peak_by_label: dict,
                 title_prefix: str, frame_tag: str) -> np.ndarray:
    fig = plt.figure(figsize=(15, 9.5), dpi=90)
    gs = fig.add_gridspec(
        nrows=3, ncols=3,
        height_ratios=[5, 5, 2.2],
        hspace=0.16, wspace=0.05,
        left=0.04, right=0.996, top=0.965, bottom=0.075,
    )
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for (r, c), (label, Emap, subtitle) in zip(positions, panels):
        ax = fig.add_subplot(gs[r, c])
        this_peak = peak_by_label[label]
        E_db = to_db(Emap, this_peak)
        # raw stats (before normalization)
        e_min = float(Emap.min())
        e_max = float(Emap.max())
        e_mean = float(Emap.mean())
        # dB stats (after normalization)
        db_min = float(E_db.min())
        db_max = float(E_db.max())
        db_mean = float(E_db.mean())
        title = (f"[{label}] {subtitle}\n"
                 f"raw  min/max/mean = {e_min:.2e}/{e_max:.2e}/{e_mean:.2e}   peak={this_peak:.2e}\n"
                 f"dB   min/max/mean = {db_min:+5.1f}/{db_max:+5.1f}/{db_mean:+5.1f} dB")
        draw_panel(ax, E_db, bg_rgb, title)

    ax_wave = fig.add_subplot(gs[2, :])
    w_int = ir_cut[0, c_start:c_start + INTERVAL_C]
    tail = (f"{title_prefix}  {frame_tag}  "
            f"W[c] min/max={float(w_int.min()):+.3e}/{float(w_int.max()):+.3e}")
    draw_waveform(ax_wave, ir_cut, i, b_start, c_start, tail)

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)
    img = buf[..., :3].copy()
    plt.close(fig)
    # Force even dims for h264/yuv420p video encoding
    if img.shape[0] % 2:
        img = img[:-1]
    if img.shape[1] % 2:
        img = img[:, :-1]
    return img


# ───── I/O helpers ─────
def save_raw_ambi(ir_cut: np.ndarray, path: Path, title: str):
    n_ch = ir_cut.shape[0]
    t_ms = np.arange(ir_cut.shape[1]) / SR * 1000.0
    amp = float(np.max(np.abs(ir_cut))) or 1e-12
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    ax.imshow(ir_cut, aspect="auto", cmap="RdBu_r", vmin=-amp, vmax=+amp,
              extent=[t_ms[0], t_ms[-1], n_ch - 0.5, -0.5])
    ax.set_xlabel("time (ms)"); ax.set_ylabel("ACN channel")
    ax.set_title(f"{title}   raw ambi IR\n"
                 f"min={float(ir_cut.min()):+.3e}  max={float(ir_cut.max()):+.3e}  "
                 f"abs_max={amp:.3e}", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=100, bbox_inches="tight"); plt.close(fig)


# ───── Discovery ─────
def discover_scenes(base: Path, order: int) -> List[Tuple[Path, str]]:
    if not base.is_dir():
        return []
    sub = f"ambi{order}_npy"
    return [(d, sub) for d in sorted(base.iterdir())
            if d.is_dir() and (d / sub).is_dir()]


def discover_samples(scene_dir: Path, sub: str, order: int):
    """Accept both 'ambi3_000_original.npy' and 'ambi3_pos000_original.npy' naming."""
    out = []
    for p in sorted((scene_dir / sub).glob(f"ambi{order}_*_original.npy")):
        parts = p.stem.split("_")
        if len(parts) < 2:
            continue
        digits = "".join(c for c in parts[1] if c.isdigit())
        if not digits:
            continue
        fidx = int(digits)
        rgb = scene_dir / "erp_rgb" / f"erp_{fidx:03d}.png"
        out.append((fidx, p, rgb if rgb.exists() else None))
    return out


def load_meta(scene_dir: Path):
    p = scene_dir / "metadata.json"
    if not p.exists():
        return {}
    try:
        return {int(r["step_idx"]): r for r in json.load(open(p))}
    except Exception:
        return {}


def pick_sequences(bases: List[Path], order: int, k: int, offset: int = 0):
    """Round-robin across bases, skipping the first `offset` matches."""
    per = [discover_scenes(b, order) for b in bases]
    out = []
    maxn = max((len(x) for x in per), default=0)
    skipped = 0
    for i in range(maxn):
        for bi, bs in enumerate(per):
            if i < len(bs):
                if skipped < offset:
                    skipped += 1
                    continue
                out.append((bases[bi], bs[i][0], bs[i][1]))
                if len(out) >= k:
                    return out
    return out


def pick_samples(samples, k, seed):
    if len(samples) <= k:
        return samples
    if seed is None:
        idxs = np.linspace(0, len(samples) - 1, num=k, dtype=int).tolist()
    else:
        idxs = np.random.default_rng(seed).choice(
            len(samples), size=k, replace=False).tolist()
    picked, seen = [], set()
    for i in idxs:
        if i not in seen:
            seen.add(i); picked.append(samples[i])
    return sorted(picked, key=lambda x: x[0])


# ───── Per-sample pipeline ─────
def process_sample(ir_path: Path, rgb_path: Optional[Path], meta: dict,
                   out_dir: Path, title_prefix: str, B: np.ndarray,
                   H: int, W: int, fps: int, do_rotate: bool,
                   max_frames: Optional[int], png_stride: int,
                   frame_stride: int = 1):
    out_dir.mkdir(parents=True, exist_ok=True)

    ir_raw = np.load(ir_path).astype(np.float64)
    n_ch = (ORDER + 1) ** 2
    if ir_raw.shape[0] < n_ch or ir_raw.shape[1] < N_CUT:
        print(f"    [SKIP] {ir_path.name}: shape {ir_raw.shape}")
        return
    ir = ir_raw[:n_ch]
    if do_rotate and meta and "rotation" in meta:
        ir = yaw_rotate_ambi(ir, yaw_from_quat_wxyz(meta["rotation"]), ORDER)
    ir_cut = ir[:, :N_CUT]

    # Static panels (computed once)
    E_a = cov_energy(ir_cut, B, H, W)   # full cut cov
    E_d = rms_energy(ir_cut, B, H, W)   # full cut RMS-project (squared)

    # Cache per-interval maps
    n_b = N_CUT // INTERVAL_B   # 30
    n_c = N_CUT // INTERVAL_C   # 60
    E_b_cache = [cov_energy(ir_cut[:, k*INTERVAL_B:(k+1)*INTERVAL_B], B, H, W) for k in range(n_b)]
    E_c_cache = [cov_energy(ir_cut[:, k*INTERVAL_C:(k+1)*INTERVAL_C], B, H, W) for k in range(n_c)]
    E_e_cache = [rms_energy(ir_cut[:, k*INTERVAL_C:(k+1)*INTERVAL_C], B, H, W) for k in range(n_c)]

    # Cache per-sample f maps? 3000 of them — compute lazily during loop.

    # Per-panel normalization: each label normalized to its own peak across its
    # own set of time windows. Max contrast within each panel type, but magnitudes
    # are no longer directly comparable across panels (each title shows raw + dB
    # stats so the user can still see absolute values).
    peak_by_label = {
        "a": float(E_a.max()),
        "b": max(float(x.max()) for x in E_b_cache),
        "c": max(float(x.max()) for x in E_c_cache),
        "d": float(E_d.max()),
        "e": max(float(x.max()) for x in E_e_cache),
        "f": float(np.max((B @ ir_cut) ** 2)),  # max of [f] over entire time window
    }
    for k, v in list(peak_by_label.items()):
        peak_by_label[k] = v if v > 0 else 1e-12

    bg_rgb = np.array(Image.open(rgb_path))[..., :3] if rgb_path else None
    save_raw_ambi(ir_cut, out_dir / "_raw_ambi.png", title=title_prefix)

    total = min(N_CUT, max_frames) if max_frames else N_CUT
    peaks_str = "  ".join(f"{k}={v:.2e}" for k, v in peak_by_label.items())
    print(f"    computing {total}/{N_CUT} frames, peaks: {peaks_str}")

    # frame_stride controls how often we actually render a frame for both
    # the mp4 and the PNGs. Default 1 = render every sample (matches the
    # original behaviour). Setting it to 100 turns a 3000-sample IR into a
    # 30-frame video that's ~100x faster to produce.
    frame_indices = list(range(0, total, max(1, frame_stride)))
    frames = []
    png_saved = 0
    for i in frame_indices:
        b_idx = i // INTERVAL_B
        c_idx = i // INTERVAL_C
        b_start = b_idx * INTERVAL_B
        c_start = c_idx * INTERVAL_C

        E_b = E_b_cache[b_idx]
        E_c = E_c_cache[c_idx]
        E_e = E_e_cache[c_idx]
        E_f = sample_energy(ir_cut[:, i], B, H, W)

        t_ms = i / SR * 1000.0
        tb_ms = (b_start / SR * 1000.0, (b_start + INTERVAL_B) / SR * 1000.0)
        tc_ms = (c_start / SR * 1000.0, (c_start + INTERVAL_C) / SR * 1000.0)
        tfull = N_CUT / SR * 1000.0
        panels = [
            ("a", E_a, f"Covariance merging (sample interval = {N_CUT})  0.00-{tfull:.2f} ms"),
            ("b", E_b, f"Covariance merging (sample interval = {INTERVAL_B})  ({b_idx+1}/{n_b})  {tb_ms[0]:.2f}-{tb_ms[1]:.2f} ms"),
            ("c", E_c, f"Covariance merging (sample interval = {INTERVAL_C})  ({c_idx+1}/{n_c})  {tc_ms[0]:.2f}-{tc_ms[1]:.2f} ms"),
            ("d", E_d, f"RMSE merging (sample interval = {N_CUT})  0.00-{tfull:.2f} ms"),
            ("e", E_e, f"RMSE merging (sample interval = {INTERVAL_C})  ({c_idx+1}/{n_c})  {tc_ms[0]:.2f}-{tc_ms[1]:.2f} ms"),
            ("f", E_f, f"Index i (sample interval = 1)  i={i}  t={t_ms:.3f} ms"),
        ]
        img = render_frame(panels, ir_cut, i, b_start, c_start, bg_rgb,
                           peak_by_label,
                           title_prefix, f"frame {i+1:04d}/{total}")
        if png_stride > 0 and i % png_stride == 0:
            Image.fromarray(img).save(out_dir / f"frame_{i:04d}.png")
            png_saved += 1
        frames.append(img)

    imageio.mimsave(out_dir / "compare_progression.mp4", frames,
                    fps=fps, macro_block_size=1)
    print(f"    -> {out_dir.name}: {len(frames)} frames "
          f"(stride={frame_stride}), {png_saved} PNGs saved")


# ───── Main ─────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=str, nargs="+", required=True)
    p.add_argument("--out_dir", type=str,
                   default="/home/rvi-lab/workspace/utils/out_ambi_compare")
    p.add_argument("--fps", type=int, default=60,
                   help="Video fps (default 60 -> 50s for 3000 frames)")
    p.add_argument("--n_sequences", type=int, default=10)
    p.add_argument("--n_samples_per_seq", type=int, default=5)
    p.add_argument("--no_rotate", action="store_true")
    p.add_argument("--random_samples", action="store_true")
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--example", action="store_true",
                   help="Process just 1 IR (first sequence, first sample) for preview")
    p.add_argument("--max_frames", type=int, default=None,
                   help="Cap frames per sample (debug); default = full 3000")
    p.add_argument("--png_stride", type=int, default=100,
                   help="Save a PNG every N frames (default 100 -> 30 PNGs/sample); 0 disables")
    p.add_argument("--frame_stride", type=int, default=1,
                   help="Render an mp4 frame every N samples (default 1 = all "
                        "3000; set 100 to render only at i=0,100,...,2900 -> "
                        "30 frames, ~100x faster)")
    p.add_argument("--sequence_offset", type=int, default=0,
                   help="Skip the first N sequences in round-robin (default 0)")
    args = p.parse_args()

    bases = [Path(b) for b in args.base]
    out_root = Path(args.out_dir); out_root.mkdir(parents=True, exist_ok=True)

    print(f"SH basis order={ORDER}, channels={(ORDER+1)**2}, grid={ERP_H}x{ERP_W}")
    B = build_sh_basis(ORDER, ERP_H, ERP_W)

    n_seq = 1 if args.example else args.n_sequences
    n_samp = 1 if args.example else args.n_samples_per_seq
    seqs = pick_sequences(bases, ORDER, n_seq, offset=args.sequence_offset)
    print(f"[a]=FULL  [b]={INTERVAL_B}s  [c]={INTERVAL_C}s  [d]=FULL RMS  [e]={INTERVAL_C}s RMS  [f]=1 samp")
    print(f"Sequences ({len(seqs)}):")
    for b, s, _ in seqs:
        print(f"  - {b.name}/{s.name}")

    for si, (base, scene, ambi_sub) in enumerate(seqs):
        tag = f"{base.name}__{scene.name}"
        print(f"\n[{si+1}/{len(seqs)}] === {tag} ===")
        samples = discover_samples(scene, ambi_sub, ORDER)
        if not samples:
            print("  (no samples)"); continue
        seed = (args.sample_seed + si) if args.random_samples else None
        chosen = pick_samples(samples, n_samp, seed)
        meta_by_step = load_meta(scene)
        print(f"  {len(chosen)}/{len(samples)} chosen (seed={seed}): "
              f"{[c[0] for c in chosen]}")
        for fidx, ambi_path, rgb_path in chosen:
            process_sample(
                ir_path=ambi_path, rgb_path=rgb_path,
                meta=meta_by_step.get(fidx, {}),
                out_dir=out_root / tag / f"step_{fidx:03d}",
                title_prefix=f"{tag} step{fidx:03d}",
                B=B, H=ERP_H, W=ERP_W,
                fps=args.fps, do_rotate=not args.no_rotate,
                max_frames=args.max_frames,
                png_stride=args.png_stride,
                frame_stride=args.frame_stride,
            )

    print(f"\nDone. Outputs under: {out_root.resolve()}")


if __name__ == "__main__":
    main()
