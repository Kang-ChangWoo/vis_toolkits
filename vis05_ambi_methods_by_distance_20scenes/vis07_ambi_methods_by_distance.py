"""
Ambi distance-bin GT construction visualization — all 12 methods (A..L).

Partitions a (4, T) FOA IR into round-trip-delay distance bins and compares
all 12 GT-construction methods side-by-side on the same distance bin:

    [A] RMSE / max-energy micro-window (covariance)
    [B] Center micro-window (covariance)
    [C] Whole-bin covariance (4x4)
    [D] Whole-bin ERP energy map       (same R as [C], different GT format)
    [E] Dominant eigenvector (rank-1 covariance)
    [F] Peak window + NMS (top-1 displayed; top-M stored)
    [G] Covariance novelty keyframes (top-1)
    [H] Energy x novelty keyframes (top-1)
    [I] DoA turning-point keyframes (top-1)
    [J] Cumulative energy percentile (50% point displayed; 20/50/80 stored)
    [K] K-means medoid keyframes (top-1)
    [L] Softmax-attention pooled covariance (placeholder for learnable L)

One frame per distance bin (8 bins -> 8 frames per sample).

Layout (3 rows panels + waveform):
    +----+----+----+----+
    | A  | B  | C  | D  |
    +----+----+----+----+
    | E  | F  | G  | H  |
    +----+----+----+----+
    | I  | J  | K  | L  |
    +----+----+----+----+
    |    waveform       |
    +-------------------+

Run (ss_v2 env):
    python visualize_ambi_compare_divided.py \
        --base /file1/changwoo/matterport3d_0303renew \
        --out_dir /home/rvi-lab/workspace/utils/out_ambi_divided \
        --n_sequences 3 --n_samples_per_seq 1 --random_samples --sample_seed 7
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

try:
    from sklearn.cluster import KMeans
    _HAVE_SKLEARN = True
except ImportError:
    _HAVE_SKLEARN = False


# ───── Config ─────
SR = 48000
C_SOUND = 343.0
ORDER = 1
ERP_H, ERP_W = 192, 384
EXTENT = [-180, 180, -90, 90]
DB_FLOOR = -40.0
CONTOUR_CMAP = "Spectral"
CONTOUR_LW = 1.6
CONTOUR_LEVELS = 8

BINS_M = [0.2, 0.5, 1, 2, 3, 4, 6, 8, 10]  # -> 8 bins

DEFAULT_MICRO = 64
DEFAULT_TOP_M = 3
DEFAULT_NOVELTY_W = 1.0
DEFAULT_NMS_RADIUS = 32
DEFAULT_PERCENTILES = (0.2, 0.5, 0.8)


METHOD_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
METHOD_NAMES = {
    "A": "RMSE max-energy micro-win",
    "B": "Center micro-win",
    "C": "Whole-bin covariance",
    "D": "Whole-bin ERP energy map (= C)",
    "E": "Dominant eigenvector (rank-1)",
    "F": "Peak + NMS (top-1)",
    "G": "Covariance novelty (top-1)",
    "H": "Energy x Novelty (top-1)",
    "I": "DoA turning point (top-1)",
    "J": "Cumulative energy 50%",
    "K": "K-means medoid (top-1)",
    "L": "Softmax attention pool",
}

COLOR_BIN_CURRENT = "#ffd60a"
COLOR_BIN_OTHER = "#aaaaaa"
MARKER_COLORS = {
    "A": "#e63946",  # red
    "B": "#2a9d8f",  # green
    "H": "#457b9d",  # blue
    "F": "#ff8500",  # orange — peak+NMS
    "J": "#7b2cbf",  # purple — cumulative 50%
}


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
    return np.stack(out, axis=1)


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


# ───── Distance bins ─────
def dist_to_sample(d_m: float, sr: int = SR, c: float = C_SOUND) -> int:
    return int(round((2.0 * d_m / c) * sr))


def bin_ranges(bins_m=BINS_M) -> List[Tuple[int, int]]:
    bounds = [dist_to_sample(d) for d in bins_m]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


# ───── Covariance / energy map ─────
def covariance(A: np.ndarray) -> np.ndarray:
    T = A.shape[1]
    if T == 0:
        return np.zeros((A.shape[0], A.shape[0]))
    return (A @ A.T) / T


def energy_map_from_R(R: np.ndarray, B: np.ndarray, H: int, W: int) -> np.ndarray:
    return np.sum((B @ R) * B, axis=1).reshape(H, W)


# ───── Method implementations ─────
def method_A(ir_bin, s_abs, micro):
    """[A] RMSE max-energy micro-window -> covariance."""
    T_bin = ir_bin.shape[1]
    best_r, best_local = -1.0, 0
    for local_s in range(0, T_bin - micro + 1):
        W = ir_bin[:, local_s:local_s + micro]
        r = float(np.sqrt(np.mean(W * W)))
        if r > best_r:
            best_r = r; best_local = local_s
    W_best = ir_bin[:, best_local:best_local + micro]
    return s_abs + best_local + micro // 2, covariance(W_best), best_r


def method_B(ir_bin, s_abs, e_abs, micro):
    """[B] Center micro-window -> covariance."""
    T_bin = ir_bin.shape[1]
    local_center = T_bin // 2
    left = max(0, local_center - micro // 2)
    right = min(T_bin, left + micro)
    W = ir_bin[:, left:right]
    return (s_abs + e_abs) // 2, covariance(W), None


def method_C(ir_bin):
    """[C] Whole-bin covariance."""
    return covariance(ir_bin)


def method_D(ir_bin):
    """[D] Whole-bin ERP energy map. GT format is (H, W) not (4, 4), but the
    underlying R is the same as [C]. We keep R here too for internal use;
    the GT panel title will reflect the format difference."""
    return covariance(ir_bin)


def method_E(ir_bin):
    """[E] Dominant eigenvector -> rank-1 covariance."""
    R = covariance(ir_bin)
    vals, vecs = np.linalg.eigh(R)
    v = vecs[:, -1]
    amp = float(np.sqrt(max(vals[-1], 0.0)))
    rep = amp * v
    R_rank1 = np.outer(rep, rep)
    return rep, R_rank1, float(vals[-1])


def method_F(ir_bin, s_abs, micro, top_m, nms_radius):
    """[F] Peak window + NMS. Returns list of (center_abs, R, score)."""
    power = (ir_bin ** 2).sum(axis=0)
    T = len(power)
    selected = []
    mask = np.ones(T, dtype=bool)
    for _ in range(top_m):
        cand = np.where(mask)[0]
        if len(cand) == 0:
            break
        idx = cand[np.argmax(power[cand])]
        selected.append(idx)
        lo = max(0, idx - nms_radius)
        hi = min(T, idx + nms_radius + 1)
        mask[lo:hi] = False

    out = []
    for t in selected:
        lo = max(0, t - micro // 2)
        hi = min(T, lo + micro)
        W = ir_bin[:, lo:hi]
        out.append((s_abs + t, covariance(W), float(power[t])))
    return out


def method_G(ir_bin, s_abs, micro, top_m, eps=1e-8):
    """[G] Covariance novelty keyframes (novelty-only scoring)."""
    T = ir_bin.shape[1]
    Rs, centers = [], []
    for local_s in range(0, T - micro + 1, micro):
        W = ir_bin[:, local_s:local_s + micro]
        R_raw = (W @ W.T) / micro
        energy = float(np.trace(R_raw)) + eps
        Rs.append(R_raw / energy)
        centers.append(s_abs + local_s + micro // 2)
    if not Rs:
        return []
    Rs_arr = np.stack(Rs)
    novelty = np.zeros(len(Rs))
    for i in range(1, len(Rs)):
        num = float(np.linalg.norm(Rs_arr[i] - Rs_arr[i-1], ord="fro"))
        den = (float(np.linalg.norm(Rs_arr[i], ord="fro")) +
               float(np.linalg.norm(Rs_arr[i-1], ord="fro")) + eps)
        novelty[i] = num / den
    selected = np.argsort(novelty)[::-1][:top_m]
    return [(centers[i], Rs_arr[i], float(novelty[i])) for i in selected]


def method_H(ir_bin, s_abs, micro, top_m, novelty_weight, eps=1e-8):
    """[H] Energy x novelty keyframes."""
    T = ir_bin.shape[1]
    Rs, centers, log_energy = [], [], []
    for local_s in range(0, T - micro + 1, micro):
        W = ir_bin[:, local_s:local_s + micro]
        R_raw = (W @ W.T) / micro
        energy = float(np.trace(R_raw)) + eps
        Rs.append(R_raw / energy)
        centers.append(s_abs + local_s + micro // 2)
        log_energy.append(np.log(energy))
    if not Rs:
        return []
    Rs_arr = np.stack(Rs); log_energy = np.array(log_energy)
    novelty = np.zeros(len(Rs))
    for i in range(1, len(Rs)):
        num = float(np.linalg.norm(Rs_arr[i] - Rs_arr[i-1], ord="fro"))
        den = (float(np.linalg.norm(Rs_arr[i], ord="fro")) +
               float(np.linalg.norm(Rs_arr[i-1], ord="fro")) + eps)
        novelty[i] = num / den
    es = (log_energy - log_energy.mean()) / (log_energy.std() + eps)
    ns = (novelty - novelty.mean()) / (novelty.std() + eps)
    score = es + novelty_weight * ns
    selected = np.argsort(score)[::-1][:top_m]
    return [(centers[i], Rs_arr[i], float(score[i])) for i in selected]


def method_I(ir_bin, s_abs, micro, top_m):
    """[I] DoA turning-point keyframes."""
    T = ir_bin.shape[1]
    Rs, dirs, centers = [], [], []
    for local_s in range(0, T - micro + 1, micro):
        W = ir_bin[:, local_s:local_s + micro]
        R = (W @ W.T) / micro
        vals, vecs = np.linalg.eigh(R)
        v = vecs[:, -1]
        d = v[1:4]
        n = float(np.linalg.norm(d))
        d = d / n if n > 1e-8 else d
        Rs.append(R); dirs.append(d); centers.append(s_abs + local_s + micro // 2)
    if len(dirs) < 2:
        return [(centers[0], Rs[0], 0.0)] if Rs else []
    angles = np.zeros(len(dirs))
    for i in range(1, len(dirs)):
        dot = float(np.clip(np.dot(dirs[i], dirs[i-1]), -1.0, 1.0))
        # eigvec sign ambiguity -> use |dot|
        angles[i] = math.acos(abs(dot))
    selected = np.argsort(angles)[::-1][:top_m]
    return [(centers[i], Rs[i], float(angles[i])) for i in selected]


def method_J(ir_bin, s_abs, micro, percentiles=DEFAULT_PERCENTILES):
    """[J] Cumulative energy percentile keyframes. Returns list of
    (center_abs, R, percentile)."""
    power = (ir_bin ** 2).sum(axis=0)
    total = float(power.sum())
    T = len(power)
    if total <= 0:
        return []
    cum = np.cumsum(power) / total
    out = []
    for p in percentiles:
        idx = int(np.searchsorted(cum, p))
        idx = min(idx, T - 1)
        lo = max(0, idx - micro // 2)
        hi = min(T, lo + micro)
        W = ir_bin[:, lo:hi]
        out.append((s_abs + idx, covariance(W), float(p)))
    return out


def method_K(ir_bin, s_abs, micro, top_m):
    """[K] K-means medoid-like keyframes (using cluster-centre nearest neighbour)."""
    T = ir_bin.shape[1]
    Rs, centers = [], []
    for local_s in range(0, T - micro + 1, micro):
        W = ir_bin[:, local_s:local_s + micro]
        R = (W @ W.T) / micro
        Rs.append(R); centers.append(s_abs + local_s + micro // 2)
    if not Rs:
        return []
    if not _HAVE_SKLEARN or len(Rs) < top_m:
        # fallback: just pick top_m by trace (energy)
        order = sorted(range(len(Rs)), key=lambda i: -np.trace(Rs[i]))
        return [(centers[i], Rs[i], float(np.trace(Rs[i]))) for i in order[:top_m]]
    triu = np.triu_indices(ir_bin.shape[0])
    feats = np.stack([R[triu] for R in Rs])
    km = KMeans(n_clusters=top_m, n_init=5, random_state=42)
    km.fit(feats)
    out = []
    for ci in range(top_m):
        members = np.where(km.labels_ == ci)[0]
        if len(members) == 0:
            continue
        dists = np.linalg.norm(feats[members] - km.cluster_centers_[ci], axis=1)
        medoid = members[int(np.argmin(dists))]
        out.append((centers[medoid], Rs[medoid], float(-dists.min())))
    return out


def method_L(ir_bin, s_abs, micro, eps=1e-8):
    """[L] Softmax-attention-pooled covariance.

    Placeholder for a learnable attention pooling (Method L in the spec). Without
    a trained query, weights come from per-micro-window RMSE as a reasonable
    baseline. Returns (attention-weighted center, R_pooled, max_attn)."""
    T = ir_bin.shape[1]
    Rs, centers, rmses = [], [], []
    for local_s in range(0, T - micro + 1, micro):
        W = ir_bin[:, local_s:local_s + micro]
        R = (W @ W.T) / micro
        Rs.append(R); centers.append(s_abs + local_s + micro // 2)
        rmses.append(float(np.sqrt(np.mean(W * W))))
    if not Rs:
        return None, np.zeros((ir_bin.shape[0], ir_bin.shape[0])), 0.0
    rmses_arr = np.array(rmses)
    tau = 0.5 * (rmses_arr.std() + eps)
    w = np.exp((rmses_arr - rmses_arr.max()) / tau)
    w = w / (w.sum() + eps)
    R_pooled = np.zeros_like(Rs[0])
    for wi, R in zip(w, Rs):
        R_pooled += wi * R
    ctr = int(np.round(float(np.sum(w * np.array(centers)))))
    return ctr, R_pooled, float(w.max())


# ───── Display ─────
def to_db(energy: np.ndarray, peak: float) -> np.ndarray:
    eps = 1e-20
    return np.clip(10.0 * np.log10(np.maximum(energy, eps) / max(peak, eps)),
                   DB_FLOOR, 0.0)


def draw_panel(ax, data_db, bg_rgb, title, alpha=0.45):
    if bg_rgb is not None:
        ax.imshow(bg_rgb, extent=EXTENT, aspect="auto")
        ax.imshow(data_db, extent=EXTENT, aspect="auto", cmap="inferno",
                  origin="upper", vmin=DB_FLOOR, vmax=0.0, alpha=alpha)
    else:
        ax.imshow(data_db, extent=EXTENT, aspect="auto", cmap="inferno",
                  origin="upper", vmin=DB_FLOOR, vmax=0.0)
    levels = np.linspace(DB_FLOOR, 0.0, CONTOUR_LEVELS)
    az = np.linspace(EXTENT[0], EXTENT[1], data_db.shape[1])
    el = np.linspace(EXTENT[3], EXTENT[2], data_db.shape[0])
    ax.contour(az, el, data_db, levels=levels,
               cmap=CONTOUR_CMAP, linewidths=CONTOUR_LW)
    ax.set_title(title, fontsize=7, fontweight="bold", color="white",
                 bbox=dict(facecolor="black", alpha=0.7, pad=2))
    ax.axis("off")


def draw_waveform(ax, ir_cut, bin_idx, bins, method_markers, title_tail):
    n_cut = ir_cut.shape[1]
    t_ms = np.arange(n_cut) / SR * 1000.0
    labels = ["W", "Y", "Z", "X"]
    colors = ["#222222", "#c1121f", "#2a9d8f", "#1d3557"]
    n_show = min(4, ir_cut.shape[0])
    amp = float(np.max(np.abs(ir_cut[:n_show]))) or 1e-12
    for ci in range(n_show):
        ax.plot(t_ms, ir_cut[ci], color=colors[ci], lw=0.5,
                label=labels[ci], alpha=0.85)
    ax.set_ylim(-amp * 1.1, amp * 1.1)
    ax.set_xlim(t_ms[0], t_ms[-1])
    for i, (s, e) in enumerate(bins):
        t0 = s / SR * 1000.0; t1 = e / SR * 1000.0
        if i == bin_idx:
            ax.axvspan(t0, t1, color=COLOR_BIN_CURRENT, alpha=0.30, lw=0,
                       label="current bin")
        else:
            ax.axvspan(t0, t1, color=COLOR_BIN_OTHER, alpha=0.10, lw=0)
    for lbl, (ctr, color) in method_markers.items():
        if ctr is None:
            continue
        t_mark = ctr / SR * 1000.0
        ax.axvline(t_mark, color=color, lw=1.2, linestyle="--",
                   label=f"[{lbl}] {ctr}")
    ax.set_xlabel(f"time (ms)   |   {title_tail}", fontsize=8)
    ax.set_ylabel("amp", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper right", ncol=10, frameon=False)


def render_frame(panels, ir_cut, bin_idx, bins, method_markers,
                 bg_rgb, peak_by_label, title_prefix, frame_tag):
    fig = plt.figure(figsize=(16, 12), dpi=80)
    gs = fig.add_gridspec(
        nrows=4, ncols=4,
        height_ratios=[4, 4, 4, 2.3],
        hspace=0.22, wspace=0.04,
        left=0.03, right=0.997, top=0.97, bottom=0.065,
    )
    positions = [(r, c) for r in range(3) for c in range(4)]  # 12 panels
    for (r, c), (label, Emap, subtitle) in zip(positions, panels):
        ax = fig.add_subplot(gs[r, c])
        this_peak = peak_by_label[label]
        E_db = to_db(Emap, this_peak)
        e_min, e_max, e_mean = float(Emap.min()), float(Emap.max()), float(Emap.mean())
        db_min, db_max, db_mean = float(E_db.min()), float(E_db.max()), float(E_db.mean())
        title = (f"[{label}] {METHOD_NAMES[label]}\n{subtitle}\n"
                 f"raw {e_min:.1e}/{e_max:.1e}/{e_mean:.1e} peak={this_peak:.1e}\n"
                 f"dB  {db_min:+4.1f}/{db_max:+4.1f}/{db_mean:+4.1f}")
        draw_panel(ax, E_db, bg_rgb, title)

    ax_wave = fig.add_subplot(gs[3, :])
    s_cur, e_cur = bins[bin_idx]
    tb0 = s_cur / SR * 1000.0; tb1 = e_cur / SR * 1000.0
    d0, d1 = BINS_M[bin_idx], BINS_M[bin_idx + 1]
    tail = (f"{title_prefix}  {frame_tag}  bin {d0}–{d1} m  "
            f"samp {s_cur}-{e_cur}  ({tb0:.1f}–{tb1:.1f} ms)")
    draw_waveform(ax_wave, ir_cut, bin_idx, bins, method_markers, tail)

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h_px, w_px, 4)
    img = buf[..., :3].copy()
    plt.close(fig)
    if img.shape[0] % 2:
        img = img[:-1]
    if img.shape[1] % 2:
        img = img[:, :-1]
    return img


def save_raw_ambi(ir_cut, path, title):
    n_ch = ir_cut.shape[0]
    t_ms = np.arange(ir_cut.shape[1]) / SR * 1000.0
    amp = float(np.max(np.abs(ir_cut))) or 1e-12
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    ax.imshow(ir_cut, aspect="auto", cmap="RdBu_r", vmin=-amp, vmax=+amp,
              extent=[t_ms[0], t_ms[-1], n_ch - 0.5, -0.5])
    ax.set_xlabel("time (ms)"); ax.set_ylabel("ACN channel")
    ax.set_title(f"{title}   raw ambi IR\nmin={float(ir_cut.min()):+.3e}  "
                 f"max={float(ir_cut.max()):+.3e}  abs_max={amp:.3e}", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=100, bbox_inches="tight"); plt.close(fig)


# ───── Discovery ─────
def discover_scenes(base, order):
    if not base.is_dir():
        return []
    sub = f"ambi{order}_npy"
    return [(d, sub) for d in sorted(base.iterdir())
            if d.is_dir() and (d / sub).is_dir()]


def discover_samples(scene_dir, sub, order):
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


def load_meta(scene_dir):
    p = scene_dir / "metadata.json"
    if not p.exists():
        return {}
    try:
        return {int(r["step_idx"]): r for r in json.load(open(p))}
    except Exception:
        return {}


def pick_sequences(bases, order, k, offset=0):
    per = [discover_scenes(b, order) for b in bases]
    out = []
    maxn = max((len(x) for x in per), default=0)
    skipped = 0
    for i in range(maxn):
        for bi, bs in enumerate(per):
            if i < len(bs):
                if skipped < offset:
                    skipped += 1; continue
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
def run_all_methods(ir_bin, s, e, micro, top_m, novelty_weight,
                     nms_radius, percentiles):
    """Return a dict {label: {'center', 'R', 'score', 'extras'}} for a single bin."""
    out = {}

    ctr, R, scr = method_A(ir_bin, s, micro)
    out["A"] = {"center": ctr, "R": R, "score": scr, "extras": {}}

    ctr, R, scr = method_B(ir_bin, s, e, micro)
    out["B"] = {"center": ctr, "R": R, "score": scr, "extras": {}}

    R = method_C(ir_bin)
    out["C"] = {"center": None, "R": R, "score": None, "extras": {}}

    R = method_D(ir_bin)
    out["D"] = {"center": None, "R": R, "score": None, "extras": {}}

    rep, R, eigval = method_E(ir_bin)
    out["E"] = {"center": None, "R": R, "score": eigval,
                "extras": {"rep_vec": rep.tolist()}}

    F_keys = method_F(ir_bin, s, micro, top_m, nms_radius)
    if F_keys:
        ctr, R, scr = F_keys[0]
        out["F"] = {"center": ctr, "R": R, "score": scr,
                    "extras": {"topM": [(c, r.tolist(), sc) for c, r, sc in F_keys]}}
    else:
        out["F"] = {"center": None, "R": np.zeros_like(out["A"]["R"]),
                    "score": 0.0, "extras": {"topM": []}}

    G_keys = method_G(ir_bin, s, micro, top_m)
    if G_keys:
        ctr, R, scr = G_keys[0]
        out["G"] = {"center": ctr, "R": R, "score": scr,
                    "extras": {"topM": [(c, r.tolist(), sc) for c, r, sc in G_keys]}}
    else:
        out["G"] = {"center": None, "R": np.zeros_like(out["A"]["R"]),
                    "score": 0.0, "extras": {"topM": []}}

    H_keys = method_H(ir_bin, s, micro, top_m, novelty_weight)
    if H_keys:
        ctr, R, scr = H_keys[0]
        out["H"] = {"center": ctr, "R": R, "score": scr,
                    "extras": {"topM": [(c, r.tolist(), sc) for c, r, sc in H_keys]}}
    else:
        out["H"] = {"center": None, "R": np.zeros_like(out["A"]["R"]),
                    "score": 0.0, "extras": {"topM": []}}

    I_keys = method_I(ir_bin, s, micro, top_m)
    if I_keys:
        ctr, R, scr = I_keys[0]
        out["I"] = {"center": ctr, "R": R, "score": scr,
                    "extras": {"topM": [(c, r.tolist(), sc) for c, r, sc in I_keys]}}
    else:
        out["I"] = {"center": None, "R": np.zeros_like(out["A"]["R"]),
                    "score": 0.0, "extras": {"topM": []}}

    J_keys = method_J(ir_bin, s, micro, percentiles)
    if J_keys:
        # display: the median point (50%) — i.e. percentiles[len//2]
        mid_idx = min(len(J_keys) // 2, len(J_keys) - 1)
        ctr, R, p = J_keys[mid_idx]
        out["J"] = {"center": ctr, "R": R, "score": p,
                    "extras": {"percentile_points":
                               [(c, r.tolist(), pp) for c, r, pp in J_keys]}}
    else:
        out["J"] = {"center": None, "R": np.zeros_like(out["A"]["R"]),
                    "score": 0.0, "extras": {"percentile_points": []}}

    K_keys = method_K(ir_bin, s, micro, top_m)
    if K_keys:
        ctr, R, scr = K_keys[0]
        out["K"] = {"center": ctr, "R": R, "score": scr,
                    "extras": {"topM": [(c, r.tolist(), sc) for c, r, sc in K_keys]}}
    else:
        out["K"] = {"center": None, "R": np.zeros_like(out["A"]["R"]),
                    "score": 0.0, "extras": {"topM": []}}

    ctr_L, R_L, max_attn = method_L(ir_bin, s, micro)
    out["L"] = {"center": ctr_L, "R": R_L, "score": max_attn, "extras": {}}

    return out


def process_sample(ir_path, rgb_path, meta, out_dir, title_prefix, B,
                   H, W, fps, do_rotate, micro, top_m, novelty_weight,
                   nms_radius, percentiles):
    out_dir.mkdir(parents=True, exist_ok=True)

    ir_raw = np.load(ir_path).astype(np.float64)
    n_ch = (ORDER + 1) ** 2
    if ir_raw.shape[0] < n_ch:
        print(f"    [SKIP] {ir_path.name}: only {ir_raw.shape[0]} channels")
        return
    ir = ir_raw[:n_ch]
    if do_rotate and meta and "rotation" in meta:
        ir = yaw_rotate_ambi(ir, yaw_from_quat_wxyz(meta["rotation"]), ORDER)

    max_sample = dist_to_sample(BINS_M[-1])
    if ir.shape[1] < max_sample:
        print(f"    [SKIP] {ir_path.name}: T={ir.shape[1]} < {max_sample}")
        return
    n_cut = max_sample + 200
    ir_cut = ir[:, :n_cut]

    bins = bin_ranges(BINS_M)

    per_bin = []
    for bi, (s, e) in enumerate(bins):
        ir_bin = ir_cut[:, s:e]
        if ir_bin.shape[1] < micro:
            per_bin.append(None); continue
        methods = run_all_methods(
            ir_bin, s, e, micro, top_m, novelty_weight,
            nms_radius, percentiles,
        )
        for lab, info in methods.items():
            info["E"] = energy_map_from_R(info["R"], B, H, W)
        per_bin.append({
            "bin_idx": bi,
            "sample_range": (s, e),
            "dist_range": (BINS_M[bi], BINS_M[bi+1]),
            "methods": methods,
        })

    # Per-method global peaks (one per method, across all 8 bins)
    peak_by_label = {}
    for lab in METHOD_LABELS:
        vals = [float(r["methods"][lab]["E"].max())
                for r in per_bin if r is not None]
        peak_by_label[lab] = max(vals) if vals else 1e-12
        if peak_by_label[lab] <= 0:
            peak_by_label[lab] = 1e-12

    bg_rgb = np.array(Image.open(rgb_path))[..., :3] if rgb_path else None
    save_raw_ambi(ir_cut, out_dir / "_raw_ambi.png", title=title_prefix)

    # Dump per-bin metadata for downstream analysis
    meta_out = {
        "title": title_prefix,
        "bins_m": BINS_M,
        "micro": micro, "top_m": top_m,
        "novelty_weight": novelty_weight,
        "nms_radius": nms_radius,
        "percentiles": list(percentiles),
        "peak_by_label": peak_by_label,
        "methods": list(METHOD_LABELS),
        "method_names": METHOD_NAMES,
        "bins": [],
    }
    for r in per_bin:
        if r is None:
            meta_out["bins"].append(None); continue
        entry = {
            "bin_idx": r["bin_idx"],
            "sample_range": list(r["sample_range"]),
            "dist_range": list(r["dist_range"]),
            "methods": {},
        }
        for lab, info in r["methods"].items():
            entry["methods"][lab] = {
                "center": info["center"],
                "score": info["score"],
                "R": info["R"].tolist(),
                "E_max": float(info["E"].max()),
                "extras": info["extras"],
            }
        meta_out["bins"].append(entry)
    def _json_default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serializable: {type(o).__name__}")
    with open(out_dir / "bins_meta.json", "w") as f:
        json.dump(meta_out, f, indent=2, default=_json_default)

    frames = []
    for bi, r in enumerate(per_bin):
        if r is None:
            continue
        d0, d1 = r["dist_range"]
        s, e = r["sample_range"]
        methods = r["methods"]
        panels = []
        for lab in METHOD_LABELS:
            info = methods[lab]
            sub = f"bin {d0}–{d1}m"
            if info["center"] is not None:
                sub += f"  ctr={info['center']}"
            if info["score"] is not None:
                sub += f"  s={info['score']:.2f}"
            panels.append((lab, info["E"], sub))
        method_markers = {lab: (methods[lab]["center"], col)
                          for lab, col in MARKER_COLORS.items()
                          if methods[lab]["center"] is not None}
        img = render_frame(panels, ir_cut, bi, bins, method_markers,
                           bg_rgb, peak_by_label, title_prefix,
                           f"bin {bi+1}/{len(bins)}")
        Image.fromarray(img).save(out_dir / f"bin_{bi:02d}_{d0}to{d1}m.png")
        frames.append(img)

    if frames:
        imageio.mimsave(out_dir / "bins_progression.mp4", frames,
                        fps=fps, macro_block_size=1)
    peaks_str = "  ".join(f"{k}={v:.2e}" for k, v in peak_by_label.items())
    print(f"    -> {out_dir.name}: {len(frames)} bin frames")
    print(f"       peaks: {peaks_str}")


# ───── Main ─────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=str, nargs="+", required=True)
    p.add_argument("--out_dir", type=str,
                   default="/home/rvi-lab/workspace/utils/out_ambi_divided")
    p.add_argument("--fps", type=int, default=2,
                   help="Video fps (default 2 -> 4s for 8 bins)")
    p.add_argument("--n_sequences", type=int, default=3)
    p.add_argument("--n_samples_per_seq", type=int, default=1)
    p.add_argument("--no_rotate", action="store_true")
    p.add_argument("--random_samples", action="store_true")
    p.add_argument("--sample_seed", type=int, default=42)
    p.add_argument("--sequence_offset", type=int, default=0)
    p.add_argument("--micro", type=int, default=DEFAULT_MICRO)
    p.add_argument("--top_m", type=int, default=DEFAULT_TOP_M)
    p.add_argument("--novelty_weight", type=float, default=DEFAULT_NOVELTY_W)
    p.add_argument("--nms_radius", type=int, default=DEFAULT_NMS_RADIUS,
                   help=f"NMS radius for method F (default {DEFAULT_NMS_RADIUS})")
    p.add_argument("--percentiles", type=float, nargs="+",
                   default=list(DEFAULT_PERCENTILES),
                   help="Cumulative energy percentiles for method J")
    args = p.parse_args()

    bases = [Path(b) for b in args.base]
    out_root = Path(args.out_dir); out_root.mkdir(parents=True, exist_ok=True)

    print(f"SH basis order={ORDER}, channels={(ORDER+1)**2}, grid={ERP_H}x{ERP_W}")
    B = build_sh_basis(ORDER, ERP_H, ERP_W)

    print(f"\nDistance bins (m): {BINS_M}")
    for i, (s, e) in enumerate(bin_ranges()):
        print(f"  bin {i}  {BINS_M[i]}–{BINS_M[i+1]} m: "
              f"samp {s}–{e}  ({(e-s)/SR*1000:.2f} ms)")

    seqs = pick_sequences(bases, ORDER, args.n_sequences, offset=args.sequence_offset)
    print(f"\nSequences ({len(seqs)}):")
    for b, s, _ in seqs:
        print(f"  - {b.name}/{s.name}")

    for si, (base, scene, ambi_sub) in enumerate(seqs):
        tag = f"{base.name}__{scene.name}"
        print(f"\n[{si+1}/{len(seqs)}] === {tag} ===")
        samples = discover_samples(scene, ambi_sub, ORDER)
        if not samples:
            print("  (no samples)"); continue
        seed = (args.sample_seed + si) if args.random_samples else None
        chosen = pick_samples(samples, args.n_samples_per_seq, seed)
        meta_by_step = load_meta(scene)
        print(f"  {len(chosen)}/{len(samples)} chosen (seed={seed}): "
              f"{[c[0] for c in chosen]}")
        for fidx, ambi_path, rgb_path in chosen:
            process_sample(
                ir_path=ambi_path, rgb_path=rgb_path,
                meta=meta_by_step.get(fidx, {}),
                out_dir=out_root / tag / f"step_{fidx:03d}",
                title_prefix=f"{tag} step{fidx:03d}",
                B=B, H=ERP_H, W=ERP_W, fps=args.fps,
                do_rotate=not args.no_rotate,
                micro=args.micro, top_m=args.top_m,
                novelty_weight=args.novelty_weight,
                nms_radius=args.nms_radius,
                percentiles=tuple(args.percentiles),
            )

    print(f"\nDone. Outputs under: {out_root.resolve()}")


if __name__ == "__main__":
    main()
