# vis_toolkits

Visualization toolkits for **First-Order Ambisonic (FOA) impulse responses** and
**ERP depth maps** — built around SoundSpaces 2.0 / Habitat-Sim data.

Each `vis##_<topic>/` is a self-contained mini-project (script + optional example
data + outputs). Indices are assigned chronologically by concept.

## Layout

| ID | Topic | Concept |
|---|---|---|
| `vis01` | `3d_gterpdepth` | ERP depth → 3D point cloud reconstruction |
| `vis02` | `ambi_rotated` | Yaw-canonical FOA rotation + covariance / RMS-projected directional energy maps. Includes `asis_ambi_corrected.py` (earlier covariance-correction baseline). |
| `vis03` | `radial_depth_check` | ERP depth vs radial depth consistency check + point-cloud comparison |
| `vis04` | `ambi_methods_by_time` (partial 11 of 40 scenes) | 6-panel covariance/RMS comparison across time scales, 3000 frames per IR |
| `vis05` | `ambi_methods_by_distance` (20 scenes) | 12-method distance-bin GT construction comparison (Methods A–L) |

## Run-time environment

All scripts assume the `ss_v2` conda env on the original workstation:

```
torch + torch_harmonics + imageio + matplotlib + numpy + scipy + PIL
```

Datasets read from `/file1/changwoo/matterport3d_0303renew/` (or local
`sound-spaces/` equivalents).

## Heavy outputs

Per-scene rendered frames, MP4 videos, `.npy`, `.ply`, `.zip`, `.wav` and
`vis*/matterport3d_*/`, `vis*/scenario_*/`, `vis*/out/` directories are
gitignored. Regenerate by running each script.

## Background

See `backup_n3_rsync/` for the original n3-server transfer scripts (legacy).
