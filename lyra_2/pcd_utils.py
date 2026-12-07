"""Point-cloud export of the depth registered in the spatial cache during generation.

Every cached frame is unprojected into one world-space cloud, so depth or pose inconsistencies
between frames show up as duplicated walls. The depth is what the rollout registered (GT slices
under ``--depth-backend gt``, predictions under ``maze_da3``), not a re-prediction.

Rollout entries are coloured by the generated pixels, seeded-memory entries (``--pcd-memory``) by
the GT frames; the choice uses each entry's source flag, since when generating the forward leg
both cover the same frame ids. Written per visualized scene as ``scene.ply`` (or
``scene_gsplat.ply`` with ``--pcd-gaussian``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_SH_C0 = 0.28209479177387814  # 3DGS DC band-0 spherical-harmonic coefficient


def backproject_frame(
    depth_hw: torch.Tensor, w2c_44: torch.Tensor, K_33: torch.Tensor, rgb_hw3: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project one frame to world-space points coloured by its own pixels.

    Zero out every pixel to drop (sky, out-of-range) before calling: the point set is defined by
    ``depth > 0`` and the colours use the same mask (both row-major, so the orders match).

    Args:
        depth_hw: Metric depth in maze cells, invalid pixels set to 0.
        w2c_44: World-to-camera matrix for this frame (OpenCV convention).
        K_33: Pixel intrinsics for this frame.
        rgb_hw3: uint8 frame, same H/W as the depth.

    Returns:
        ``(xyz, rgb)`` as float32 ``(N,3)`` world coordinates and uint8 ``(N,3)`` colours.
    """
    from lyra_2.eval_retrieval_audit import _half_pixel_K, _unproject

    # Half-pixel shift: the renderer casts rays through pixel centres.
    pts = _unproject(depth_hw.unsqueeze(0), w2c_44, _half_pixel_K(K_33))
    mask = (depth_hw > 0).cpu().numpy().reshape(-1)
    return pts.cpu().numpy().astype(np.float32), rgb_hw3.reshape(-1, 3)[mask]


def cloud_from_cache(
    cache_ids: list[int],
    cache_depths: torch.Tensor,
    cache_from_mem: list[bool],
    gen_abs: np.ndarray,
    gt_abs: np.ndarray,
    w2c_all: torch.Tensor,
    K_all: torch.Tensor,
    *,
    include_memory: bool = False,
    max_cells: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate the spatial cache's registered frames into one world-space cloud.

    Args:
        cache_ids: Absolute frame id per cache entry (``result["cache_frame_ids"]``).
        cache_depths: ``(M,H,W)`` registered depth per entry (``result["cache_depths"]``).
        cache_from_mem: Per entry, True if it came from the seeded memory rather than the rollout.
        gen_abs: Generated frames in absolute indexing (zero-padded below the seed).
        gt_abs: Ground-truth frames in absolute indexing, used for memory entries.
        w2c_all: ``(T,4,4)`` GT world-to-camera for the episode.
        K_all: ``(T,3,3)`` GT pixel intrinsics.
        include_memory: Also unproject the seeded memory views (the GT forward leg). Off by
            default so the cloud shows only what the model generated.
        max_cells: Depth above this is dropped, matching the backend's own clamp.

    Returns:
        ``(xyz, rgb)`` concatenated over the selected entries; both empty if none qualify.
    """
    n_frames = int(w2c_all.shape[0])
    xyz, rgb = [], []
    for k, (fid, from_mem) in enumerate(zip(cache_ids, cache_from_mem, strict=True)):
        if from_mem and not include_memory:
            continue
        src = gt_abs if from_mem else gen_abs
        if not (0 <= fid < n_frames) or fid >= len(src):
            continue  # a cache id outside the clip cannot be coloured or posed; skip, never guess
        d = cache_depths[k].float()
        if tuple(d.shape) != tuple(src.shape[1:3]):
            continue
        d = d.masked_fill((d < 1e-3) | (d > max_cells), 0.0)
        p, c = backproject_frame(d, w2c_all[fid], K_all[fid], src[fid])
        if len(p):
            xyz.append(p)
            rgb.append(c)

    if not xyz:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    return np.concatenate(xyz), np.concatenate(rgb)


def write_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write a binary little-endian coloured point cloud, the format every PLY viewer reads."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    rec = np.empty(
        len(xyz),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    for i, k in enumerate(("x", "y", "z")):
        rec[k] = xyz[:, i]
    for i, k in enumerate(("red", "green", "blue")):
        rec[k] = rgb[:, i]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def write_gsplat_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray, radius: float = 0.01) -> None:
    """Write the 3DGS property set, for viewers that only parse Gaussian-splat PLYs.

    Each point becomes an isotropic opaque splat, stored as 3DGS stores it (colour as DC spherical
    harmonics, log scale, pre-sigmoid opacity) because viewers apply ``exp`` / ``sigmoid`` on load.

    Args:
        path: Output file.
        xyz: ``(N,3)`` world coordinates.
        rgb: ``(N,3)`` uint8 colours.
        radius: Splat world-space radius in maze cells.
    """
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    f_dc = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / _SH_C0
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rec = np.empty(len(xyz), dtype=[(n, "<f4") for n in names])
    for i, k in enumerate(("x", "y", "z")):
        rec[k] = xyz[:, i]
    for i in range(3):
        rec[f"f_dc_{i}"] = f_dc[:, i]
    rec["opacity"] = 5.0  # sigmoid(5) ~ 0.993
    for i in range(3):
        rec[f"scale_{i}"] = np.log(radius)
    rec["rot_0"] = 1.0
    for i in (1, 2, 3):
        rec[f"rot_{i}"] = 0.0
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              + "".join(f"property float {n}\n" for n in names) + "end_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
