"""Lyra 2.0 reverse-recall evaluation on Memory Maze trajectory-reversal episodes.

The GeoCache counterpart of SMART's reverse-recall evaluation, built on Lyra 2's own AR inference
path. Per episode the spatial memory is seeded with the GT forward + turn legs through the
pipeline's multiview branch, generation starts i2v-style from the last turn frame, and the
backward leg is generated and scored against GT (image metrics at native resolution, FID / FVD
over the run, latent PSNR, a VAE round-trip ceiling and spatial-slot diagnostics).
``--generate-forward`` keeps the same memory but re-generates the forward leg instead.

Outputs go to ``<exp_root>/eval/generate_{reverse,forward}/step{step:06d}_recall{variant}/``:
per-scene ``metrics.json``, ``retrieval.jsonl`` and mp4s, plus ``per_frame_psnr.json`` and
``per_frame_image_metrics.png``. Videos start at the GT seed frame; metrics exclude it.

Usage (from the lyra repo root, on a GPU node; the SMART release drives it through
``scripts/maze/baselines/geocache_eval.sh``):
  python -m lyra_2.tasks.retrieval --experiment maze_small_ftvae_clean_v7 --checkpoint <ckpt dir> --exp-root <dir> --data-root <dir>
  python -m lyra_2.tasks.retrieval --checkpoint ... --exp-root ... --data-root ... --generate-forward
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from pathlib import Path
from types import SimpleNamespace
import imageio.v2 as imageio

import numpy as np
import torch
import tqdm
import yaml

from lyra_2._src.datasets.maze_reversal import MazeReversalDataset, build_reversal_dataloader
from lyra_2._src.datasets.maze_streaming import _dict_collation_fn
from lyra_2._src.inference.lyra2_ar_inference import (
    Lyra2InferencePipeline,
    _decode_new_latent_chunk,
    _get_vae_handles,
    _prime_encoder_cache_with_history,
)
from lyra_2._src.inference.maze_depth import add_cli_args as add_depth_args
from lyra_2._src.inference.maze_depth import backend_from_args, gt_depth_has_prompt_ring
from lyra_2._src.utils.model_loader import assert_config_matches_checkpoint, load_model_from_checkpoint
from lyra_2.pcd_utils import cloud_from_cache, write_gsplat_ply, write_ply

from lyra_2.sample_maze import SLOT_COLORS, _depth_strip, _slots_strip, _to_uint8, _write_video

_LYRA_ROOT = Path(__file__).resolve().parents[2]  # .../src/external/lyra
if str(_LYRA_ROOT.parents[2]) not in sys.path:  # the main SMART repo root
    sys.path.insert(0, str(_LYRA_ROOT.parents[2]))

from src.metrics import FrechetAccumulator, MetricSuite, per_frame_video_metrics  # noqa: E402
from src.metrics.masks import REGIONS, region_masks  # noqa: E402
from src.metrics.suite import _psnr_of_pooled_mse, _psnr_of_weighted_mse, _weighted_mean  # noqa: E402
from src.tasks.reversal_common import VIZ_SIZE, mask_videos  # noqa: E402
from src.metrics.psnr import psnr_from_mse as latent_psnr_from_mse  # noqa: E402
from src.utils.model_cost import cost_report, count_params, format_cost, measure_flops  # noqa: E402
from src.visualization.topdown_maze_map import topdown_video  # noqa: E402

# Ring color of the chunk's retrieval query camera on <tag>_map_slots. Near-black: it must not
# collide with any SLOT_COLORS entry, and it reads on the light-gray floor.
_QUERY_COLOR = (20, 20, 20)

# Half-width of upstream's training exclusion window (spatial_memory_skip_recent), used by
# --slot-policy oracle-far.
_TRAIN_DEAD_ZONE = 16


def _metric_block(m: dict[str, np.ndarray]) -> dict:
    """JSON-ready mean + framewise block, matching src.logger.json_utils.metric_block.

    Reimplemented to avoid importing ``src.logger`` (pulls accelerate and logging backends).
    """
    block = {
        "mean": {k: round(float(np.nanmean(m[k])), 4) for k in ("psnr", "ssim", "lpips")},
        "framewise": {k: [round(float(v), 4) for v in m[k]] for k in ("psnr", "ssim", "lpips")},
    }
    # `mean` averages per-frame dB; `mean_pooled` pools the MSE first (MetricSuite convention).
    if "mse" in m:
        block["mean_pooled"] = {"psnr": round(_psnr_of_pooled_mse([m["mse"]]), 4)}
    return block


def _save_png_frames(out_dir: Path, frames: np.ndarray) -> int:
    """Write ``(T,H,W,3)`` uint8 frames as zero-padded lossless PNGs.

    Args:
        out_dir: Created if absent; one ``%06d.png`` per frame, so the directory drops straight
            into ffmpeg or a figure script.
        frames: The track to write, already in viewing order.

    Returns:
        The number of frames written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        imageio.imwrite(out_dir / f"{i:06d}.png", frame)
    return int(len(frames))


def _leg_means(m: dict[str, np.ndarray], n_turn: int) -> dict:
    """Split per-frame metrics into the first ``n_turn`` frames and the rest."""
    n = int(len(m["psnr"]))
    cut = max(0, min(int(n_turn), n))
    out = {}
    for leg, sl in (("turn", slice(0, cut)), ("bwd", slice(cut, n))):
        seg = {k: m[k][sl] for k in ("psnr", "ssim", "lpips")}
        out[leg] = {"frames": int(len(seg["psnr"]))}
        out[leg].update({
            k: round(float(np.nanmean(v)), 4) if len(v) else None for k, v in seg.items()
        })
    return out


def _depth_arm(args) -> dict:
    """Describe the depth source of this run for the report.

    Multiview seeding always uses simulator depth; the backend only sets the rollout depth for
    generated frames (and the seed frame under ``maze_da3``).
    """
    arm = {"depth_backend": args.depth_backend, "multiview_seed_depth": "gt"}
    if args.depth_backend == "maze_da3":
        arm.update(
            checkpoint=args.maze_depth_checkpoint,
            mode=args.maze_depth_mode,
            precision=args.maze_depth_precision,
            window=args.maze_depth_window,
            anchor=getattr(args, "maze_depth_anchor", "percall"),
        )
    return arm


def _masked_block(acc: list[dict[str, np.ndarray]], regions: tuple[str, ...]) -> dict:
    """Per-region PSNR / SSIM / coverage over the visibility masks.

    LPIPS is not restricted (it pools features over the whole frame). Pooling is weighted by pixel
    count, since masked frames cover different pixel counts; ``coverage`` is the kept fraction.
    """
    present = [r for r in regions if acc and f"n@{r}" in acc[0]]
    if not present:
        return {}

    denom = float(np.sum([np.sum(e["n@frame"]) for e in acc]))
    out: dict = {}
    for r in present:
        cnt = [e[f"n@{r}"] for e in acc]
        mean = {
            "psnr": round(_psnr_of_weighted_mse([e[f"mse@{r}"] for e in acc], cnt), 4),
            "ssim": round(_weighted_mean([e[f"ssim@{r}"] for e in acc], cnt), 4),
            "coverage": round(float(np.sum([np.sum(c) for c in cnt])) / denom, 4) if denom else 0.0,
        }
        block: dict = {"mean": mean}
        if len({c.shape[0] for c in cnt}) == 1:  # episodes of one length share a frame axis
            mse_f = np.stack([e[f"mse@{r}"] for e in acc], 0)
            ssim_f = np.stack([e[f"ssim@{r}"] for e in acc], 0)
            cnt_f = np.stack(cnt, 0)
            frame_f = np.stack([e["n@frame"] for e in acc], 0)
            block["per_frame"] = {
                "psnr": [round(_psnr_of_weighted_mse([mse_f[:, i]], [cnt_f[:, i]]), 4)
                         for i in range(mse_f.shape[1])],
                "ssim": [round(_weighted_mean([ssim_f[:, i]], [cnt_f[:, i]]), 4)
                         for i in range(ssim_f.shape[1])],
                "coverage": [round(float(cnt_f[:, i].sum() / frame_f[:, i].sum()), 4)
                             for i in range(cnt_f.shape[1])],
            }
        out[r] = block
    return out


def _scene_masked(m: dict[str, np.ndarray], regions: tuple[str, ...]) -> dict:
    """One scene's per-region means, the same three numbers :func:`_masked_block` aggregates."""
    return {
        r: {
            "psnr": round(_psnr_of_weighted_mse([m[f"mse@{r}"]], [m[f"n@{r}"]]), 4),
            "ssim": round(_weighted_mean([m[f"ssim@{r}"]], [m[f"n@{r}"]]), 4),
            "coverage": round(float(m[f"n@{r}"].sum() / max(m["n@frame"].sum(), 1)), 4),
        }
        for r in regions
        if f"n@{r}" in m
    }


def _agg_by_leg(leg_acc: list[dict]) -> dict:
    """Average per-episode :func:`_leg_means` blocks into one turn/bwd summary."""
    out = {}
    for leg in ("turn", "bwd"):
        out[leg] = {"frames": int(np.mean([e[leg]["frames"] for e in leg_acc]))}
        for k in ("psnr", "ssim", "lpips"):
            vals = [e[leg][k] for e in leg_acc if e[leg][k] is not None]
            out[leg][k] = round(float(np.nanmean(vals)), 4) if vals else None
    return out


def _to_uint8_scaled(video_b3thw: torch.Tensor, size: int) -> np.ndarray:
    """Convert (B,3,T,H,W) [-1,1] to (T,H,W,3) uint8 for the first batch element.

    Matches SMART's ``decode_uint8``: convert to [0,1], optionally bilinear-resize (``size <= 0``
    keeps native), then quantize. The order matters for SSIM / LPIPS.
    """
    v01 = (video_b3thw[0].permute(1, 0, 2, 3).float().clamp(-1, 1) + 1.0) * 0.5  # (T,3,H,W)
    if size > 0 and (int(v01.shape[-1]) != size or int(v01.shape[-2]) != size):
        v01 = torch.nn.functional.interpolate(v01, size=(size, size), mode="bilinear", align_corners=False)
    u8 = v01.mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()  # (T,3,size,size)
    return u8.transpose(0, 2, 3, 1)


def _ar_args(args, num_frames: int, multiview_ids: list[int] | None = None) -> SimpleNamespace:
    """Build the argparse-like namespace the AR pipeline reads.

    Mirrors ``sample_maze._ar_args`` plus ``multiview_ids``: indices into ``multiview_data`` that
    the multiview branch seeds the spatial cache with at init. ``--no-cache-update`` only stops
    spatial cache writes; ``buffer_depth_latest`` is still tracked.
    """
    return SimpleNamespace(
        context_parallel_size=1,
        num_frames=num_frames,
        guidance=args.guidance,
        shift=args.shift,
        num_sampling_step=args.num_steps,
        seed=args.seed,
        fps=args.fps,
        offload=False,
        use_dmd_scheduler=False,
        ablate_same_t5=False,
        multiview_ids=multiview_ids,
        num_retrieval_views=int(args.num_retrieval_views),
        warp_chunk_size=None,
        disable_cache_update=not bool(args.cache_update),
        depth_backend=args.depth_backend,
        maze_depth_anchor=getattr(args, "maze_depth_anchor", "percall"),
        clamp_reencode=bool(getattr(args, "clamp_reencode", False)),
        offload_da3_diffusion=False,
    )


def _viz_upscale(v: np.ndarray, size: int = VIZ_SIZE) -> np.ndarray:
    """Upscale (T,H,W,3) frames by integer repetition (nearest), for viewing only.

    Nearest keeps the categorical mask colours intact; metrics always use native frames.
    """
    k = max(1, int(size) // max(int(v.shape[1]), 1))
    return v if k == 1 else v.repeat(k, axis=1).repeat(k, axis=2)


# Colour-ramp ceiling for depth_<src>.mp4, in maze cells; lower than the cache's 15-cell cap so
# typical maze depths use the full ramp.
_DEPTH_VIZ_CELLS = 8.0


def _depth_panel(
    rgb_abs: np.ndarray, frame_ids: list[int], depths: torch.Tensor, chunk_of: list[str],
    max_cells: float, label: str,
) -> np.ndarray:
    """[RGB | colorized depth] tile per frame, upscaled for viewing.

    The depth column uses a fixed 0..max_cells turbo ramp (blue = near, red = far, black = invalid
    or sky), so colours compare across frames and depth backends.
    The depth source, absolute frame id and AR chunk are stamped on every tile.

    Args:
        rgb_abs: (L,H,W,3) uint8 frames in absolute index space (the frame each depth belongs to).
        frame_ids: Absolute frame id per tile.
        depths: (N,H,W) float depths in maze cells, same order as frame_ids.
        chunk_of: Per-tile chunk label ("seed" or "chunk <i>").
        max_cells: Ramp ceiling in maze cells.
        label: Depth source stamped on the tiles, e.g. "gt" or "da3".

    Returns:
        (N, S, 2S, 3) uint8 with S = VIZ_SIZE.
    """
    from matplotlib import colormaps
    from PIL import Image, ImageDraw, ImageFont

    cmap = colormaps["turbo"]
    font = ImageFont.load_default(size=14)
    legend = f"0 (blue) .. {max_cells:g}+ (red) cells, black = invalid"
    out = []
    for k, fid in enumerate(frame_ids):
        d = depths[k].numpy()
        col = (cmap((d / float(max_cells)).clip(0.0, 1.0))[..., :3] * 255.0).round().astype(np.uint8)
        col[d <= 0] = 0
        tile = np.concatenate(_viz_upscale(np.stack([rgb_abs[min(fid, len(rgb_abs) - 1)], col])), axis=1)
        im = Image.fromarray(tile)
        dr = ImageDraw.Draw(im)
        x0 = tile.shape[1] // 2 + 4
        for text, y in ((f"depth {label}  f{fid}  {chunk_of[k]}", 3), (legend, tile.shape[0] - 19)):
            dr.text((x0 + 1, y + 1), text, fill=(0, 0, 0), font=font)  # dark backing for legibility
            dr.text((x0, y), text, fill=(255, 255, 255), font=font)
        out.append(np.array(im))
    return np.stack(out)


def _pad_frames(model) -> tuple[int, int]:
    """Return the AR pipeline's history pad as (repeat_pixels, start_index).

    ``repeat_pixels`` seed copies occupy latent slots 0..T_hist-1, and absolute frame ``f`` then
    lives at pixel position ``start_index + f`` -- the index space shared by ``history_frames``,
    ``build_outputs()["video"]`` and :func:`_clip_latents`.
    """
    fpl = int(model.framepack_num_frames_per_latent)
    t_hist = int(model.framepack_total_max_num_latent_frames) - int(model.framepack_num_new_latent_frames)
    return (t_hist - 1) * fpl + 1, (t_hist - 1) * fpl


def _clip_latents(model, video: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Encode ``video[:, :, :n_frames]`` on the pipeline's padded latent grid.

    Reproduces the prefill's front pad so the returned latents share an index space with
    ``pipeline.history_latents``. Used for the GT reference latents and the round-trip ceiling.
    Call only after the rollout: it resets the live VAE encoder cache.
    """
    repeat_pixels, _ = _pad_frames(model)
    _, vae_wrap, vae_core = _get_vae_handles(model)
    padded = torch.cat(
        [video[:, :, :1].repeat(1, 1, repeat_pixels, 1, 1), video[:, :, 1:n_frames]], dim=2
    )
    latents, _ = _prime_encoder_cache_with_history(padded, vae_wrap, vae_core, model, False)
    return latents


def _decode_clip_latents(model, latents: torch.Tensor) -> torch.Tensor:
    """Stream-decode a padded latent stack and strip the pad, giving absolute-frame (B,3,T,H,W)."""
    _, vae_wrap, vae_core = _get_vae_handles(model)
    vae_core.clear_cache()
    px = _decode_new_latent_chunk(
        vae_wrap, vae_core, [None] * vae_core._conv_num, latents, 0, model, False
    )
    return px[:, :, _pad_frames(model)[1] :]


def _slot_stats(
    slot_ids: np.ndarray, from_mem: np.ndarray, batch: dict, gen_first: int, chunk_px: int, device: str
) -> dict:
    """Per-AR-step spatial-slot diagnostics.

    Args:
        slot_ids: (S, n_slots) absolute retrieved frame ids; -1 = unfilled (left-padding).
        from_mem: (S, n_slots) bool; the slot came from the seeded memory pool rather than the
            rollout's own cache additions (read from the cache id's sign, since under
            ``--generate-forward`` both cover the same absolute frames).
        batch: The episode batch (needs ``depth``, ``camera_w2c``, ``intrinsics``, ``agent_pos``,
            ``agent_dir``).
        gen_first: First generated absolute frame index.
        chunk_px: Pixel frames per AR step.

    Returns:
        Scalar means plus the per-step ``filled`` curve. ``covis`` is the fraction of the target
        view's valid-depth pixels a slot truly shares with it (measured against the target's OWN GT
        depth, so behind-wall frames are correctly rejected); ``dead`` counts slots below
        ``covis < 0.01``, including unfilled ones, i.e. the wasted fraction of the memory budget.
    """
    from lyra_2.eval_retrieval_audit import _oracle_covis, _unproject, _yaw_deg, _yaw_delta

    # Always simulator depth, also under maze_da3: the co-visibility oracle is a measurement, not
    # conditioning, so it must not depend on the depth backend.
    depth = batch["depth"].to(device).float()
    w2c = batch["camera_w2c"][0].to(device).float()
    K = batch["intrinsics"][0].to(device).float()
    pos = batch["agent_pos"][0].cpu().numpy()
    yaws = _yaw_deg(batch["agent_dir"][0].cpu().numpy())
    n_slots = int(slot_ids.shape[1])

    filled, covis, dead, ages, dists, dyaws, from_gt = [], [], [], [], [], [], []
    for s in range(int(slot_ids.shape[0])):
        target = min(gen_first + chunk_px * s + chunk_px - 1, int(w2c.shape[0]) - 1)
        ids = [(int(f), bool(m)) for f, m in zip(slot_ids[s], from_mem[s], strict=True) if int(f) >= 0]
        filled.append(len(ids))
        gt_now = depth[0, target, 0]
        n_valid = max(int((gt_now > 0).sum()), 1)
        n_dead = n_slots - len(ids)  # unfilled slots carry no information either
        for f, mem in ids:
            pts = _unproject(depth[0, f], w2c[f], K[f])
            frac = float(_oracle_covis(pts, w2c[target], K[target], gt_now, 0.10).sum()) / n_valid
            covis.append(frac)
            n_dead += int(frac < 0.01)
            ages.append(target - f)
            dists.append(float(np.linalg.norm(pos[f] - pos[target])))
            dyaws.append(_yaw_delta(float(yaws[f]), float(yaws[target])))
            from_gt.append(float(mem))
        dead.append(n_dead / n_slots)

    def _mn(v):
        return float(np.mean(v)) if v else float("nan")

    return {
        "slots_filled": _mn(filled),
        "slots_filled_per_step": [int(x) for x in filled],
        "frac_from_gt_forward": _mn(from_gt),
        "slot_covis": _mn(covis),
        "dead_slot_frac": _mn(dead),
        "slot_age": _mn(ages),
        "slot_dist_cells": _mn(dists),
        "slot_abs_dyaw_deg": _mn(dyaws),
    }


def _mv_frame_ids(mem_end: int, stride: int, seed: int) -> list[int]:
    """Return the memory-span frames to seed the spatial memory with, in multiview-slot order.

    The multiview branch maps ``mv_ids[i]`` to cache id ``-(i+1)`` and uses ``mv_ids[0]``'s depth
    as the initial buffer depth, so index 0 must be the rollout's seed frame. The rest is the
    stride lattice over ``[0, mem_end)``, frame 0 always included.
    """
    lattice = sorted({f for f in range(mem_end) if f == 0 or f % max(int(stride), 1) == 0} - {seed})
    return [seed, *lattice]


def _translate_slot_ids(ids: np.ndarray, mv_ids: list[int], base: int) -> np.ndarray:
    """Map pipeline-space retrieved frame ids to absolute episode frame ids.

    Negative ids are multiview cache slots (``-(i+1) -> mv_ids[i]``); non-negative ids are
    pipeline-local and offset by ``base``, the absolute frame of local index 0. -1 marks an
    unfilled slot (it is also multiview slot 0, the seed, which is therefore not counted).
    """
    out = ids.copy()
    for idx, v in np.ndenumerate(ids):
        v = int(v)
        if v == -1:
            out[idx] = -1
        elif v < -1:
            out[idx] = mv_ids[-v - 1]
        else:
            out[idx] = base + v
    return out


def _seed_multiview_cache(pipe, mem: dict, mv_ids: list[int]) -> None:
    """Add the memory-span views to the spatial cache under negative ids.

    ``Lyra2InferencePipeline.__init__`` does this from ``multiview_data``, but
    ``prefill_from_ground_truth`` installs a fresh cache, so callers that prefill must re-seed.
    """
    for i, src in enumerate(mv_ids):
        neg = -(i + 1)
        d = mem["depth"][:, src].to(torch.float32)
        if d.dim() == 3:
            d = d.unsqueeze(1)
        pipe.retrieval_cache.add(
            d, mem["camera_w2c"][:, src].to(torch.float32),
            mem["intrinsics"][:, src].to(torch.float32), latent_index=neg, frame_id=neg,
        )
        pipe.retrieval_cache.store_rgb(neg, mem["video"][:, :, src].to(torch.float32))


def _warm_start_chunks(args, orig: int, chunk_px: int) -> int:
    """Return how many GT chunks of temporal history to prefill before generating.

    0 is the i2v start (the default); forward-leg generation starts at frame 0, so it is always 0.
    """
    n = int(getattr(args, "warm_start_chunks", 0) or 0)
    return max(0, min(n, orig // chunk_px))


def _install_slot_policy(pipe, policy: str, mv_ids: list[int], base: int, n_slots: int) -> None:
    """Override what the spatial cache retrieves.

    - ``none``: return nothing, so every slot falls back to left-padding (frame 0 repeated).
    - ``oracle-exact``: fill every slot from the frames nearest the target.
    - ``oracle-far``: fill every slot from at least ``_TRAIN_DEAD_ZONE`` frames away.

    Entries are returned worst-first, matching ``Sparse3DCache.retrieve``.
    """
    if policy == "model":
        return
    cache = pipe.retrieval_cache
    # Multiview slot i lives at cache id -(i+1); latent_index == frame_id for those entries.
    abs_to_cache = {f: -(i + 1) for i, f in enumerate(mv_ids)}

    def _policy_retrieve(*_a, **kw):
        if policy == "none":
            return []
        # debug_tag is the pipeline-local retrieval target; absolute is base + tag, where base is
        # the frame local index 0 sits on (the seed, or the warm-start origin before it).
        target = base + int(kw.get("debug_tag", 0))
        cands = sorted(
            (f for f in abs_to_cache if abs(f - target) >= (_TRAIN_DEAD_ZONE if policy == "oracle-far" else 0)),
            key=lambda f: abs(f - target),
        )[:n_slots]
        return [(abs_to_cache[f], abs_to_cache[f]) for f in reversed(cands)]

    cache.retrieve = _policy_retrieve


class _RmsAccumulator:
    """Streaming RMS of hooked module outputs; sums stay on-device, one sync at read time."""

    def __init__(self) -> None:
        self._sumsq = None
        self._count = 0

    def reset(self) -> None:
        self._sumsq, self._count = None, 0

    def hook(self, module, inputs, output):
        ss = output.detach().float().pow(2).sum()
        self._sumsq = ss if self._sumsq is None else self._sumsq + ss
        self._count += output.numel()

    def rms(self) -> float:
        if not self._count:
            return float("nan")
        return float((self._sumsq / self._count).sqrt().item())


def _instrument_conditioning(model, ablate: str) -> tuple[_RmsAccumulator, _RmsAccumulator]:
    """Hook every block's cam / buffer encoder for optional output zeroing and RMS logging.

    ``ablate='buffer'`` zeroes the correspondence K/Q bias (``buffer_encoder``), ``'plucker'`` the
    camera-ray K/Q bias (``cam_encoder``). Hooks are used because ``Lyra2Model.build_net``
    overwrites the config knobs. Ablation hooks register first, so an ablated encoder reports an
    RMS of exactly 0. The buffer RMS is measured before the validity mask.
    """

    def _zero(module, inputs, output):
        return torch.zeros_like(output)

    cam_acc, buf_acc = _RmsAccumulator(), _RmsAccumulator()
    n_blocks = 0
    for _name, module in model.net.named_modules():
        if type(module).__name__ != "Lyra2AttentionBlock":
            continue
        n_blocks += 1
        if module.cam_encoder is not None:
            if ablate in ("plucker", "both"):
                module.cam_encoder.register_forward_hook(_zero)
            module.cam_encoder.register_forward_hook(cam_acc.hook)
        if module.buffer_encoder is not None:
            if ablate in ("buffer", "both"):
                module.buffer_encoder.register_forward_hook(_zero)
            module.buffer_encoder.register_forward_hook(buf_acc.hook)
    print(f"[retrieval] conditioning hooks on {n_blocks} attention blocks (ablate={ablate})")
    return cam_acc, buf_acc



def _attention_flops(model, tokens: int, forwards: int) -> int:
    """Return analytic self-attention FLOPs.

    The TransformerEngine attention kernel is not visible to the FLOP counter. Counted like
    torch's ``sdpa_flop_count``: ``4 * S^2 * H * d`` per block per forward. Cross-attention is
    disabled and not counted.
    """
    net = model.net
    n_heads = int(net.num_heads)
    head_dim = int(net.dim) // n_heads
    per_block = 4 * (tokens ** 2) * n_heads * head_dim
    return int(per_block * len(net.blocks) * forwards)


def _cost_payload(model, aten: int | None, per_op: dict, shape: dict, attn: int | None) -> dict:
    """Build the cost report for the DiT with the analytic attention term reported separately.

    Parameters are counted for ``model.net``; the total including VAE and conditioner is added.
    """
    rep = cost_report(model.net, aten_flops=aten, gsa=None, shape=shape, per_op=per_op)
    rep["params_including_vae_and_conditioner"] = int(
        sum(p.numel() for p in model.parameters())
    )
    if aten is not None:
        f = rep["flops"]
        f.pop("gsa_analytic", None)
        f["attention_analytic"] = None if attn is None else int(attn)
        f["total"] = int(aten + (attn or 0))
        f["note"] = (
            "aten_measured excludes the TransformerEngine DotProductAttention kernel "
            "(invisible to __torch_dispatch__); attention_analytic supplies that term"
        )
    return rep


@torch.no_grad()
def _run_episode(
    model, batch: dict, args, *, mem_end: int, orig: int, n_chunks: int, log_prefix: str,
    maze_depth=None, mem_batch: dict | None = None, cost_sink: dict | None = None,
) -> dict:
    """Seed the spatial memory with the GT memory span, then AR-generate from ``orig``.

    The span ``[0, mem_end)`` enters only the spatial cache (multiview branch, simulator depth);
    the temporal buffer starts i2v-style from the seed frame ``orig``. ``orig = mem_end - 1``
    generates the backward leg, ``orig = 0`` the forward leg. The pipeline's frame index j is
    absolute frame ``orig + j``.

    Args:
        model: The maze Lyra2 model.
        batch: Episode batch whose cameras drive the rollout.
        args: Parsed CLI arguments.
        mem_end: End of the memory span.
        orig: Absolute seed frame.
        n_chunks: Number of AR chunks to generate.
        log_prefix: Progress-bar label.
        maze_depth: Predicted-depth backend, or None for simulator depth.
        mem_batch: Episode to seed the memory from instead of ``batch`` (``--memory-from-scene``).
        cost_sink: If given, filled with FLOP measurements from a separate pipeline.

    Returns:
        ``build_outputs``' dict plus ``gen_latents``, ``n_lat_seed``, ``orig``, cache / slot ids
        translated to absolute frames, and ``*_from_mem`` source flags for those ids.
    """
    chunk_px = int(model.framepack_num_new_video_frames)
    mv_ids = _mv_frame_ids(mem_end, args.prefill_stride, orig)
    mem = batch if mem_batch is None else mem_batch
    # Warm start: base the local axis `warm_px` frames before the seed so the temporal slots hold
    # real preceding frames instead of seed copies. Generation still begins at orig + 1.
    warm_px = chunk_px * _warm_start_chunks(args, orig, chunk_px)
    hist0 = orig - warm_px
    ar_args = _ar_args(args, 1 + warm_px + chunk_px * n_chunks, multiview_ids=mv_ids)
    pred = args.depth_backend == "maze_da3"
    cam_sl = batch["camera_w2c"][:, hist0:]
    k_sl = batch["intrinsics"][:, hist0:]
    dep_sl = batch["depth"][:, hist0:]

    def _make_pipe():
        """Build a pipeline in the pre-rollout state (used for the separate FLOP measurement)."""
        p = Lyra2InferencePipeline(
            model=model,
            args=ar_args,
            first_frame=batch["video"][:, :, hist0 : hist0 + 1],
            first_depth=None if pred else dep_sl[:, 0],
            first_cam_w2c=cam_sl[:, 0],
            first_intrinsics=k_sl[:, 0],
            base_t5_text_embeddings=batch["t5_text_embeddings"],
            base_neg_t5_text_embeddings=batch["neg_t5_text_embeddings"],
            padding_mask=batch.get("padding_mask", None),
            fps=batch.get("fps", None),
            # Memory span only (forward + turn legs), with its own poses, so --memory-from-scene
            # can substitute another episode.
            multiview_data={
                "video": mem["video"][:, :, :mem_end],
                "depth": mem["depth"][:, :mem_end].float(),  # always simulator depth
                "camera_w2c": mem["camera_w2c"][:, :mem_end],
                "intrinsics": mem["intrinsics"][:, :mem_end],
            },
            gt_depth=None if pred else dep_sl,
            maze_depth=maze_depth,
        )
        if warm_px:
            p.prefill_from_ground_truth(
                video=batch["video"][:, :, hist0:], depth=None if pred else dep_sl,
                camera_w2c=cam_sl, intrinsics=k_sl, n_prefill=1 + warm_px,
            )
            _seed_multiview_cache(p, mem, mv_ids)  # prefill installs a fresh cache
        _install_slot_policy(p, args.slot_policy, mv_ids, hist0, int(model.framepack_num_spatial_hist))
        return p

    # Latent count of a one-frame prefix (T_hist), taken before any warm-start prefill to match
    # _clip_latents(gt[orig:], ...); the post-prefill count slices the generated tail.
    pipe = Lyra2InferencePipeline(
        model=model, args=ar_args, first_frame=batch["video"][:, :, hist0 : hist0 + 1],
        first_depth=None if pred else dep_sl[:, 0], first_cam_w2c=cam_sl[:, 0],
        first_intrinsics=k_sl[:, 0], base_t5_text_embeddings=batch["t5_text_embeddings"],
        base_neg_t5_text_embeddings=batch["neg_t5_text_embeddings"],
        padding_mask=batch.get("padding_mask", None), fps=batch.get("fps", None),
        multiview_data={
            "video": mem["video"][:, :, :mem_end],
            "depth": mem["depth"][:, :mem_end].float(),
            "camera_w2c": mem["camera_w2c"][:, :mem_end],
            "intrinsics": mem["intrinsics"][:, :mem_end],
        },
        gt_depth=None if pred else dep_sl, maze_depth=maze_depth,
    )
    n_lat_seed = int(pipe.history_latents.shape[2])
    if warm_px:
        pipe.prefill_from_ground_truth(
            video=batch["video"][:, :, hist0:], depth=None if pred else dep_sl,
            camera_w2c=cam_sl, intrinsics=k_sl, n_prefill=1 + warm_px,
        )
        _seed_multiview_cache(pipe, mem, mv_ids)
    n_lat_hist = int(pipe.history_latents.shape[2])
    _install_slot_policy(
        pipe, args.slot_policy, mv_ids, hist0, int(model.framepack_num_spatial_hist)
    )

    if cost_sink is not None:
        # Measure FLOPs on a separate pipeline; the counter must not wrap the scored rollout.
        probe = _make_pipe()
        aten, per_op = measure_flops(
            lambda: probe.autoregressive_step(
                cam_w2c_chunk=cam_sl[:, 1 + warm_px : 1 + warm_px + chunk_px],
                intrinsics_chunk=k_sl[:, 1 + warm_px : 1 + warm_px + chunk_px],
                t5_text_embeddings=batch["t5_text_embeddings"],
                neg_t5_text_embeddings=batch["neg_t5_text_embeddings"],
                is_last_step=True,
            )
        )
        cost_sink.update(aten=aten, per_op=per_op, n_chunks=n_chunks)
        del probe
        torch.cuda.empty_cache()

    warp_buf_frac: list[float] = []
    warp_slot_fracs: list[list[float]] = []
    for i in tqdm.tqdm(range(n_chunks), desc=log_prefix):
        s = 1 + pipe.ar_idx * chunk_px
        # Key the noise seed to the chunk index from the seed frame (the sampler uses
        # `args.seed + ar_idx`), so a warm start does not change the noise draws.
        pipe.args.seed = int(args.seed) + i - int(pipe.ar_idx)
        # Clear so a step that retrieves no slots does not re-report the previous fractions.
        model._latest_buffer_warp_valid_frac = None
        model._latest_spatial_warp_valid_fracs = None
        pipe.autoregressive_step(
            cam_w2c_chunk=cam_sl[:, s : s + chunk_px],
            intrinsics_chunk=k_sl[:, s : s + chunk_px],
            t5_text_embeddings=batch["t5_text_embeddings"],
            neg_t5_text_embeddings=batch["neg_t5_text_embeddings"],
            is_last_step=(i == n_chunks - 1),
        )
        bf = model._latest_buffer_warp_valid_frac
        sf = model._latest_spatial_warp_valid_fracs
        warp_buf_frac.append(float(bf.item()) if bf is not None else float("nan"))
        warp_slot_fracs.append([float(x) for x in sf.tolist()] if sf is not None else [])

    # build_outputs deletes history_latents, so capture the generated tail first.
    gen_latents = pipe.history_latents[:, :, n_lat_hist:].detach().float().cpu()
    # Depth as registered in the spatial cache, keyed by absolute frame id. There is no padding
    # here, so -1 is multiview slot 0 (the seed).
    raw_cache = [int(i) for i in pipe.retrieval_cache._frame_ids]
    cache_ids = [mv_ids[-v - 1] if v < 0 else hist0 + v for v in raw_cache]
    cache_depths = (
        torch.stack([d[0, 0].float().cpu() for d in pipe.retrieval_cache._depths])
        if pipe.retrieval_cache._depths else None
    )
    result = pipe.build_outputs(None, log_prefix)
    if warm_px:
        # Re-anchor every frame axis on the seed, so frame 0 is the GT seed at orig.
        result["video"] = result["video"][:, :, warm_px:].contiguous()
        for k in ("warp_video", "warp_video_merged"):
            if result.get(k) is not None:
                # One entry per generated frame plus a leading frame copied from local 0, which
                # is the only one that needs re-pointing.
                result[k] = torch.cat(
                    [result["video"][:, :, :1], result[k][:, :, 1:]], dim=2
                ).contiguous()
    slot_ids = result.get("spatial_slot_ids")
    if slot_ids is not None:
        raw_slots = np.asarray(slot_ids)
        # Source of each entry from the untranslated sign (absolute ids are ambiguous under
        # --generate-forward); -1 is the unfilled marker, hence ``< -1``.
        result["spatial_slot_from_mem"] = raw_slots < -1
        result["spatial_slot_ids"] = _translate_slot_ids(raw_slots, mv_ids, hist0)
    result["gen_latents"] = gen_latents
    result["n_lat_seed"] = n_lat_seed
    result["orig"] = orig
    result["cache_frame_ids"] = cache_ids
    result["cache_from_mem"] = [v < 0 for v in raw_cache]
    result["cache_depths"] = cache_depths
    result["warp_buf_frac"] = warp_buf_frac
    result["warp_slot_fracs"] = warp_slot_fracs
    return result


@torch.no_grad()
def _run_episode_teacher_forced(
    model, batch: dict, args, *, mem_end: int, orig: int, n_chunks: int, log_prefix: str,
    maze_depth=None, mem_batch: dict | None = None,
) -> dict:
    """Regenerate every chunk from a ground-truth history, mirroring ``validation_step``.

    Before each step ``prefill_from_ground_truth`` rebuilds the temporal buffer from GT and the
    same multiview views as :func:`_run_episode` are re-seeded, so only the temporal history
    differs from the AR rollout. Arrays are sliced from ``orig`` so ``n_prefill`` always meets
    the ``(n_prefill - 1) % chunk_px == 0`` requirement. ``is_last_step=True`` skips the cache
    update, since the next prefill rebuilds the cache anyway.
    """
    chunk_px = int(model.framepack_num_new_video_frames)
    n_slots = int(model.framepack_num_spatial_hist)
    mem = batch if mem_batch is None else mem_batch
    mv_ids = _mv_frame_ids(mem_end, args.prefill_stride, orig)
    pred = args.depth_backend == "maze_da3"

    # Local frame space: index j is absolute hist0 + j, as in _run_episode.
    warm_px = chunk_px * _warm_start_chunks(args, orig, chunk_px)
    hist0 = orig - warm_px
    vid_sl = batch["video"][:, :, hist0:]
    cam_sl = batch["camera_w2c"][:, hist0:]
    k_sl = batch["intrinsics"][:, hist0:]
    dep_sl = batch["depth"][:, hist0:]

    ar_args = _ar_args(args, 1 + warm_px + chunk_px * n_chunks, multiview_ids=None)
    pipe = Lyra2InferencePipeline(
        model=model,
        args=ar_args,
        first_frame=vid_sl[:, :, :1],
        first_depth=None if pred else dep_sl[:, 0],
        first_cam_w2c=cam_sl[:, 0],
        first_intrinsics=k_sl[:, 0],
        base_t5_text_embeddings=batch["t5_text_embeddings"],
        base_neg_t5_text_embeddings=batch["neg_t5_text_embeddings"],
        padding_mask=batch.get("padding_mask", None),
        fps=batch.get("fps", None),
        gt_depth=None if pred else dep_sl,
        maze_depth=maze_depth,
    )
    n_lat_seed = int(pipe.history_latents.shape[2])
    n_new_lat = int(model.framepack_num_new_latent_frames)

    gen_chunks, gen_lats, slot_rows = [], [], []
    warp_buf_frac: list[float] = []
    warp_slot_fracs: list[list[float]] = []
    for i in tqdm.tqdm(range(n_chunks), desc=log_prefix):
        n_prefill = 1 + warm_px + i * chunk_px
        pipe.prefill_from_ground_truth(
            video=vid_sl, depth=None if pred else dep_sl,
            camera_w2c=cam_sl, intrinsics=k_sl, n_prefill=n_prefill,
        )
        _seed_multiview_cache(pipe, mem, mv_ids)  # prefill installs a fresh cache
        # Key the noise seed to the chunk index from the seed frame, as in _run_episode.
        pipe.args.seed = int(args.seed) + i - int(pipe.ar_idx)
        model._latest_buffer_warp_valid_frac = None
        model._latest_spatial_warp_valid_fracs = None
        pipe.autoregressive_step(
            cam_w2c_chunk=cam_sl[:, n_prefill : n_prefill + chunk_px],
            intrinsics_chunk=k_sl[:, n_prefill : n_prefill + chunk_px],
            t5_text_embeddings=batch["t5_text_embeddings"],
            neg_t5_text_embeddings=batch["neg_t5_text_embeddings"],
            is_last_step=True,
        )
        s = int(pipe.start_index) + n_prefill
        gen_chunks.append(pipe.history_frames[:, :, s : s + chunk_px].detach().float().cpu())
        gen_lats.append(pipe.history_latents[:, :, -n_new_lat:].detach().float().cpu())

        # Slot ids are left-padded with video_indices[0]; only the last `cnt` are real retrievals.
        ids = [int(x) for x in (getattr(model, "_latest_spatial_slot_ids", None) or [])]
        cnt = int(getattr(model, "_latest_spatial_retrieved_count", 0) or 0)
        row = np.full(n_slots, -1, dtype=np.int64)
        if cnt > 0 and ids:
            real = ids[-cnt:]
            row[n_slots - len(real) :] = real
        slot_rows.append(row)

        bf = model._latest_buffer_warp_valid_frac
        sf = model._latest_spatial_warp_valid_fracs
        warp_buf_frac.append(float(bf.item()) if bf is not None else float("nan"))
        warp_slot_fracs.append([float(x) for x in sf.tolist()] if sf is not None else [])

    raw_slots = np.stack(slot_rows) if slot_rows else None
    raw_cache = [int(i) for i in pipe.retrieval_cache._frame_ids]
    cache_depths = (
        torch.stack([d[0, 0].float().cpu() for d in pipe.retrieval_cache._depths])
        if pipe.retrieval_cache._depths else None
    )
    return {
        # Seed + the per-chunk generations, in the same layout build_outputs would return. The seed
        # is the frame at ``orig``, which under a warm start is `warm_px` into the local axis.
        "video": torch.cat(
            [vid_sl[:, :, warm_px : warm_px + 1].detach().float().cpu(), *gen_chunks], dim=2
        ),
        "gen_latents": torch.cat(gen_lats, dim=2) if gen_lats else None,
        "n_lat_seed": n_lat_seed,
        "orig": orig,
        "spatial_slot_ids": (
            _translate_slot_ids(raw_slots, mv_ids, hist0) if raw_slots is not None else None
        ),
        "spatial_slot_from_mem": (raw_slots < -1) if raw_slots is not None else None,
        "cache_frame_ids": [mv_ids[-v - 1] if v < 0 else hist0 + v for v in raw_cache],
        "cache_from_mem": [v < 0 for v in raw_cache],
        "cache_depths": cache_depths,
        "warp_buf_frac": warp_buf_frac,
        "warp_slot_fracs": warp_slot_fracs,
    }


def _plot_curves(out_dir: Path, curves: dict[str, np.ndarray], n_turn: int, n_eps: int, title: str) -> None:
    """Write the per-frame metric panels (best-effort; plotting never fails the evaluation)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panels = [("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("lpips", "LPIPS"), ("filled", "slots filled")]
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (key, ylabel) in zip(axes.flat, panels, strict=True):
            if key in curves:
                ax.plot(curves[key], lw=1.0, label="generation")
            if key == "psnr" and "psnr_ceiling" in curves:
                ax.plot(curves["psnr_ceiling"], lw=1.0, ls="--", label="VAE round-trip ceiling")
            if n_turn > 0:
                ax.axvspan(0, n_turn, color="k", alpha=0.10, lw=0, label=f"turn ({n_turn} fr)")
                ax.axvline(n_turn, color="k", ls=":", lw=0.8)
            ax.set_xlabel("generated frame index (0 = first generated frame)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"{title} ({n_eps} episodes)")
        fig.tight_layout()
        fig.savefig(out_dir / "per_frame_image_metrics.png", dpi=150)
        plt.close(fig)
        print(f"[retrieval] wrote {out_dir / 'per_frame_image_metrics.png'}")
    except Exception as e:  # noqa: BLE001 -- plotting is best-effort
        print(f"[retrieval] per-frame plot skipped: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lyra2 reverse-recall probe on Memory-Maze.")
    ap.add_argument("--experiment", default="maze_small_ftvae_clean_v7")
    ap.add_argument("--checkpoint", required=True, help="DCP checkpoint DIRECTORY, e.g. .../iter_000006000")
    ap.add_argument(
        "--data-root",
        required=True,
        help="Parent dir of the per-length reversal variants (<variant>x64x64). A direct directory "
        "containing *.tar is also accepted.",
    )
    ap.add_argument("--variant", default="401", choices=["101", "201", "401", "801", "1601", "3201"],
                    help="Forward-leg length; picks <data-root>/<variant>x64x64.")
    ap.add_argument("--num-scenes", type=int, default=8, help="Episodes to probe.")
    ap.add_argument(
        "--shard",
        default=None,
        metavar="I/K",
        help="Run only episodes ep with ep %% K == I out of the first --num-scenes, and write the raw "
        "per-episode accumulators to <out_dir>/shards/ instead of a summary. Run all K shards (one "
        "process each), then --merge-shards.",
    )
    ap.add_argument(
        "--merge-shards",
        action="store_true",
        help="Generate nothing: load every <out_dir>/shards/*.pkl and write the same summary an "
        "unsharded run over those episodes would (FID/FVD merge through MetricSuite.load_merged).",
    )
    ap.add_argument(
        "--generate-forward",
        "--generate_forward",
        dest="generate_forward",
        action="store_true",
        help="Roll out the OUTBOUND leg instead of the backward one, from frame 0 along the forward "
        "GT cameras and scored against the forward GT. The seeded memory is unchanged (still the "
        "forward + turn span), so the memory pool now contains the target views themselves: this is "
        "the positive control for the retrieval path, not a recall test. Writes to "
        "eval/generate_forward/ instead of eval/generate_reverse/.",
    )
    ap.add_argument(
        "--camera-pitch-deg",
        type=float,
        default=5.71,
        help="Camera downward mount tilt baked into the poses. 5.71 (= atan(0.1)) is the camera's "
        "true tilt and matches the released checkpoints; 0.0 gives level poses.",
    )
    ap.add_argument("--num-steps", type=int, default=35, help="diffusion sampling steps per chunk")
    ap.add_argument("--shift", type=float, default=1.0, help="flow-match scheduler shift")
    ap.add_argument("--guidance", type=float, default=1.0, help="inert: cross-attn is disabled")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=int, default=8, help="frames/sec for saved videos")
    ap.add_argument(
        "--metric-size",
        type=int,
        default=0,
        help="0 = score at NATIVE resolution (the default, matching the SMART probe's "
        "decode_uint8). A positive value bilinear-upsamples first, which inflates SSIM and roughly "
        "doubles LPIPS -- it reports the interpolation, not the model.",
    )
    ap.add_argument("--max-chunks", type=int, default=-1, help="cap AR chunks per episode (-1 = all); smoke knob")
    ap.add_argument(
        "--distribution",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="FID/FVD over the generated span via the host repo's MetricSuite (identical "
        "hyperparameters to src/tasks/retrieval.py); --no-distribution skips the backbone loads.",
    )
    ap.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--save-frames",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save every visualized video track as lossless PNG frames under each scene directory.",
    )
    ap.add_argument(
        "--also-full-gen",
        action="store_true",
        help="Reverse arm only: ALSO roll out the whole clip from frame 0 in one continuous AR "
        "chain -- forward leg, turn and backward leg all generated -- and save it as "
        "`reverse_gen_with_gen_fwd`. Conditioning is the GT frame 0 alone, and the spatial memory "
        "is seeded exactly as the scored arm seeds it (GT forward + turn over [0, mem_end)), so "
        "this differs from `reverse_gen_with_gt_fwd` in ONE thing: the forward leg is generated "
        "rather than pasted in from GT. The rollout's own frames join the cache as usual, so by "
        "the backward leg the memory holds both. Costs a second rollout over the full clip, so it "
        "runs only for visualized scenes and is NOT scored -- its frames never enter the metrics.",
    )
    ap.add_argument(
        "--viz-scenes",
        type=int,
        default=-1,
        help="Write per-scene ARTIFACTS (videos + retrieval.jsonl) only for the first N episodes; "
        "-1 = all. metrics.json is always written for every episode, so the aggregate is unaffected. "
        "At full scale this matters: 250 episodes x ~8 videos is several GB per arm, and the "
        "LYRA_RETRIEVE_DEBUG sink adds a device sync per retrieve.",
    )
    ap.add_argument("--slot-viz", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--retrieval-debug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--out-suffix",
        default="",
        help="Appended to the output directory name. The path is otherwise keyed only by checkpoint "
        "step and variant, so arms of an A/B at the same step would overwrite each other.",
    )
    ap.add_argument("--exp-root", help="Override the experiment root the eval/ outputs land under")
    ap.add_argument(
        "--eval-subdir",
        default="",
        help="Optional subdirectory under <exp-root>/eval for this run, e.g. 'teaser'.",
    )
    ap.add_argument("--experiment-opt", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument(
        "--clamp-reencode",
        action="store_true",
        help="Clamp each decoded chunk to [-1, 1] before it is re-encoded as history, as training's "
        "self-augmentation does; upstream inference re-encodes the raw decoder output (default).",
    )
    add_depth_args(ap)
    ap.add_argument(
        "--prefill-stride",
        type=int,
        default=1,
        help="Stride of the GT forward-leg frames seeded into the spatial memory as multiview "
        "views. 1 (default) registers EVERY forward frame -- retrieval is pool-limited, so the "
        "denser pool is the stronger probe; 4 mirrors the rollout's own deployment admission rule "
        "(model.config.spatial_memory_stride). Rollout-time cache additions keep the config stride "
        "either way.",
    )
    ap.add_argument(
        "--num-retrieval-views",
        type=int,
        default=1,
        help="Retrieval targets per generated chunk (upstream's inference-only multi-view branch, "
        "lyra2_model._prepare_lyra2_inputs): 1 = the chunk-end camera only; V>1 spreads targets "
        "evenly across the chunk (V=3 -> chunk-local frames end-8/end-4/end) and the greedy "
        "set-cover maximizes coverage over their union.",
    )
    ap.add_argument(
        "--warm-start-chunks",
        type=int,
        default=0,
        help="Prefill the temporal conditioning slots with this many GT chunks of the frames "
        "PRECEDING the seed, instead of the i2v default (0 = the seed repeated 61x). On the reverse "
        "arm those frames are the turn leg and then the outbound leg -- genuinely past, genuinely "
        "available at deployment -- so 1 puts the first generated chunk into the same regime as "
        "every later chunk. Pinned to 0 on the forward arm, whose origin is frame 0. NOTE this "
        "changes the protocol: the reverse arm otherwise gets no GT beyond the seed, so re-baseline "
        "before comparing against runs made with 0.",
    )
    ap.add_argument(
        "--teacher-forcing",
        action="store_true",
        help="Generate every chunk from a GROUND-TRUTH history instead of autoregressing, the "
        "regime MazeLyra2Model.validation_step measures: the temporal buffer, the buffer warp and "
        "the spatial cache are all rebuilt from GT before each step, so only the 12 output frames "
        "are sampled, so it isolates per-frame accuracy from accumulated drift. The spatial memory "
        "is kept identical to the AR arm, so TF vs AR differs in exactly one thing. Works on both "
        "arms; much faster with --depth-backend gt (maze_da3 re-predicts the whole prefix each "
        "chunk, which is quadratic over the rollout).",
    )
    ap.add_argument(
        "--masked-regions",
        default="seen,unseen,seen_surface,geometry",
        help="Comma-separated visibility regions to score alongside the whole-frame metrics, using "
        "the dataset's own per-frame seen_mask (0 unseen / 1 seen / 2 sky). Separates RECALL of a "
        "surface the memory holds from INVENTION of one it never saw -- the whole-frame number "
        "conflates them. Empty string disables. Note `seen` includes sky so it is the exact "
        "complement of `unseen`; use `seen_surface` vs `unseen` for a like-for-like comparison.",
    )
    ap.add_argument(
        "--pcd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write scene.ply per VISUALIZED scene: every frame the spatial cache registered, "
        "unprojected into one world-space cloud with the depth the rollout actually used. Shows "
        "whether the generated frames agree with each other in 3D, which depth.mp4 cannot -- "
        "consistent geometry overlays into one maze, bad depth smears walls into offset copies.",
    )
    ap.add_argument(
        "--pcd-memory",
        action="store_true",
        help="Also unproject the seeded memory views (the GT forward leg) into the cloud, to see "
        "the generated geometry against the memory it was retrieved from.",
    )
    ap.add_argument(
        "--pcd-gaussian",
        action="store_true",
        help="Emit scene_gsplat.ply in 3DGS format (DC-SH colour, log scale, pre-sigmoid opacity) "
        "for viewers that only parse Gaussian-splat PLYs.",
    )
    ap.add_argument(
        "--cache-update",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether the model's OWN generated frames are admitted to the spatial cache as the "
        "rollout proceeds. True (default) is deployment semantics and what every prior number was "
        "measured under. --no-cache-update leaves the cache holding only the seeded GT views, so "
        "retrieval can never pick the model's own output: the ablation for self-poisoning. It "
        "suppresses only the spatial-cache write -- the buffer/camera warp is unaffected.",
    )
    ap.add_argument(
        "--slot-policy",
        choices=("model", "none", "oracle-exact", "oracle-far"),
        default="model",
        help="Override which memory frames fill the spatial slots, to test the memory path "
        "causally. 'none' empties every slot (metrics that do not move mean the memory is "
        "decorative); 'oracle-exact' fills them from the target's own neighbourhood; 'oracle-far' "
        f"from >= {_TRAIN_DEAD_ZONE} frames away, the only regime training ever showed the model.",
    )
    ap.add_argument(
        "--memory-from-scene",
        type=int,
        default=-1,
        help="Seed the spatial memory from THIS episode index instead of the one being generated "
        "(-1 = same episode). Falsification test: a model that reads its memory must degrade when "
        "the memory describes a different maze.",
    )
    ap.add_argument(
        "--ablate",
        choices=("none", "buffer", "plucker", "both"),
        default="none",
        help="Zero one conditioning route's K/Q attention bias via forward hooks: 'buffer' "
        "silences the correspondence pointer (per-block buffer_encoder), 'plucker' the camera-ray "
        "bias (cam_encoder). The warped-RGB cond channels and the spatial-slot image tokens stay "
        "live either way.",
    )
    args = ap.parse_args()

    model, config = load_model_from_checkpoint(
        experiment_name=args.experiment,
        checkpoint_path=args.checkpoint,
        config_file="lyra_2/_src/configs/config.py",
        instantiate_ema=False,
        strict=True,
        # Self-augmentation is training-only; disable it so tokenization takes the plain encode path.
        experiment_opts=["model.config.self_aug_enabled=False", *args.experiment_opt],
    )
    assert_config_matches_checkpoint(config, args.checkpoint)
    model.eval()
    cam_acc, buf_acc = _instrument_conditioning(model, args.ablate)
    device = "cuda"
    chunk_px = int(model.framepack_num_new_video_frames)
    n_slots = int(model.framepack_num_spatial_hist)
    # Built once per process; _run_episode builds a fresh pipeline each time.
    maze_depth = backend_from_args(args, device=device)

    root = Path(args.data_root)
    if not any(root.glob("*.tar")):
        root = root / f"{args.variant}x64x64"
    # chunk_px=0: no front trimming; the chunk grid is local to the seed frame.
    ds = MazeReversalDataset(root, camera_pitch_deg=args.camera_pitch_deg, chunk_px=0)
    dl = build_reversal_dataloader(ds)

    ckpt = Path(args.checkpoint)
    m = re.search(r"(\d+)", ckpt.name)
    step = int(m.group(1)) if m else 0
    exp_root = Path(args.exp_root)
    masked_regions = tuple(r.strip() for r in str(args.masked_regions or "").split(",") if r.strip())
    if bad := [r for r in masked_regions if r not in REGIONS]:
        raise ValueError(f"unknown --masked-regions {bad}; choose from {sorted(REGIONS)}")

    tag = "forward" if args.generate_forward else "reverse"
    if masked_regions and args.generate_forward:
        # The mask is defined by the forward leg, so it is degenerate when that leg is generated.
        print("[retrieval] --masked-regions ignored on the forward arm: the mask's reference leg IS "
              "the leg being generated, so `unseen` is empty and `seen` equals the whole frame")
        masked_regions = ()
    eval_root = exp_root / "eval"
    if args.eval_subdir:
        eval_root /= args.eval_subdir
    out_dir = eval_root / f"generate_{tag}" / f"step{step:06d}_recall{args.variant}{args.out_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(args.num_scenes, len(ds))
    print(
        f"[retrieval] {ckpt} @ step {step} | {args.variant}x64x64 ({n}/{len(ds)} episodes) | "
        f"generate={tag} | {args.num_steps}-step shift={args.shift} pitch={args.camera_pitch_deg} "
        f"prefill-stride={args.prefill_stride} views={args.num_retrieval_views} "
        f"ablate={args.ablate} slots={args.slot_policy} cache_update={args.cache_update} "
        f"tf={args.teacher_forcing} warm_start={args.warm_start_chunks} | -> {out_dir}"
    )
    external_retrieve_debug = os.environ.get("LYRA_RETRIEVE_DEBUG")

    suite = None
    if args.distribution:
        # SMART's distribution preset (FID + FVD only), shared with the SMART evaluation.
        # context_frames=0: the GT seed is sliced off before scoring.
        with open(_LYRA_ROOT.parents[2] / "configs" / "metrics" / "distribution.yaml") as f:
            metrics_cfg = yaml.safe_load(f)

        suite = MetricSuite(metrics_cfg, device, curves=("gen", "vae_ceiling"), context_frames=0)

    img_acc: list[dict[str, np.ndarray]] = []
    ceil_acc: list[dict[str, np.ndarray]] = []
    lat_acc: list[np.ndarray] = []
    slot_acc: list[dict] = []
    filled_acc: list[np.ndarray] = []
    leg_acc: list[dict] = []  # per-episode {"turn": {...}, "bwd": {...}} means
    kq_acc: list[dict] = []  # per-episode K/Q-bias RMS {cam, buf, buf_over_cam}
    dens_acc: list[dict] = []  # per-episode warp valid-pixel fractions
    n_turn_ref = 0

    # --memory-from-scene: one other episode, loaded once; only the multiview seeding reads it.
    mem_batch = None
    if args.memory_from_scene >= 0:
        mem_batch = _dict_collation_fn([ds[args.memory_from_scene % len(ds)]])
        mem_batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in mem_batch.items()}
        model._normalize_video_databatch_inplace(mem_batch)
        print(
            f"[retrieval] MEMORY SWAP: spatial memory seeded from episode "
            f"{args.memory_from_scene} ({mem_batch['__key__']}) for every scene"
        )

    # Cost accounting: FLOPs of episode 0's first chunk, scaled by the chunk count.
    cost_sink: dict = {}
    cost: dict = {"params": count_params(model.net),
                  "params_including_vae_and_conditioner": int(sum(p.numel() for p in model.parameters()))}

    shard = None
    ep_ids = list(range(n))
    if args.shard:
        shard = tuple(int(x) for x in args.shard.split("/"))
        ep_ids = [ep for ep in ep_ids if ep % shard[1] == shard[0]]
    shard_dir = out_dir / "shards"
    if args.merge_shards:
        ep_ids = []

    it = iter(dl)
    for ep in ep_ids:
        # Index access under --shard (same collation as the loader) so skipped episodes are never decoded.
        batch = _dict_collation_fn([ds[ep]]) if shard else next(it)
        batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        if ep == 0:
            # Domain checks on the first episode: fail on a depth-checkpoint / data border mismatch,
            # warn when the experiment name and the data disagree on the prompt ring.
            ringed = gt_depth_has_prompt_ring(batch["depth"])
            if maze_depth is not None:
                maze_depth.assert_ring_convention(batch["depth"])

            if ("clean" in str(config.job.name)) == ringed:
                print(
                    f"[retrieval] WARNING: experiment job '{config.job.name}' but the data's "
                    f"prompt ring is {'present' if ringed else 'absent'} -- cross-domain eval?"
                )
        model._normalize_video_databatch_inplace(batch)  # asserts float + [-1,1] (is_preprocessed)
        batch.setdefault("neg_t5_text_embeddings", batch["t5_text_embeddings"])

        key = batch["__key__"][0] if isinstance(batch["__key__"], list) else str(batch["__key__"])
        legs = tuple(int(x) for x in batch["legs"][0])  # untrimmed (401, 21, 401)
        # Memory is the full forward + turn legs in both modes; only the seed frame differs (last
        # turn frame or frame 0). The seed is GT and not scored.
        mem_end = legs[0] + legs[1]
        orig, n_avail = (0, legs[0] - 1) if args.generate_forward else (mem_end - 1, legs[2])
        gen_first = orig + 1
        n_chunks_full = n_avail // chunk_px
        n_chunks = min(n_chunks_full, args.max_chunks) if args.max_chunks >= 0 else n_chunks_full
        n_gen = chunk_px * n_chunks
        gen_end = gen_first + n_gen
        # Absolute-frame arrays must span both the memory and the generated leg.
        n_lookup = max(mem_end, gen_end)
        n_turn_ref = 0  # the turn leg is in memory, not generated
        # Whole-chunk remainder, independent of any --max-chunks cap.
        tail = n_avail - chunk_px * n_chunks_full

        scene_dir = out_dir / f"scene_{ep:03d}"
        # Create a directory only for visualized scenes.
        if args.viz_scenes < 0 or ep < args.viz_scenes:
            scene_dir.mkdir(parents=True, exist_ok=True)
        viz_this = args.viz_scenes < 0 or ep < args.viz_scenes
        if args.retrieval_debug and not external_retrieve_debug:
            if viz_this:
                dbg = scene_dir / "retrieval.jsonl"
                dbg.unlink(missing_ok=True)  # records are appended; start each episode clean
                os.environ["LYRA_RETRIEVE_DEBUG"] = str(dbg)
            else:
                # Unset, or later episodes would append to the last visualized scene's file.
                os.environ.pop("LYRA_RETRIEVE_DEBUG", None)

        gt_v = batch["video"].clone()
        cam_acc.reset()
        buf_acc.reset()
        if args.teacher_forcing:
            result = _run_episode_teacher_forced(
                model, batch, args, mem_end=mem_end, orig=orig, n_chunks=n_chunks,
                log_prefix=f"{tag}-tf ep{ep} ({key})", maze_depth=maze_depth, mem_batch=mem_batch,
            )
        else:
            result = _run_episode(
                model, batch, args, mem_end=mem_end, orig=orig, n_chunks=n_chunks,
                log_prefix=f"{tag} ep{ep} ({key})", maze_depth=maze_depth, mem_batch=mem_batch,
                cost_sink=cost_sink if ep == 0 else None,
            )
        cam_rms, buf_rms = cam_acc.rms(), buf_acc.rms()
        kq_rms = {
            "cam": cam_rms,
            "buf": buf_rms,
            "buf_over_cam": buf_rms / cam_rms if np.isfinite(cam_rms) and cam_rms > 0 else float("nan"),
        }
        buf_fr = np.asarray(result["warp_buf_frac"], float)
        slot_fr = np.asarray([f for step_f in result["warp_slot_fracs"] for f in step_f], float)
        warp_density = {
            "buffer_mean": float(np.nanmean(buf_fr)) if buf_fr.size else float("nan"),
            "buffer_min": float(np.nanmin(buf_fr)) if buf_fr.size else float("nan"),
            "slot_mean": float(slot_fr.mean()) if slot_fr.size else float("nan"),
            "slot_min": float(slot_fr.min()) if slot_fr.size else float("nan"),
            "steps_no_slots": int(sum(1 for step_f in result["warp_slot_fracs"] if not step_f)),
        }
        gen_v = result["video"]  # (B,3,1+n_gen,H,W) [-1,1] cpu; frame 0 is the GT seed at ``orig``
        # Check that the seed frame is the GT frame fed in.
        assert torch.allclose(
            gen_v[:, :, :1], gt_v[:, :, orig : orig + 1].float().cpu(), atol=1e-3
        ), "pipeline seed frame does not match the GT frame at orig"

        gen_u8 = _to_uint8_scaled(gen_v[:, :, 1 : 1 + n_gen], args.metric_size)
        gt_u8 = _to_uint8_scaled(gt_v[:, :, gen_first:gen_end], args.metric_size)
        # Visibility codes for the scored frames: same absolute slice as gt_v.
        seen_codes = None
        if masked_regions and batch.get("seen_mask") is not None:
            seen_codes = batch["seen_mask"][0, gen_first:gen_end]
        m_gen = per_frame_video_metrics(
            gen_u8, gt_u8, device,
            masks=(region_masks(seen_codes, int(gen_u8.shape[1]), masked_regions)
                   if seen_codes is not None else None),
        )
        img_acc.append(m_gen)
        if suite is not None:  # reference/latent families are off, so this only feeds FID/FVD
            suite.update_video("gen", gen_u8, gt_u8)

        # Latent error and the VAE round-trip ceiling, on the padded latent grid starting at the
        # seed frame. Runs after the rollout because _clip_latents resets the encoder cache.
        gt_lat = _clip_latents(model, gt_v[:, :, orig:], 1 + n_gen)
        gt_gen_lat = gt_lat[:, :, int(result["n_lat_seed"]) :].float().cpu()
        t_lat = min(int(gt_gen_lat.shape[2]), int(result["gen_latents"].shape[2]))
        pf_mse = (
            (result["gen_latents"][0, :, :t_lat] - gt_gen_lat[0, :, :t_lat])
            .pow(2)
            .mean(dim=(0, 2, 3))  # over channels and space -> one value per latent frame
            .numpy()
        )
        lat_acc.append(pf_mse)

        ceil_v = _decode_clip_latents(model, gt_lat.to(**model.tensor_kwargs))
        ceil_u8 = _to_uint8_scaled(ceil_v[:, :, 1 : 1 + n_gen].cpu(), args.metric_size)
        m_ceil = per_frame_video_metrics(ceil_u8, gt_u8, device)
        ceil_acc.append(m_ceil)
        if suite is not None:
            suite.update_video("vae_ceiling", ceil_u8, gt_u8)

        del ceil_v, gt_lat

        slot_ids = result.get("spatial_slot_ids")
        slot_mem = result.get("spatial_slot_from_mem")
        # Under --memory-from-scene the slot ids index another episode, so slot statistics, the
        # slot strip and the slot rings are skipped.
        stats = (
            _slot_stats(slot_ids, slot_mem, batch, gen_first, chunk_px, device)
            if slot_ids is not None and mem_batch is None else {}
        )
        slot_acc.append(stats)
        if stats.get("slots_filled_per_step"):
            filled_acc.append(np.repeat(np.asarray(stats["slots_filled_per_step"], float), chunk_px))

        by_leg = _leg_means(m_gen, n_turn_ref)
        leg_acc.append(by_leg)
        kq_acc.append(kq_rms)
        dens_acc.append(warp_density)
        report = {
            "scene": key,
            "num_frames": int(len(m_gen["psnr"])),
            "legs": list(legs),
            "generate": tag,
            "memory_end": mem_end,
            "gen_start": gen_first,
            "unused_tail_frames": tail,
            "prefill_stride": args.prefill_stride,
            "num_retrieval_views": args.num_retrieval_views,
            "ablate": args.ablate,
            "slot_policy": args.slot_policy,
            "memory_from_scene": args.memory_from_scene,
            "cache_update": bool(args.cache_update),
            "teacher_forcing": bool(args.teacher_forcing),
            "warm_start_chunks": int(args.warm_start_chunks),
            "kq_bias_rms": kq_rms,
            "warp_density": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in warp_density.items()},
            "depth": _depth_arm(args),
            "gen": _metric_block(m_gen),
            "gen_masked": _scene_masked(m_gen, masked_regions),
            "gen_by_leg": by_leg,
            "vae_ceiling_by_leg": _leg_means(m_ceil, n_turn_ref),
            "vae_ceiling": _metric_block(m_ceil),
            "latent_psnr": round(latent_psnr_from_mse(float(np.nanmean(pf_mse))), 3),
            "slots": {k: v for k, v in stats.items() if k != "slots_filled_per_step"},
        }
        if ep == 0 and cost_sink:
            # Cost accounting is best-effort and must not abort the evaluation.
            try:
                n_tok = int(model.framepack_total_max_num_latent_frames) * 64  # 8x8 latent/frame
                fwd = int(args.num_steps) * int(cost_sink["n_chunks"])  # one net pass per step
                attn = _attention_flops(model, n_tok, fwd) if cost_sink["aten"] is not None else None
                cost = _cost_payload(
                    model,
                    cost_sink["aten"] and cost_sink["aten"] * cost_sink["n_chunks"],
                    cost_sink["per_op"],
                    {"tokens_per_forward": n_tok, "denoise_steps": int(args.num_steps),
                     "chunks_per_episode": int(cost_sink["n_chunks"]),
                     "net_forwards_per_episode": fwd,
                     "measured_on": "first chunk, scaled by chunks_per_episode"},
                    attn,
                )
                # format_cost does not print the attention term, so append it.
                _a = cost.get("flops", {}).get("attention_analytic")
                print(
                    f"[retrieval] {format_cost(cost)}"
                    + (f" + attn {_a / 1e12:.2f} T (analytic, TE kernel)" if _a else "")
                )
            except Exception as e:  # noqa: BLE001 -- cost accounting is best-effort, never fatal
                print(f"[retrieval] cost report skipped: {type(e).__name__}: {e}")

        # Per-scene metrics.json for visualized scenes only; the aggregate covers every episode.
        if viz_this:
            blob = json.dumps(report, indent=2)
            (scene_dir / "metrics.json").write_text(blob)
            if not args.generate_forward:
                # Also written under a name that states the forward leg is GT.
                (scene_dir / "metrics_gtfwd.json").write_text(blob)

        # Companion rollout: same seeded memory, but the whole clip is generated from frame 0.
        full_gen = None
        if args.also_full_gen and viz_this:
            if args.generate_forward:
                print("[retrieval] --also-full-gen ignored on the forward arm: that rollout already "
                      "starts at frame 0, so a full-clip generation would only repeat it")
            else:
                n_clip = int(gt_v.shape[2])
                fg_chunks = (n_clip - 1) // chunk_px
                if args.max_chunks >= 0:
                    fg_chunks = min(fg_chunks, args.max_chunks)
                full_gen = _run_episode(
                    model, batch, args, mem_end=mem_end, orig=0, n_chunks=fg_chunks,
                    log_prefix=f"{tag}-fullgen ep{ep} ({key})", maze_depth=maze_depth,
                    mem_batch=mem_batch,
                )
                # Scored on its own span and kept out of the aggregate (a different task).
                fg_n_gen = chunk_px * fg_chunks
                fg_u8 = _to_uint8_scaled(full_gen["video"][:, :, 1 : 1 + fg_n_gen], args.metric_size)
                fg_gt_u8 = _to_uint8_scaled(gt_v[:, :, 1 : 1 + fg_n_gen], args.metric_size)
                fg_codes = (
                    batch["seen_mask"][0, 1 : 1 + fg_n_gen]
                    if masked_regions and batch.get("seen_mask") is not None else None
                )
                m_fg = per_frame_video_metrics(
                    fg_u8, fg_gt_u8, device,
                    masks=(region_masks(fg_codes, int(fg_u8.shape[1]), masked_regions)
                           if fg_codes is not None else None),
                )
                fg_slots = (
                    _slot_stats(full_gen["spatial_slot_ids"], full_gen["spatial_slot_from_mem"],
                                batch, 1, chunk_px, device)
                    if full_gen.get("spatial_slot_ids") is not None and mem_batch is None else {}
                )
                (scene_dir / "metrics_genfwd.json").write_text(json.dumps({
                    "scene": key,
                    "track": f"{tag}_gen_with_gen_fwd",
                    "note": "Whole clip generated from frame 0 in one AR chain, with the SAME "
                            "seeded spatial memory as the scored arm. Not part of the aggregate. "
                            "Over the forward leg the seen_mask is degenerate (that leg defines "
                            "it), so `unseen` there is empty and gen_masked mixes two regimes.",
                    "num_frames": int(len(m_fg["psnr"])),
                    "legs": list(legs),
                    "generate": tag,
                    "memory_end": mem_end,
                    "gen_start": 1,
                    "unused_tail_frames": int(gt_v.shape[2]) - 1 - fg_n_gen,
                    "num_retrieval_views": args.num_retrieval_views,
                    "cache_update": bool(args.cache_update),
                    "depth": _depth_arm(args),
                    "gen": _metric_block(m_fg),
                    "gen_masked": _scene_masked(m_fg, masked_regions),
                    "slots": {k: v for k, v in fg_slots.items() if k != "slots_filled_per_step"},
                }, indent=2))
                print(f"[retrieval] ep {ep:03d}: full-gen psnr/ssim/lpips="
                      f"{np.nanmean(m_fg['psnr']):.2f}/{np.nanmean(m_fg['ssim']):.3f}/"
                      f"{np.nanmean(m_fg['lpips']):.3f} over {len(m_fg['psnr'])} frames "
                      f"-> metrics_genfwd.json")

        written = []
        if (args.save_video or args.save_frames) and viz_this:
            gen_full = _to_uint8(gen_v)  # native 64x64, pipeline frame axis (0 = seed at orig)
            gt_full = _to_uint8(gt_v[:, :, :n_lookup].float().cpu())
            # Generated frames in absolute indexing. Kept apart from gt_full because under
            # --generate-forward both cover the same ids; the source flag picks the array.
            gen_abs = np.concatenate([np.zeros((orig, *gen_full.shape[1:]), np.uint8), gen_full])
            # Tracks start at the GT seed frame; metrics exclude it.
            vids = {
                "memory_gt": gt_full[:mem_end],  # what the spatial memory saw: forward + turn
                f"{tag}_gt": gt_full[orig:gen_end],
                f"{tag}_gen": gen_full[: 1 + n_gen],
            }
            warp_v = result.get("warp_video")
            if warp_v is not None:
                # warp_video already includes the seed frame.
                vids["warp"] = _to_uint8(warp_v)[: 1 + n_gen]

            # depth.mp4: one RGB-over-depth tile per frame of <tag>_gen.mp4, from rollout cache
            # entries only. Depth is registered on the stride lattice, so each frame shows the most
            # recent registered estimate.
            cache_ids, cache_deps = result.get("cache_frame_ids"), result.get("cache_depths")
            cache_mem = result.get("cache_from_mem")
            if cache_ids and cache_deps is not None:
                gen_entries = sorted(
                    (i, k) for k, (i, mem) in enumerate(zip(cache_ids, cache_mem, strict=True)) if not mem
                )
                if gen_entries:
                    ids_sorted = [i for i, _ in gen_entries]
                    per_frame_depth, src = [], 0
                    for g in range(orig, gen_end):
                        while src + 1 < len(gen_entries) and ids_sorted[src + 1] <= g:
                            src += 1
                        per_frame_depth.append(cache_deps[gen_entries[src][1]])

                    vids["depth"] = _depth_strip(
                        gen_abs, list(range(orig, gen_end)), torch.stack(per_frame_depth),
                        args.maze_depth_max_cells,
                    )
                    # Same depth, colorized, named by its source (depth_gt.mp4 or depth_da3.mp4).
                    src = "gt" if args.depth_backend == "gt" else "da3"
                    chunk_of = [
                        "seed" if g == orig else f"chunk {(g - orig - 1) // chunk_px}"
                        for g in range(orig, gen_end)
                    ]
                    vids[f"depth_{src}"] = _depth_panel(
                        gen_abs, list(range(orig, gen_end)), torch.stack(per_frame_depth), chunk_of,
                        _DEPTH_VIZ_CELLS, src,
                    )

            # scene.ply: the registered cache depth unprojected into one world cloud. Written here
            # because the cache's depth is not persisted.
            if args.pcd and cache_ids and cache_deps is not None:
                try:
                    ply_xyz, ply_rgb = cloud_from_cache(
                        cache_ids, cache_deps, cache_mem, gen_abs, gt_full,
                        batch["camera_w2c"][0].float().cpu(), batch["intrinsics"][0].float().cpu(),
                        include_memory=args.pcd_memory, max_cells=args.maze_depth_max_cells,
                    )
                    if len(ply_xyz):
                        name = "scene_gsplat.ply" if args.pcd_gaussian else "scene.ply"
                        writer = write_gsplat_ply if args.pcd_gaussian else write_ply
                        writer(scene_dir / name, ply_xyz, ply_rgb)
                        n_used = sum(1 for m in cache_mem if args.pcd_memory or not m)
                        print(f"[retrieval] ep {ep:03d}: wrote {name}\t{len(ply_xyz)} points from "
                              f"{n_used} cache views")
                except Exception as e:  # noqa: BLE001 -- a viz extra must never fail the eval
                    print(f"[retrieval] ep {ep:03d}: point cloud skipped: {type(e).__name__}: {e}")

            # Visibility overlays: the colour-coded mask, plus the prediction and the gt-vs-pred
            # difference with everything outside the scored region darkened. The helpers are shared
            # with the SMART evaluation and take channels-first frames.
            if seen_codes is not None:
                try:
                    # The helpers multiply against CPU numpy frames.
                    mv = mask_videos(
                        seen_codes.cpu(), gen_u8.transpose(0, 3, 1, 2), gt_u8.transpose(0, 3, 1, 2),
                        masked_regions,
                    )
                    # Upscaled to VIZ_SIZE as in the SMART evaluation, for readability.
                    vids.update({k.replace("reverse_", f"{tag}_", 1): _viz_upscale(v.transpose(0, 2, 3, 1))
                                 for k, v in mv.items()})
                except Exception as e:  # noqa: BLE001 -- a viz extra must never fail the eval
                    print(f"[retrieval] ep {ep:03d}: mask videos skipped: {type(e).__name__}: {e}")

            # Retrieval is per AR chunk, so each chunk's ids repeat across its chunk_px frames.
            per_frame, per_frame_mem, query = None, None, None
            if args.slot_viz and slot_ids is not None and slot_ids.shape[0] > 0 and mem_batch is None:
                gen_slots = np.repeat(slot_ids, chunk_px, axis=0)[:n_gen]
                gen_mem = np.repeat(slot_mem, chunk_px, axis=0)[:n_gen]
                # The chunk's retrieval query camera (the chunk-end view).
                step_of = np.arange(int(gen_slots.shape[0])) // chunk_px
                gen_query = np.minimum(gen_first + chunk_px * step_of + chunk_px - 1, gen_end - 1)
                # Seed row: no retrieval, so -1 everywhere (rendered as placeholders / skipped).
                per_frame = np.concatenate([np.full((1, gen_slots.shape[1]), -1, gen_slots.dtype), gen_slots])
                per_frame_mem = np.concatenate([np.zeros((1, gen_mem.shape[1]), bool), gen_mem])
                query = np.concatenate([[-1], gen_query])

            pos = batch["agent_pos"][0].cpu().numpy()
            dirs = batch["agent_dir"][0].cpu().numpy()
            layout = batch["maze_layout"][0].cpu().numpy()
            try:
                vids["memory_map"] = topdown_video(layout, pos[:mem_end], dirs[:mem_end]).transpose(0, 2, 3, 1)
                vids[f"{tag}_map"] = topdown_video(
                    layout, pos[orig:gen_end], dirs[orig:gen_end], prior_pos=pos[:mem_end]
                ).transpose(0, 2, 3, 1)
                if per_frame is not None:
                    # Slot rings plus the query camera ringed in black as one extra column.
                    hl = np.concatenate([per_frame, query[:, None]], axis=1).tolist()
                    # Animate over the generated span with the memory span as a faded trail; the
                    # absolute slot ids resolve against the full-clip poses. Larger than the plain
                    # maps so the rings stay readable.
                    vids[f"{tag}_map_slots"] = topdown_video(
                        layout, pos[orig:gen_end], dirs[orig:gen_end],
                        size=512, prior_pos=pos[:mem_end],
                        highlight_indices_per_frame=hl,
                        highlight_colors=[*SLOT_COLORS, _QUERY_COLOR],
                        highlight_pos=pos[:n_lookup], highlight_dir=dirs[:n_lookup],
                    ).transpose(0, 2, 3, 1)
            except Exception as e:  # noqa: BLE001 -- top-down maps are best-effort
                print(f"[retrieval] ep {ep}: topdown maps skipped: {e}")

            if per_frame is not None:
                try:
                    # Top row = what the cache entry holds (GT for a memory pick, the generated
                    # frame for a rollout pick); bottom row = GT.
                    vids["slots"] = _slots_strip(gen_abs, gt_full, per_frame, SLOT_COLORS, per_frame_mem)
                except Exception as e:  # noqa: BLE001
                    print(f"[retrieval] ep {ep}: slots strip skipped: {e}")

            if full_gen is not None:
                # Frame 0 is the GT seed; the rest is generated.
                vids[f"{tag}_gen_with_gen_fwd"] = _to_uint8(full_gen["video"])

            if args.save_frames:
                # The whole clip (fwd + turn + bwd) at native resolution, as the reference track.
                _save_png_frames(scene_dir / "frames" / "gt", _to_uint8(gt_v.float().cpu()))
                if not args.generate_forward:
                    _save_png_frames(
                        scene_dir / "frames" / f"{tag}_gen_with_gt_fwd",
                        np.concatenate([gt_full[: legs[0]], gen_full[1 : 1 + n_gen]], axis=0),
                    )
                if full_gen is not None:
                    _save_png_frames(
                        scene_dir / "frames" / f"{tag}_gen_with_gen_fwd",
                        vids[f"{tag}_gen_with_gen_fwd"],
                    )

            for name, frames in vids.items():
                if args.save_video:
                    written.append(_write_video(frames, scene_dir / f"{name}.mp4", args.fps).name)

        def _fmt(v):
            return "  n/a" if v is None else f"{v:.2f}"

        print(
            f"[retrieval] ep {ep:03d} ({key}): gen psnr/ssim/lpips="
            f"{np.nanmean(m_gen['psnr']):.2f}/{np.nanmean(m_gen['ssim']):.3f}/{np.nanmean(m_gen['lpips']):.3f}"
            f" | psnr turn/bwd={_fmt(by_leg['turn']['psnr'])}/{_fmt(by_leg['bwd']['psnr'])}"
            f" ({by_leg['turn']['frames']}/{by_leg['bwd']['frames']} fr)"
            f" | ceiling psnr={np.nanmean(m_ceil['psnr']):.2f}"
            f" | latent psnr={report['latent_psnr']:.2f}"
            f" | slots {stats.get('slots_filled', float('nan')):.2f}/{n_slots}"
            f" gt-fwd={stats.get('frac_from_gt_forward', float('nan')):.2f}"
            f" covis={stats.get('slot_covis', float('nan')):.3f}"
            f" dead={stats.get('dead_slot_frac', float('nan')):.2f}"
            f" | kq cam/buf={kq_rms['cam']:.3g}/{kq_rms['buf']:.3g}"
            f" | warpdens buf/slot={warp_density['buffer_mean']:.2f}/{warp_density['slot_mean']:.2f}"
            f" | {len(written)} videos"
        )
        if tail:
            print(f"[retrieval] ep {ep:03d}: {tail} clip frames left ungenerated (partial chunk)")
        if n_chunks < n_chunks_full:
            print(
                f"[retrieval] ep {ep:03d}: --max-chunks capped generation at {n_chunks}/{n_chunks_full} "
                f"chunks ({chunk_px * (n_chunks_full - n_chunks)} further frames not generated)"
            )

    accs = dict(img_acc=img_acc, ceil_acc=ceil_acc, lat_acc=lat_acc, slot_acc=slot_acc, filled_acc=filled_acc,
                leg_acc=leg_acc, kq_acc=kq_acc, dens_acc=dens_acc)
    if shard:
        shard_dir.mkdir(parents=True, exist_ok=True)
        blob = dict(shard=shard, ep_ids=ep_ids, accs=accs, cost=cost, suite=None if suite is None else suite.state())
        with open(shard_dir / f"shard_{shard[0]:03d}of{shard[1]:03d}.pkl", "wb") as f:
            pickle.dump(blob, f)
        print(f"[retrieval] shard {args.shard}: wrote {len(ep_ids)} episodes to {shard_dir}")
        return
    if args.merge_shards:
        blobs = [pickle.load(open(f, "rb")) for f in sorted(shard_dir.glob("shard_*.pkl"))]
        counts = {b["shard"][1] for b in blobs}
        if len(counts) != 1 or len(blobs) != next(iter(counts)):
            raise RuntimeError(f"expected a complete shard set in {shard_dir}, found {len(blobs)} of {sorted(counts)}")
        # Restore global episode order so the merged lists match an unsharded run's.
        order = sorted((ep, bi, j) for bi, b in enumerate(blobs) for j, ep in enumerate(b["ep_ids"]))
        for name, acc in accs.items():
            if name == "filled_acc":  # appended only when slots were filled; feeds a mean curve, so order is free
                acc.extend(a for b in blobs for a in b["accs"][name])
            else:
                acc.extend(blobs[bi]["accs"][name][j] for _, bi, j in order)
        cost = next((b["cost"] for b in blobs if 0 in b["ep_ids"]), cost)
        if suite is not None:
            suite.load_merged([b["suite"] for b in blobs])
        print(f"[retrieval] merged {len(blobs)} shards, {len(img_acc)} episodes")
    if not img_acc:
        return

    def _agg(acc: list[dict[str, np.ndarray]]) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        scalars, per_frame = {}, {}
        for k in ("psnr", "ssim", "lpips"):
            scalars[k] = float(np.nanmean([np.nanmean(e[k]) for e in acc]))
            if len({e[k].shape[0] for e in acc}) == 1:
                per_frame[k] = np.nanmean(np.stack([e[k] for e in acc], 0), 0)
        # MetricSuite convention, pooled over every frame of every episode (see _metric_block).
        if all("mse" in e for e in acc):
            scalars["psnr_pooled"] = _psnr_of_pooled_mse([e["mse"] for e in acc])
        return scalars, per_frame

    img, img_pf = _agg(img_acc)
    ceil, ceil_pf = _agg(ceil_acc)
    lat_mean = float(np.nanmean(np.concatenate(lat_acc)))
    summary = {
        "variant": args.variant,
        "generate": tag,
        "episodes": len(img_acc),
        "num_denoise_steps": args.num_steps,
        "shift": args.shift,
        "camera_pitch_deg": args.camera_pitch_deg,
        "metric_size": args.metric_size,
        "prefill_stride": args.prefill_stride,
        "num_retrieval_views": args.num_retrieval_views,
        "ablate": args.ablate,
        "slot_policy": args.slot_policy,
        "memory_from_scene": args.memory_from_scene,
        "cache_update": bool(args.cache_update),
        "viz_scenes": args.viz_scenes,
        "teacher_forcing": bool(args.teacher_forcing),
        "warm_start_chunks": int(args.warm_start_chunks),
        "kq_bias_rms": {
            k: float(np.nanmean([e[k] for e in kq_acc])) for k in ("cam", "buf", "buf_over_cam")
        } if kq_acc else {},
        "warp_density": {
            k: round(float(np.nanmean([e[k] for e in dens_acc])), 4)
            for k in ("buffer_mean", "buffer_min", "slot_mean", "slot_min")
        } if dens_acc else {},
        "depth": _depth_arm(args),
        "image_metrics": {"gen": {k: round(v, 4) for k, v in img.items()},
                          "vae_ceiling": {k: round(v, 4) for k, v in ceil.items()}},
        "image_metrics_by_leg": _agg_by_leg(leg_acc),
        # Seen vs unseen regions, count-weighted across episodes; same schema as the SMART
        # evaluation's masked metrics.
        "image_metrics_masked": _masked_block(img_acc, masked_regions),
        "latent_psnr": round(latent_psnr_from_mse(lat_mean), 3),
        "slots": {
            k: round(float(np.nanmean([s[k] for s in slot_acc if k in s])), 4)
            for k in ("slots_filled", "frac_from_gt_forward", "slot_covis", "dead_slot_frac",
                      "slot_age", "slot_dist_cells", "slot_abs_dyaw_deg")
            if any(k in s for s in slot_acc)
        },
    }
    dist = None
    if suite is not None:  # one FID/FVD per run over the pooled episode set (no per-scene number)
        dist = {name: blk["distribution"] for name, blk in suite.compute()["curves"].items()}
        summary["distribution"] = dist

    summary["cost"] = cost
    if "psnr" in img_pf:
        summary["per_frame_psnr"] = [round(float(v), 3) for v in img_pf["psnr"]]
    (out_dir / "per_frame_psnr.json").write_text(json.dumps(summary, indent=2))

    bl = summary["image_metrics_by_leg"]
    print(
        f"\n[retrieval] generate={tag} over {len(img_acc)} episodes:\n"
        f"  generation   psnr {img['psnr']:.2f}  ssim {img['ssim']:.3f}  lpips {img['lpips']:.3f}\n"
        f"    turn ({bl['turn']['frames']} fr)  psnr {bl['turn']['psnr']}  ssim {bl['turn']['ssim']}"
        f"  lpips {bl['turn']['lpips']}\n"
        f"    bwd  ({bl['bwd']['frames']} fr)  psnr {bl['bwd']['psnr']}  ssim {bl['bwd']['ssim']}"
        f"  lpips {bl['bwd']['lpips']}\n"
        f"  VAE ceiling  psnr {ceil['psnr']:.2f}  ssim {ceil['ssim']:.3f}  lpips {ceil['lpips']:.3f}\n"
        f"  latent psnr  {summary['latent_psnr']:.2f} (NOT comparable to the SMART probe)\n"
        f"  slots        {summary['slots']}\n"
        f"  kq bias rms  {summary['kq_bias_rms']}\n"
        f"  warp density {summary['warp_density']} (ablate={args.ablate}, views={args.num_retrieval_views})"
    )
    if dist is not None:
        for name, m in dist.items():
            print(f"  {name:12s} {FrechetAccumulator.summary_str(m)}")

    curves = dict(img_pf)
    if "psnr" in ceil_pf:
        curves["psnr_ceiling"] = ceil_pf["psnr"]
    if filled_acc and len({c.shape[0] for c in filled_acc}) == 1:
        curves["filled"] = np.nanmean(np.stack(filled_acc, 0), 0)
    _plot_curves(out_dir, curves, n_turn_ref, len(img_acc), f"Lyra2 {tag} rollout @ step {step}")
    print("[retrieval] done.")


if __name__ == "__main__":
    main()
