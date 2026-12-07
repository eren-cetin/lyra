"""Autoregressive rollout evaluation for maze-trained Lyra 2.0 checkpoints.

Uses the same AR engine as upstream inference (``run_lyra2_sample`` / ``Lyra2InferencePipeline``)
along the clip's GT trajectory from frame 0, so generated frame t is compared with GT frame t.
``--depth-backend`` picks the cache depth: ``gt`` (simulator depth) or ``maze_da3`` (predicted
from RGB by the maze-finetuned Depth-Anything-3).

``--checkpoint`` is a DCP checkpoint directory (e.g. ``.../checkpoints/iter_000006000``). Output:
``<exp_root>/eval/step{step:06d}_f{num_gen_frames:06d}/scene_{i:04d}/`` (``exp_root`` is the
checkpoint's grandparent inside a ``checkpoints/`` dir) with
``{gt,gen,warp,topdown,slots,topdown_slots,depth}.mp4``, ``grid.png`` and ``retrieval.jsonl``.
``slots.mp4`` shows the retrieved spatial-memory frames per AR step; ``depth.mp4`` shows each
cache-registered frame over its depth. Pixel MSE and an early-vs-late drift value are printed.

Usage (CWD must be the lyra repo root; run on a GPU node):
  python -m lyra_2.sample_maze --checkpoint <ckpt dir> --eval-root <dir of maze .tar shards> \
      --num-gen-frames 397
"""

import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

from lyra_2._src.datasets.maze_streaming import MazeLyraDataset, build_maze_dataloader
from lyra_2._src.inference.lyra2_ar_inference import run_lyra2_sample
from lyra_2._src.inference.maze_depth import add_cli_args as add_depth_args
from lyra_2._src.inference.maze_depth import backend_from_args, gt_depth_has_prompt_ring
from lyra_2._src.utils.model_loader import assert_config_matches_checkpoint, load_model_from_checkpoint

# The top-down maze renderer lives in the parent SMART repo (src/visualization); add its
# root to sys.path so the `src.*` import resolves when running from this lyra subrepo.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from src.visualization.topdown_maze_map import topdown_video  # noqa: E402


def _to_uint8(video_b3thw: torch.Tensor) -> np.ndarray:
    """(B,3,T,H,W) [-1,1] -> (T,H,W,3) uint8 for the first batch element."""
    v = video_b3thw[0].permute(1, 2, 3, 0).float().clamp(-1, 1)
    return ((v + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()


def _write_video(frames_thwc: np.ndarray, path: Path, fps: int) -> Path:
    """Write (T,H,W,3) uint8 frames as h264 mp4; fall back to gif on any ffmpeg failure.

    Returns the path actually written (``.mp4`` or ``.gif``).
    """
    import imageio.v2 as imageio

    try:
        # macro_block_size=1 avoids the "resized to a multiple of 16" behavior for small frames.
        writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
        try:
            for f in frames_thwc:
                writer.append_data(f)
        finally:
            writer.close()
        return path
    except Exception:
        gif = path.with_suffix(".gif")
        imageio.mimsave(gif, list(frames_thwc), fps=fps)
        return gif


# One colour per spatial slot, shared by the slot strip and the top-down rings; indexed modulo.
SLOT_COLORS = [
    (230, 60, 60),  # 0 red
    (60, 200, 60),  # 1 green
    (60, 120, 240),  # 2 blue
    (245, 150, 30),  # 3 orange
    (170, 80, 225),  # 4 purple
    (0, 175, 185),  # 5 teal
    (240, 90, 190),  # 6 pink
    (130, 95, 45),  # 7 brown
    (190, 180, 0),  # 8 olive
]


def _slots_strip(
    gen_full: np.ndarray,
    gt_full: np.ndarray,
    per_frame_slots: np.ndarray,
    colors,
    from_mem: np.ndarray | None = None,
) -> np.ndarray:
    """Render the retrieved-spatial-slot strip video.

    For each output frame, the n slots side by side; each slot is the model's generated frame (top)
    over the GT frame (bottom) at the retrieved index -- id-labeled, color-bordered. A ``-1`` id
    (padding / no retrieval / seed frame) renders as a gray placeholder.

    Args:
        gen_full: (L,H,W,3) uint8 generated frames (result["video"], the RGB the model encoded).
        gt_full: (L',H,W,3) uint8 GT frames (same absolute index space).
        per_frame_slots: (T, n) int64 retrieved frame ids per output frame; -1 = placeholder.
        colors: Per-slot border colors, indexed modulo its length.
        from_mem: Optional (T, n) bool; True where the slot came from a seeded memory view, so
            its top tile is read from ``gt_full`` (needed for forward-leg generation in
            ``tasks/retrieval.py``). ``None`` keeps every top tile on ``gen_full``.

    Returns:
        (T, 2*H, n*W, 3) uint8.
    """
    T, n = int(per_frame_slots.shape[0]), int(per_frame_slots.shape[1])
    H, W = int(gen_full.shape[1]), int(gen_full.shape[2])
    out = np.empty((T, 2 * H, n * W, 3), dtype=np.uint8)
    for t in range(T):
        for k in range(n):
            fid = int(per_frame_slots[t, k])
            col = colors[k % len(colors)]
            if fid < 0:
                sub = np.full((2 * H, W, 3), 96, dtype=np.uint8)  # gray placeholder
                label = "--"
            else:
                top = gt_full if from_mem is not None and bool(from_mem[t, k]) else gen_full
                fg = min(fid, top.shape[0] - 1)
                fgt = min(fid, gt_full.shape[0] - 1)
                sub = np.concatenate([top[fg], gt_full[fgt]], axis=0)  # source over gt -> (2H,W,3)
                label = str(fid)
            img = Image.fromarray(sub)
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, W - 1, 2 * H - 1], outline=col, width=2)  # slot-color border
            d.text((2, 1), label, fill=(0, 0, 0))  # dark backing for legibility
            d.text((3, 2), label, fill=col)
            out[t, :, k * W:(k + 1) * W] = np.array(img)
    return out


def _depth_strip(rgb_full: np.ndarray, frame_ids, depths, max_cells: float) -> np.ndarray:
    """Render one RGB-over-depth tile per cache-registered frame, sorted by frame id.

    Depth uses a fixed 0..max_cells ramp (dark = near, black = invalid) so brightness compares
    across frames and runs; the absolute frame id is stamped top-left.

    Args:
        rgb_full: (L,H,W,3) uint8 frames, absolute index space.
        frame_ids: Absolute frame ids of the cache entries.
        depths: (N,H,W) float tensor of registered depths, same order as frame_ids.
        max_cells: Ramp ceiling in maze cells.

    Returns:
        (N,2H,W,3) uint8.
    """
    out = []
    for k in np.argsort(np.asarray(frame_ids)):
        fid = int(frame_ids[k])
        d01 = (depths[k].numpy() / float(max_cells)).clip(0.0, 1.0)
        d_u8 = np.repeat((d01 * 255.0).round().astype(np.uint8)[..., None], 3, axis=-1)
        tile = Image.fromarray(np.concatenate([rgb_full[min(fid, len(rgb_full) - 1)], d_u8], axis=0))
        dr = ImageDraw.Draw(tile)
        dr.text((2, 1), str(fid), fill=(0, 0, 0))  # dark backing for legibility
        dr.text((3, 2), str(fid), fill=(255, 210, 60))
        out.append(np.array(tile))
    return np.stack(out)


def _ar_args(args, num_frames: int) -> SimpleNamespace:
    """Build the argparse-like namespace ``run_lyra2_sample`` / the pipeline read.

    Maze specifics: ``depth_backend`` is ``gt`` (the clip's GT depth) or ``maze_da3`` (predicted
    from RGB by the maze-finetuned DA3), no context/offload/DMD/multiview. ``guidance`` is inert
    here (cross-attn is disabled) but passed through for API parity.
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
        multiview_ids=None,
        num_retrieval_views=1,
        warp_chunk_size=None,
        disable_cache_update=False,
        depth_backend=args.depth_backend,
        maze_depth_anchor=getattr(args, "maze_depth_anchor", "percall"),
        offload_da3_diffusion=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample a maze-trained Lyra2 checkpoint.")
    ap.add_argument("--experiment", default="maze_small_ftvae_clean_v7")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval-root", required=True, help="Directory of maze .tar shards.")
    ap.add_argument("--num-frames", type=int, default=401, help="frames loaded per eval clip")
    ap.add_argument(
        "--num-gen-frames",
        type=int,
        default=397,
        help="target generated video length; must be 1 + 12k at the g3 framepack (12 px frames "
        "per AR chunk), and 397 is the largest such length inside a 401-frame clip.",
    )
    ap.add_argument("--num-scenes", type=int, default=2)
    ap.add_argument(
        "--camera-pitch-deg",
        type=float,
        default=5.71,
        help="Camera downward mount tilt baked into the poses. 5.71 (= atan(0.1)) is the camera's "
        "true tilt and matches the released checkpoints; 0.0 gives level poses.",
    )
    ap.add_argument("--num-steps", type=int, default=35, help="diffusion sampling steps per chunk")
    ap.add_argument("--shift", type=float, default=1.0, help="flow-match scheduler shift")
    # CFG is inert: disable_cross_attn makes the conditional and unconditional passes identical.
    # Kept for API parity.
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=int, default=8, help="frames/sec for saved videos")
    ap.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save-grid", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--slot-viz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render retrieved-spatial-slot videos (slots strip + topdown with color-matched rings).",
    )
    ap.add_argument(
        "--experiment-opt",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra config override applied at load time, e.g. "
        "model.config.spatial_memory_stride=1. Repeatable.",
    )
    ap.add_argument(
        "--retrieval-debug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dump one JSON line per spatial retrieval (candidates, coverage, greedy gains, stop "
        "reason) next to the videos. Skipped if LYRA_RETRIEVE_DEBUG is already set.",
    )
    add_depth_args(ap)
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

    # Once per process: the checkpoint is 6.1 GiB and a fresh pipeline is built per scene.
    maze_depth = backend_from_args(args)

    ds = MazeLyraDataset(
        [args.eval_root], num_frames=args.num_frames, stage="eval", resampled=False, seed=args.seed,
        camera_pitch_deg=args.camera_pitch_deg,
    )
    dl = build_maze_dataloader(ds, batch_size=1, num_workers=0)

    # Step is parsed from the checkpoint name (e.g. iter_000009700 -> 9700).
    ckpt = Path(args.checkpoint)
    m = re.search(r"(\d+)", ckpt.name)
    step = int(m.group(1)) if m else 0
    exp_root = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else ckpt.parent
    out_dir = exp_root / "eval" / f"step{step:06d}_f{args.num_gen_frames:06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sample_maze] output dir: {out_dir}")
    # Captured once: an externally-set sink wins for the whole run, and checking the live env var
    # per scene would see the value we set for scene 0 and funnel every scene into one file.
    external_retrieve_debug = os.environ.get("LYRA_RETRIEVE_DEBUG")
    it = iter(dl)

    for i in range(args.num_scenes):
        batch = next(it)
        batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        if i == 0:
            # Domain guards: fail on a depth-model / data crop mismatch, warn when the model's
            # data variant (with or without the prompt ring) differs from the eval data.
            ringed = gt_depth_has_prompt_ring(batch["depth"])
            if maze_depth is not None:
                maze_depth.assert_ring_convention(batch["depth"])
            if ("clean" in str(config.job.name)) == ringed:
                print(
                    f"[sample_maze] WARNING: experiment job '{config.job.name}' but the data's "
                    f"prompt ring is {'present' if ringed else 'absent'} -- cross-domain eval?"
                )

        # GT reference (the clip the rollout's camera trajectory follows) before the
        # pipeline mutates the batch. neg prompt == the constant t5 (inert; cross-attn off).
        gt_v = batch["video"].clone()
        # Raw agent poses for the top-down map (grabbed before the pipeline runs).
        agent_pos = batch["agent_pos"][0].cpu().numpy() if "agent_pos" in batch else None
        agent_dir = batch["agent_dir"][0].cpu().numpy() if "agent_dir" in batch else None
        maze_layout = batch["maze_layout"][0].cpu().numpy() if "maze_layout" in batch else None
        batch.setdefault("neg_t5_text_embeddings", batch["t5_text_embeddings"])
        key = batch["__key__"][0] if isinstance(batch["__key__"], list) else str(batch["__key__"])
        scene_dir = out_dir / f"scene_{i:04d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        # Per-scene retrieval diagnostics sink (read by Sparse3DCache.retrieve at call time).
        # An externally-set LYRA_RETRIEVE_DEBUG wins, so a manual sink is never clobbered.
        if args.retrieval_debug and not external_retrieve_debug:
            dbg = scene_dir / "retrieval.jsonl"
            dbg.unlink(missing_ok=True)  # records are appended; start each rollout clean
            os.environ["LYRA_RETRIEVE_DEBUG"] = str(dbg)

        ar_args = _ar_args(args, args.num_gen_frames)
        with torch.no_grad():
            result = run_lyra2_sample(
                model, batch, ar_args, da3_model=None, show_progress=True,
                log_prefix=f"maze scene {i} ({key})", maze_depth=maze_depth,
            )
        gen_v = result["video"]  # (B,3,L,H,W) [-1,1], seed frame + generated, cpu
        warp_v = result.get("warp_video")  # (B,3,L,H,W) or None
        slot_ids = result.get("spatial_slot_ids")  # (num_steps, n_slots) int64 or None

        gen_full = _to_uint8(gen_v)  # (L,H,W,3) full -- retrieved-slot lookups by absolute id
        gt_full = _to_uint8(gt_v)  # (L',H,W,3) full
        T = min(gen_full.shape[0], gt_full.shape[0])
        gen, gt = gen_full[:T], gt_full[:T]
        # One panel per saved video.
        panels = {"gt": gt, "gen": gen}
        if warp_v is not None:
            panels["warp"] = _to_uint8(warp_v)[:T]  # spatial-memory warp conditioning
        # Top-down trajectory panel from the GT agent poses (best-effort), at frame resolution.
        if agent_pos is not None and agent_dir is not None:
            try:
                td = topdown_video(maze_layout, agent_pos[:T], agent_dir[:T], size=int(gt.shape[1]))
                panels["topdown"] = td.transpose(0, 2, 3, 1)  # (T,3,H,W) -> (T,H,W,3)
            except Exception as e:  # noqa: BLE001 -- top-down panel is best-effort
                print(f"[sample_maze] scene {i} topdown panel skipped: {e}")

        # Retrieved-slot videos (kept out of the grid: the strip is n_slots*W wide). Retrieval is
        # per AR chunk, so each chunk's ids repeat over its F frames; frame 0 is the seed. Best-effort.
        extra_videos = {}
        if args.slot_viz and slot_ids is not None and slot_ids.shape[0] > 0:
            F = int(model.framepack_num_new_video_frames)  # px frames per AR chunk
            S = int(slot_ids.shape[0])
            per_frame_slots = np.full((T, slot_ids.shape[1]), -1, dtype=np.int64)  # frame 0 = seed
            for t in range(1, T):
                per_frame_slots[t] = slot_ids[min((t - 1) // F, S - 1)]
            try:
                extra_videos["slots"] = _slots_strip(gen_full, gt_full, per_frame_slots, SLOT_COLORS)
            except Exception as e:  # noqa: BLE001
                print(f"[sample_maze] scene {i} slots strip skipped: {e}")
            if agent_pos is not None and agent_dir is not None:
                try:
                    td2 = topdown_video(
                        maze_layout, agent_pos[:T], agent_dir[:T], size=2 * int(gt.shape[1]),
                        highlight_indices_per_frame=per_frame_slots.tolist(),
                        highlight_colors=SLOT_COLORS,
                    )
                    extra_videos["topdown_slots"] = td2.transpose(0, 2, 3, 1)  # (T,H,W,3)
                except Exception as e:  # noqa: BLE001
                    print(f"[sample_maze] scene {i} topdown_slots skipped: {e}")

        # Cache-registered depth over its source frame (present for the gt / maze_da3 backends).
        cache_ids, cache_deps = result.get("cache_frame_ids"), result.get("cache_depths")
        if cache_ids and cache_deps is not None:
            try:
                extra_videos["depth"] = _depth_strip(gen_full, cache_ids, cache_deps, args.maze_depth_max_cells)
            except Exception as e:  # noqa: BLE001
                print(f"[sample_maze] scene {i} depth strip skipped: {e}")

        written = []
        if args.save_grid:
            # Grid of up to 8 evenly spaced frames, one row per panel (GT / gen / warp).
            idx = np.linspace(0, T - 1, min(8, T)).astype(int)
            grid = np.concatenate([np.concatenate(list(p[idx]), axis=1) for p in panels.values()], axis=0)
            png = scene_dir / "grid.png"
            try:
                import imageio.v2 as imageio

                imageio.imwrite(png, grid)
            except ImportError:
                png = png.with_suffix(".npy")
                np.save(png, grid)
            written.append(png.name)

        if args.save_video:
            # One video per element: <scene_dir>/{gt,gen,warp,topdown}.mp4
            for name, frames in panels.items():
                vid = _write_video(frames, scene_dir / f"{name}.mp4", args.fps)
                written.append(vid.name)
            # Extra (non-grid) videos: <scene_dir>/{slots,topdown_slots,depth}.mp4
            for name, frames in extra_videos.items():
                vid = _write_video(frames, scene_dir / f"{name}.mp4", args.fps)
                written.append(vid.name)

        mse = torch.nn.functional.mse_loss(gen_v[:, :, :T].float().cpu(), gt_v[:, :, :T].float().cpu()).item()
        # Coarse drift signal: mean pixel MSE over the first vs last fifth of the rollout.
        q = max(1, T // 5)
        early = float(np.square(gen[:q].astype(np.float32) / 127.5 - gt[:q].astype(np.float32) / 127.5).mean())
        late = float(np.square(gen[-q:].astype(np.float32) / 127.5 - gt[-q:].astype(np.float32) / 127.5).mean())
        print(
            f"[sample_maze] scene {i} ({key}): frames={T} mse={mse:.4f} "
            f"drift[early={early:.4f} late={late:.4f}] -> {', '.join(written)}"
        )

    print("[sample_maze] done.")


if __name__ == "__main__":
    main()
