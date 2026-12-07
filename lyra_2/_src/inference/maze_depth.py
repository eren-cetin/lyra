"""Maze-finetuned Depth-Anything-3 depth, as a drop-in for the simulator's GT depth.

Wraps ``MazeDepthPredictor`` from the maze depth-finetune package (``MAZE_DA3_ROOT``). Input is the
pipeline's ``[-1,1]`` pixels; output is ``[B, S, 1, 64, 64]`` float32 depth in maze cells with
``0 = invalid``, the same convention as ``MazeLyraDataset`` / ``MazeReversalDataset``. This is not
the stock ``depth_backend="da3"`` path; the two cannot be loaded in one process.

The predictor needs uint8 frames (``[-1,1]`` input is clamped without an error) on the CPU.
"Prompt ring" is the 2 px border of invalid depth in the original renders ("clean" renders have
none); ``checkpoint_original`` crops it and returns 60x60, which is zero-padded back to 64x64.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from lyra_2._ext.imaginaire.utils import log

_LYRA_ROOT = Path(__file__).resolve().parents[3]  # .../src/external/lyra
DEFAULT_BUNDLE_ROOT = Path(os.environ.get("MAZE_DA3_ROOT") or (_LYRA_ROOT / "depth_anything_3"))
# checkpoint_clean pairs with clean renders (border_px=0); checkpoint_original pairs with the
# original renders that carry the prompt ring (border_px=2).
DEFAULT_CHECKPOINT = "checkpoint_clean"

_BUNDLE = None  # module-level singleton; the bundle mutates sys.path on import


def _load_bundle(bundle_root: Path):
    """Import ``finetune.inference`` from the bundle root (idempotent)."""
    global _BUNDLE
    if _BUNDLE is not None:
        return _BUNDLE

    root = Path(bundle_root).resolve()
    if not (root / "finetune" / "inference.py").is_file():
        raise FileNotFoundError(
            f"maze-DA3 bundle not found at {root} (expected finetune/inference.py). Point "
            "MAZE_DA3_ROOT at the handover bundle, or restore the depth_anything_3 symlink."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from finetune import inference as _inf  # noqa: PLC0415 -- import must follow the sys.path insert

    _BUNDLE = _inf
    return _BUNDLE


def gt_depth_has_prompt_ring(depth: torch.Tensor, border_px: int = 2) -> bool:
    """Return True when every border pixel is invalid on every frame.

    That identifies the prompt ring of the original renders; clean renders always have valid
    pixels somewhere on the border. Accepts any ``[..., H, W]`` depth tensor with 0 = invalid.
    """
    b = int(border_px)
    strips = [depth[..., :b, :], depth[..., -b:, :], depth[..., :, :b], depth[..., :, -b:]]
    return all(float(s.max()) <= 0.0 for s in strips)


class MazeDepthBackend:
    """Predict maze-cell depth for the AR pipeline from RGB alone.

    Args:
        bundle_root: The maze depth-finetune package directory.
        checkpoint: Checkpoint subdirectory; selects the model and its conventions (border_px,
            input_size) from its own ``config.json``.
        mode: ``"nested"`` (pose-conditioned multiview anchored to the metric branch, the default)
            or ``"metric"`` (per-frame mono). A single frame always takes the metric branch.
        precision: ``"fp32"`` or ``"bf16"``; bf16 autocasts the backbone only (weights stay fp32).
        max_cells: Depth above this is treated as invalid.
    """

    def __init__(
        self,
        *,
        bundle_root=DEFAULT_BUNDLE_ROOT,
        checkpoint: str = DEFAULT_CHECKPOINT,
        mode: str = "nested",
        precision: str = "fp32",
        device: str = "cuda",
        max_cells: float = 15.0,
        min_cells: float = 1e-2,
    ) -> None:
        assert mode in ("nested", "metric"), f"unsupported maze-depth mode: {mode}"
        bundle = _load_bundle(bundle_root)

        ckpt = Path(bundle_root) / checkpoint
        if not ckpt.is_dir():
            ckpt = Path(checkpoint)  # allow an absolute path

        if ckpt.is_file():
            ckpt = ckpt.parent  # also accept the model.safetensors path directly

        assert (ckpt / "config.json").is_file(), f"no config.json under {ckpt}"
        self.checkpoint_name = ckpt.name

        self.mode = mode
        self.max_cells = float(max_cells)
        self.min_cells = float(min_cells)
        self.device = torch.device(device)
        # Build the net directly on the target device to keep host memory low.
        with torch.device(device):
            self._p = bundle.MazeDepthPredictor(str(ckpt), mode=mode, device=device, precision=precision)
        self.border_px = int(self._p.border_px)
        self._stats: dict = {}

        log.info(
            f"[maze_da3] {ckpt.name} mode={mode} precision={precision} border_px={self.border_px} "
            f"input_size={self._p.input_size}",
            rank0_only=True,
        )

    @torch.no_grad()
    def predict(
        self,
        rgb_B_3_S_H_W: torch.Tensor,
        w2c_B_S_4_4: torch.Tensor | None = None,
        ref_depth_B_R_1_H_W: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict depth for one window of frames.

        Args:
            rgb_B_3_S_H_W: [B, 3, S, H, W] pixels in [-1, 1], any device.
            w2c_B_S_4_4: [B, S, 4, 4] OpenCV world-to-camera. Used only by the nested branch, and
                only for S > 1 (``MazeDepthPredictor`` gates pose conditioning on ``S > 1``).
            ref_depth_B_R_1_H_W: Optional [B, R, 1, H, W] metric depth (0 = invalid) already
                assigned to the first R frames of the window. When given (nested mode, S > R), the
                multiview depth is scaled by one least-squares scalar fitted to these frames instead
                of to the mono metric branch, so consecutive windows share one scale. Both scales
                are logged (``scale_mono`` and the applied ``scale``).

        Returns:
            [B, S, 1, H, W] float32 depth in maze cells on the input device, 0 = invalid (sky, the
            prompt ring, and out-of-range).
        """
        assert rgb_B_3_S_H_W.dim() == 5, f"expected [B,3,S,H,W], got {tuple(rgb_B_3_S_H_W.shape)}"
        B, _, S, H, W = rgb_B_3_S_H_W.shape
        assert B == 1, f"maze-DA3 backend assumes batch size 1, got {B}"
        out_device = rgb_B_3_S_H_W.device

        # (B,3,S,H,W) [-1,1] -> (B,S,H,W,3) uint8 on CPU, the exact inverse of the datasets'
        # uint8/127.5 - 1.
        frames = rgb_B_3_S_H_W.permute(0, 2, 3, 4, 1).float().clamp(-1.0, 1.0)
        frames = ((frames + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()

        # A single frame has no multiview signal, so use the metric branch.
        self._p.mode = "metric" if (self.mode == "nested" and S == 1) else self.mode
        w2c = None
        if self._p.mode == "nested" and w2c_B_S_4_4 is not None:
            w2c = w2c_B_S_4_4.reshape(B, S, 4, 4).float().cpu()

        out = self._p(frames, w2c=w2c)

        depth = out["depth"].reshape(B, S, *out["depth"].shape[-2:]).float()
        sky = out.get("sky_mask")
        scale_mono = float(out["scale"].mean()) if "scale" in out else None
        scale_chain = None
        if ref_depth_B_R_1_H_W is not None and "scale" in out:
            # Undo the per-call mono scale and re-fit one scalar (masked least squares) against the
            # depth already committed for the overlap frames. Those carry the pad ring; crop it.
            R = int(ref_depth_B_R_1_H_W.shape[1])
            assert 0 < R < S, f"chain anchor needs 0 < R < S, got R={R}, S={S}"
            raw = depth / out["scale"].reshape(B, 1, 1, 1).float().clamp_min(1e-6)
            ref = ref_depth_B_R_1_H_W[:, :, 0].float().cpu()
            if self.border_px:
                b = self.border_px
                ref = ref[..., b:-b, b:-b]
            a = raw[:, :R]
            m = ref
            mask = (m > 0) & (a > 1e-3)
            if sky is not None:
                mask &= ~sky.reshape(depth.shape)[:, :R]
            if int(mask.sum()) >= 64:
                a_m, m_m = a[mask], m[mask]
                scale_chain = float((a_m * m_m).sum() / (a_m * a_m).sum().clamp_min(1e-12))
                depth = raw * scale_chain
            else:
                log.warning("[maze_da3] chain anchor: too few overlap pixels, keeping the mono anchor",
                            rank0_only=True)
        n_px = depth.numel()
        frac_sky = float(sky.float().mean()) if sky is not None else 0.0
        if sky is not None:
            depth = depth.masked_fill(sky.reshape(depth.shape), 0.0)
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        over = depth > self.max_cells  # captured before zeroing so the rate can be logged
        depth = depth.masked_fill((depth < self.min_cells) | over, 0.0)

        # 60x60 -> 64x64. The zero ring matches the GT arrays, and the pad inverts the crop, so the
        # pipeline's 64x64 intrinsics stay correct.
        if self.border_px:
            depth = F.pad(depth, (self.border_px,) * 4, value=0.0)
        assert depth.shape[-2:] == (H, W), (
            f"padded depth is {tuple(depth.shape[-2:])}, expected {(H, W)}; border_px="
            f"{self.border_px} does not match the frame size"
        )

        valid = depth > 0
        self._stats = {
            "frac_sky": round(frac_sky, 4),
            "frac_invalid": round(float(1.0 - valid.float().mean()), 4),
            "frac_over_max": round(float(over.float().mean()), 6),
            "median_cells": round(float(depth[valid].median()) if valid.any() else 0.0, 4),
            "p99_cells": round(float(depth[valid].quantile(0.99)) if valid.any() else 0.0, 4),
            # Scale fitted for this call.
            "scale": round(scale_chain if scale_chain is not None else scale_mono, 4)
            if scale_mono is not None else None,
            "scale_mono": round(scale_mono, 4) if scale_mono is not None else None,
            "px": n_px,
        }
        return depth.unsqueeze(2).to(device=out_device, dtype=torch.float32)

    def last_stats(self) -> dict:
        """Diagnostics from the most recent :meth:`predict` call."""
        return dict(self._stats)

    def assert_ring_convention(self, gt_depth: torch.Tensor) -> None:
        """Assert the checkpoint's border convention matches the incoming data.

        Call once on the first batch's GT depth: ``checkpoint_original`` expects the prompt ring,
        ``checkpoint_clean`` expects clean frames.

        Raises:
            AssertionError: On either pairing mismatch.
        """
        ringed = gt_depth_has_prompt_ring(gt_depth)
        if self.border_px > 0 and not ringed:
            raise AssertionError(
                f"frames carry no prompt ring but {self.checkpoint_name} crops border_px="
                f"{self.border_px}; use --maze-depth-checkpoint checkpoint_clean or point the "
                "data root at the ringed original set"
            )
        if self.border_px == 0 and ringed:
            raise AssertionError(
                f"frames carry the 2px prompt ring but {self.checkpoint_name} expects clean "
                "frames (border_px=0); use --maze-depth-checkpoint checkpoint_original or the "
                "clean data root"
            )


def add_cli_args(ap) -> None:
    """Register the shared depth-backend flags on an ArgumentParser.

    Shared by ``sample_maze.py`` and ``tasks/retrieval.py`` so both use the same defaults.
    """
    ap.add_argument(
        "--depth-backend",
        choices=["gt", "maze_da3"],
        default="gt",
        help="Depth for the spatial cache and the warp conditioning. 'gt' is the simulator's depth "
        "(the control arm); 'maze_da3' predicts it from RGB with the maze-finetuned DA3, so the "
        "rollout carries no ground-truth depth.",
    )
    ap.add_argument("--maze-depth-bundle", default=str(DEFAULT_BUNDLE_ROOT))
    ap.add_argument(
        "--maze-depth-checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="checkpoint_clean pairs with the clean re-render (no ring, border_px=0); "
        "checkpoint_original pairs with the original ringed shards (2px ring cropped internally).",
    )
    ap.add_argument("--maze-depth-mode", choices=["nested", "metric"], default="nested")
    ap.add_argument("--maze-depth-precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--maze-depth-window", type=int, default=6, help="frames per prefill predictor call")
    ap.add_argument("--maze-depth-max-cells", type=float, default=15.0)
    ap.add_argument(
        "--maze-depth-anchor",
        choices=["percall", "chain"],
        default="percall",
        help="How the nested branch's canonical-gauge depth is made metric per AR chunk. 'percall' "
        "(the bundle's behaviour) fits one scalar per call against the mono metric branch, so the "
        "spatial cache stitches an independent gauge per chunk (measured anchor std 0.175 across "
        "chunks). 'chain' includes the previous chunk's last 2 frames in the window and re-fits "
        "the scalar against the depth already committed for them, so the whole rollout shares the "
        "seed's gauge. No ground truth in either.",
    )


def backend_from_args(args, *, device: str = "cuda") -> MazeDepthBackend | None:
    """Build the backend when ``--depth-backend maze_da3`` was requested, else None.

    Call once per process, before any per-scene loop: the checkpoint is large and the evaluation
    scripts build a fresh pipeline per scene.
    """
    if args.depth_backend != "maze_da3":
        return None
    # The nested branch is pose-conditioned and needs the true 5.71 deg tilt; the metric branch
    # ignores poses.
    if args.maze_depth_mode == "nested":
        assert abs(float(getattr(args, "camera_pitch_deg", 5.71)) - 5.71) < 1e-6, (
            "maze-depth mode 'nested' conditions on the camera poses and assumes the true 5.71 deg "
            "mount tilt; re-run with --camera-pitch-deg 5.71 or --maze-depth-mode metric"
        )
    return MazeDepthBackend(
        bundle_root=args.maze_depth_bundle,
        checkpoint=args.maze_depth_checkpoint,
        mode=args.maze_depth_mode,
        precision=args.maze_depth_precision,
        device=device,
        max_cells=args.maze_depth_max_cells,
    )


if __name__ == "__main__":
    # Smoke test: conventions and padding, then one prediction on --device.
    import argparse

    import numpy as np

    ap = argparse.ArgumentParser(description="Smoke-check the maze-DA3 backend conventions.")
    ap.add_argument("--bundle-root", default=str(DEFAULT_BUNDLE_ROOT))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    bundle = _load_bundle(Path(args.bundle_root))
    import depth_anything_3

    print(f"da3 package: {depth_anything_3.__file__}")
    from finetune.geometry import maze_intrinsics

    k60, k64 = maze_intrinsics(60, 2), maze_intrinsics(64, 0)
    print(f"K(60,b=2) f={float(k60[0, 0]):.4f} c=({float(k60[0, 2]):.0f},{float(k60[1, 2]):.0f})")
    print(f"K(64,b=0) f={float(k64[0, 0]):.4f} c=({float(k64[0, 2]):.0f},{float(k64[1, 2]):.0f})")
    assert abs(float(k60[0, 0]) - float(k64[0, 0])) < 1e-4, "focal changed across the crop"
    assert abs(float(k64[0, 2]) - float(k60[0, 2]) - 2.0) < 1e-4, "pad offset != border_px"

    # uint8 round trip: the dataset's own encoding must survive [-1,1] -> uint8 exactly.
    rng = np.random.default_rng(0)
    u8 = rng.integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    v = torch.from_numpy(u8).float().div_(127.5).sub_(1.0)
    back = ((v + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    assert torch.equal(back, torch.from_numpy(u8)), "uint8 round trip is lossy"
    print("PASS: intrinsics pad inverse + uint8 round trip")

    be = MazeDepthBackend(bundle_root=args.bundle_root, checkpoint=args.checkpoint, device=args.device)
    print(f"border_px={be.border_px} (from {be.checkpoint_name}/config.json)")
    rgb = torch.rand(1, 3, 3, 64, 64, device=args.device) * 2 - 1
    w2c = torch.eye(4, device=args.device).expand(1, 3, 4, 4).contiguous()
    d = be.predict(rgb, w2c)
    assert d.shape == (1, 3, 1, 64, 64), d.shape
    bp = be.border_px
    if bp:
        ring = torch.cat([d[..., :bp, :].flatten(), d[..., -bp:, :].flatten(),
                          d[..., :, :bp].flatten(), d[..., :, -bp:].flatten()])
        assert float(ring.abs().max()) == 0.0, "padded ring is not exactly zero"
        print(f"PASS: predict -> {tuple(d.shape)}, ring exactly 0, stats={be.last_stats()}")
    else:
        print(f"PASS: predict -> {tuple(d.shape)} (border_px=0, no pad ring), stats={be.last_stats()}")
