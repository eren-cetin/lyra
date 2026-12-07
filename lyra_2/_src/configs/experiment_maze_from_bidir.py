"""Maze finetune of Lyra 2.0 initialised from a pretrained bidirectional DiT.

Follows upstream's ``lyra2`` recipe (``experiment.py``) at a ~270M-parameter model size. The init is
the parent SMART repo's bidirectional Wan2.1-backbone DiT, converted by
``src/utils/export_dit_to_lyra.py``; both stacks use the same Wan2.1 RoPE, so the attention weights
transfer directly.

Registers the GeoCache baseline ``maze_small_ftvae_clean_v7`` and a 50-iteration smoke variant
``maze_small_ftvae_clean_v7_smoke``; the ``_ftvae_clean_v*`` helpers below build it step by step.
Launch via ``scripts/maze/baselines/geocache_train.sh`` in the parent repo, which supplies
``checkpoint.load_path`` and the output root.
"""

import os
from pathlib import Path

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from lyra_2._ext.imaginaire.lazy_config import LazyCall as L
from lyra_2._ext.imaginaire.lazy_config import LazyDict
from lyra_2._src.callbacks.maze_training_logger import MazeTrainingLoggerCallback
from lyra_2._src.callbacks.training import LocalGradClipCallback
from lyra_2._src.modules.selective_activation_checkpoint import SACConfig
from lyra_2._src.networks.wan2pt1_lyra2 import Lyra2WanModel

cs = ConfigStore.instance()

# Trainable set from upstream experiment.py. Applied by MazeLyra2Model.__init__
# (WANDiffusionModel.__init__ re-enables all gradients after build_net). "patch_embedding" also
# covers clean_patch_embeddings and patch_embedding_buffer by substring.
_TRAINABLE = "cam_encoder,buffer_encoder,self_attn,clean_patch_embeddings,patch_embedding"

# Must match the converted checkpoint: the non-strict loader drops shape mismatches without an
# error. Keep in step with the parent repo's pretrain DiT config and
# configs/utils/export_dit_to_lyra.yaml.
WAN2PT1_280M_I2V_LYRA2_BIDIR: LazyDict = L(Lyra2WanModel)(
    dim=1024,
    eps=1e-06,
    ffn_dim=6400,
    freq_dim=256,
    in_dim=36,  # [ latent(16) | mask(4) | cond(16) ]
    model_type="i2v",
    num_heads=8,  # head_dim = 1024/8 = 128, as Wan2.1 at every scale
    num_layers=14,
    out_dim=16,
    text_len=512,
    patch_size=(1, 1, 1),  # 64x64 -> 8x8 latent; keep all 8x8 tokens
    disable_cross_attn=True,  # maze has no text/CLIP signal
    cp_comm_type="p2p",
    sac_config=L(SACConfig)(mode="none"),
    postpone_checkpoint=False,
    # buffer_* / use_correspondence / use_plucker_condition / inject_kq_only are set by
    # Lyra2Model.build_net, which derives buffer_in_dim from the framepack spatial-slot count.
)


# ---- finetuned Wan-VAE ------------------------------------------------------------------------
# Read from the parent repo's VAE config rather than copied, so the weights and their latent
# statistics stay paired.
_LYRA_ROOT = Path(__file__).resolve().parents[3]  # .../src/external/lyra
_REPO = _LYRA_ROOT.parents[2]  # the main SMART repo root
_FT_VAE_YAML = _REPO / "configs" / "model" / "vae" / "finetuned_maze64.yaml"
_FT_VAE_YAML_CLEAN = _REPO / "configs" / "model" / "vae" / "finetuned_maze64_clean.yaml"

# Memory Maze shards (train / eval) of the parent repo, paired with the ``_clean`` VAE config above.
_MAZE_TRAIN_ROOT_CLEAN = str(_REPO / "data" / "maze" / "raw" / "train")
_MAZE_EVAL_ROOT_CLEAN = str(_REPO / "data" / "maze" / "raw" / "eval")


def _load_ft_vae(yaml_path: Path = _FT_VAE_YAML) -> tuple[str, list[float], list[float]]:
    """Read ``(vae_path, latent_mean, latent_std)`` from the parent repo's vae config.

    The yaml interpolates ``${oc.env:PWD}`` and Lyra runs from its own root, so ``PWD`` is pinned
    to the parent repo while resolving.

    Raises:
        FileNotFoundError: If the config is missing.
    """
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"finetuned-VAE config not found at {yaml_path}; the ftvae experiments read their "
            "weights + whitening constants from the parent repo"
        )

    prev = os.environ.get("PWD")
    os.environ["PWD"] = str(_REPO)
    try:
        cfg = OmegaConf.load(yaml_path)
        OmegaConf.resolve(cfg)
        return str(cfg.vae_path), list(cfg.latent_mean), list(cfg.latent_std)
    finally:
        if prev is None:
            os.environ.pop("PWD", None)
        else:
            os.environ["PWD"] = prev


def _from_bidir_experiment(
    job_name: str, smoke: bool = False, ft_vae: bool = False, clean_data: bool = False
) -> dict:
    """Build the base from-bidir experiment node.

    Args:
        job_name: Output folder leaf (not the Hydra selector); the run lands in
            ``<IMAGINAIRE_OUTPUT_ROOT>/lyra2_from_bidir/memorymaze/<job_name>``.
        smoke: Shorten everything for a pipeline check.
        ft_vae: Use the finetuned maze VAE from the parent repo's config.
        clean_data: Stream the ``_clean`` maze shards (train and val) and, with ``ft_vae``, the
            matching VAE config.

    Returns:
        The experiment dict.
    """
    exp = dict(
        defaults=[
            {"override /model": "ddp_maze_lyra2_spatial"},
            {"override /net": "wan2pt1_280M_i2v_lyra2_bidir"},
            {"override /conditioner": "lyra2_conditioner"},
            # The base default `dummy` (DummyCheckpointer) never writes a checkpoint.
            {"override /ckpt_type": "dcp"},
            {"override /data_train": "maze_streaming_train"},
            {"override /data_val": "maze_streaming_val"},
            "_self_",  # must stay last so these keys merge over the group nodes
        ],
        job=dict(project="lyra2_from_bidir", group="memorymaze", name=job_name),
        model=dict(
            config=dict(
                # Base default is `power` with enabled=True, which builds a second full net.
                ema=dict(enabled=False),
                # Match the bidir init's wan_shift=1.0 pretraining; eval with sample_maze --shift 1.0.
                shift=1,
                # ---- framepack geometry: matched to the SMART DiT's full-resolution context ----
                # 1 anchor + 6 temporal context + 3 spatial slots + 3 generated latents, all
                # uncompressed (kernel size 1), 64 tokens per latent frame. g3 = 12 pixel frames per
                # segment, so 401 frames allow (401-1)//12 = 33 segments.
                framepack_type="f1k1f3s1f6k1_g3",
                state_t=3,
                max_segments=4 if smoke else 33,
                starting_frame_ratio=0.0,
                # ---- the bootstrap ----
                # Copies the loaded patch_embedding into clean_patch_embeddings at iteration 0,
                # after the checkpoint load.
                init_framepack_weights=True,
                framepack_trainable_modules=_TRAINABLE,
                # ---- upstream lyra2: self-augmentation (exposure-bias reduction) ----
                # Self-augmentation supports batch size 1 only.
                self_aug_enabled=True,
                self_aug_steps=1,
                self_aug_guidance=1.0,  # ==1.0 skips the uncond pass
                self_aug_scheduler_shift=1.0,
                self_aug_every_k=2,
                self_aug_prob=1.0,
                self_aug_max_T=500,
                self_aug_copy_chunk=True,
                self_aug_encode_gt_with_clean_history=True,
                # ---- upstream lyra2: spatial-region corruption ----
                apply_corruption_to_spatial_region="noise_with_sigma",
                augment_sigma_sample_p_mean=-3.0,
                augment_sigma_sample_p_std=2.0,
                augment_sigma_sample_multiplier=1.0,
                # ---- spatial memory (maze tuning) ----
                spatial_memory_use_image=True,  # required by Lyra2Model
                spatial_memory_stride=4,
                spatial_memory_skip_recent=16,
                spatial_memory_downsample=1,  # full-res depth point cloud (4 too coarse at 64x64)
                warp_chunk_size=16,
                # Looser than upstream's 0.05, which removes most warp points at 64x64.
                warp_continuity_ratio_thresh=0.45,
                fsdp_shard_size=1,  # DDP
                precision="bfloat16",
                # Kept from upstream's recipe; no effect under DDP.
                use_mp_policy_fsdp=True,
                keep_original_net_dtype=True,
                # The released snapshot ships no empty_string_umt5.pt, so text dropout would crash;
                # the dataset injects a constant negative_prompt.pt embedding instead.
                conditioner=dict(text=dict(dropout_rate=0.0), wanclip=dict(disable_clip_forward=True)),
            ),
        ),
        model_parallel=dict(context_parallel_size=1),
        # Upstream finetunes at 3e-5; this base uses 1e-4 with a flat post-warmup schedule (clipping
        # and LR decay are added in _ftvae_clean_v5). train_time_weight stays "uniform".
        optimizer=dict(lr=1e-4),
        scheduler=dict(warm_up_steps=[10] if smoke else [2000]),
        checkpoint=dict(
            save_iter=20 if smoke else 100,
            # load_path is supplied by the launcher and used only on the first submit; requeues
            # resume from the run's latest_checkpoint.txt, which takes precedence.
            load_path="",
            load_training_state=False,  # weights only: fresh optimizer/iteration
            strict_resume=False,
            save_to_object_store=dict(enabled=False),
            load_from_object_store=dict(enabled=False),
        ),
        trainer=dict(
            max_iter=50 if smoke else 50000,
            logging_iter=5 if smoke else 10,
            run_validation=True,
            validation_iter=25 if smoke else 2000,
            max_val_iter=1 if smoke else 2,
            # batch_size=1 is forced by self-aug, so the effective batch comes from accumulation.
            grad_accum_iter=1 if smoke else 4,
            callbacks=dict(iter_logger=L(MazeTrainingLoggerCallback)()),
            ddp=dict(find_unused_parameters=True, static_graph=False),
        ),
        dataloader_train=dict(
            batch_size=1,  # mandatory under self_aug_enabled
            dataset=dict(num_frames=101 if smoke else 401),
        ),
    )
    if clean_data:
        exp["dataloader_train"]["dataset"]["roots"] = [_MAZE_TRAIN_ROOT_CLEAN]
        exp["dataloader_val"] = dict(dataset=dict(roots=[_MAZE_EVAL_ROOT_CLEAN]))

    if ft_vae:
        # The tokenizer group lives at `model.config.tokenizer`, not at the config root.
        vae_pth, latent_mean, latent_std = _load_ft_vae(_FT_VAE_YAML_CLEAN if clean_data else _FT_VAE_YAML)
        exp["model"]["config"]["tokenizer"] = dict(
            vae_pth=vae_pth, latent_mean=latent_mean, latent_std=latent_std
        )

    return exp


def register_from_bidir_net():
    cs.store(
        group="net",
        package="model.config.net",
        name="wan2pt1_280M_i2v_lyra2_bidir",
        node=WAN2PT1_280M_I2V_LYRA2_BIDIR,
    )


def _ftvae_clean_v2(job_name: str, smoke: bool = False) -> dict:
    """Use the ``_clean`` data and VAE with a stride-1 spatial-memory pool (training and inference)."""
    node = _from_bidir_experiment(job_name, smoke=smoke, ft_vae=True, clean_data=True)
    node["model"]["config"]["spatial_memory_stride"] = 1
    return node


def _ftvae_clean_v3(job_name: str, smoke: bool = False) -> dict:
    """Add 9 spatial slots (framepack ``f1k1f9s1f6k1_g3``), three per generated latent frame.

    build_net derives ``buffer_in_dim = 256 * 9 = 2304``, so the init must be exported with
    ``net.buffer_in_dim=2304``.
    """
    node = _ftvae_clean_v2(job_name, smoke=smoke)
    node["model"]["config"]["framepack_type"] = "f1k1f9s1f6k1_g3"
    return node


def _ftvae_clean_v4(job_name: str, smoke: bool = False) -> dict:
    """Change the spatial-memory training setup.

      1. ``spatial_memory_causal=True``: the training pool holds only past frames.
      2. ``spatial_memory_skip_recent=0``: no exclusion window (safe only together with 1).
      3. No spatial-slot corruption or dropout.
      4. ``ffn`` added to the trainable whitelist.
    """
    node = _ftvae_clean_v3(job_name, smoke=smoke)
    cfg = node["model"]["config"]
    cfg["spatial_memory_causal"] = True
    cfg["spatial_memory_skip_recent"] = 0
    cfg["apply_corruption_to_spatial_region"] = "none"
    cfg["spatial_memory_drop_rate"] = 0.0
    cfg["framepack_trainable_modules"] = f"{_TRAINABLE},ffn"
    return node


def _ftvae_clean_v5(job_name: str, smoke: bool = False) -> dict:
    """Add gradient clipping, LR decay and first-segment memory options.

    Gradient clipping 0.1 with NaN scrubbing, LR decayed to 0.3x over 60k iterations. The i2v
    branch picks between seed-only memory and the causal pool, windows can start mid-episode, and
    frame 0 is admissible to the spatial memory.
    """
    node = _ftvae_clean_v4(job_name, smoke=smoke)
    cfg = node["model"]["config"]
    cfg["starting_frame_ratio"] = 0.2
    cfg["i2v_full_memory_prob"] = 0.5
    cfg["spatial_memory_admit_frame0"] = True
    node["scheduler"] = dict(
        warm_up_steps=[10] if smoke else [250],
        cycle_lengths=[60000],
        f_start=[1.0e-6],
        f_max=[1.0],
        f_min=[0.3],
    )
    node["trainer"]["max_iter"] = 50 if smoke else 60000
    # After iter_logger so the logged grad norm stays pre-clip.
    node["trainer"]["callbacks"]["grad_clip"] = L(LocalGradClipCallback)(clip_norm=0.1, force_finite=True)
    return node


def _ftvae_clean_v5p1(job_name: str, smoke: bool = False) -> dict:
    """Use multi-view retrieval in training: 3 evenly spaced targets across the chunk.

    Upstream uses multi-view retrieval only at inference. Evaluate with ``--num-retrieval-views 3``;
    the evaluation script defaults to 1.
    """
    node = _ftvae_clean_v5(job_name, smoke=smoke)
    node["model"]["config"]["spatial_memory_retrieval_views"] = 3
    return node


register_from_bidir_net()


def _ftvae_clean_v7(job_name: str, smoke: bool = False) -> dict:
    """Widen self-augmentation to the AR regime (the GeoCache baseline recipe).

    ``self_aug_max_T`` 500 -> 1000 (the noised chunk may start from pure noise) and
    ``self_aug_steps`` 1 -> 4, so the self-generated history is closer to the real AR history.
    Meant to start from a ``_ftvae_clean_v5p1`` checkpoint (weights only, via
    ``checkpoint.load_path``); the LR factor decays from 0.65 to 0.3 over 6k iterations.
    """
    node = _ftvae_clean_v5p1(job_name, smoke=smoke)
    cfg = node["model"]["config"]
    cfg["self_aug_max_T"] = 1000
    cfg["self_aug_steps"] = 4
    node["scheduler"] = dict(
        warm_up_steps=[10] if smoke else [100],
        cycle_lengths=[6000],
        f_start=[1.0e-6],
        f_max=[0.65],
        f_min=[0.3],
    )
    node["trainer"]["max_iter"] = 50 if smoke else 6000
    return node


def register_lyra2_from_bidir_ftvae_clean_v7():
    """Register ``maze_small_ftvae_clean_v7`` (output leaf ``finetuned_ftvae_clean_v7``)."""
    cs.store(
        group="experiment",
        package="_global_",
        name="maze_small_ftvae_clean_v7",
        node=_ftvae_clean_v7("finetuned_ftvae_clean_v7"),
    )


def register_lyra2_from_bidir_ftvae_clean_v7_smoke():
    """Register the 50-iteration smoke variant ``maze_small_ftvae_clean_v7_smoke``."""
    cs.store(
        group="experiment",
        package="_global_",
        name="maze_small_ftvae_clean_v7_smoke",
        node=_ftvae_clean_v7("finetuned_ftvae_clean_v7_smoke", smoke=True),
    )


register_lyra2_from_bidir_ftvae_clean_v7()
register_lyra2_from_bidir_ftvae_clean_v7_smoke()
