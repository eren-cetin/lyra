"""Gradient clipping callback, ported from a later revision of nv-tlabs/lyra.

Wired via the experiment node, e.g.::

    trainer=dict(callbacks=dict(grad_clip=L(LocalGradClipCallback)(clip_norm=0.1, force_finite=True)))

Keep the entry after ``iter_logger`` so the logger still records the pre-clip gradient norm
(CallBackGroup preserves dict insertion order).
"""

import torch

from lyra_2._ext.imaginaire.utils.callback import Callback


@torch.jit.script
def _fused_nan_to_num(gradients: list[torch.Tensor]) -> None:
    for gradient in gradients:
        torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0, out=gradient)


class LocalGradClipCallback(Callback):
    """Scrub non-finite gradients and clip the global grad norm before each optimizer step.

    Args:
        clip_norm: Maximum global L2 norm passed to ``model.clip_grad_norm_``.
        force_finite: If True, replace NaN/inf gradient entries with 0.0 first.

    Attributes:
        last_total_norm: Pre-clip global norm from the most recent step (diagnostics).
    """

    def __init__(self, clip_norm: float = 0.1, force_finite: bool = True):
        self.clip_norm = float(clip_norm)
        self.force_finite = bool(force_finite)
        self.last_total_norm: float | None = None

    def on_before_optimizer_step(
        self,
        model_ddp,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        del optimizer, scheduler, grad_scaler, iteration
        model = (
            model_ddp.module
            if isinstance(model_ddp, torch.nn.parallel.DistributedDataParallel)
            else model_ddp
        )
        if self.force_finite:
            gradients = []
            for parameter in model.parameters():
                if parameter.grad is not None:
                    gradients.append(parameter.grad)
            _fused_nan_to_num(gradients)
        total_norm = model.clip_grad_norm_(self.clip_norm)
        if isinstance(total_norm, torch.Tensor):
            self.last_total_norm = float(total_norm.detach().float().cpu())
        else:
            self.last_total_norm = float(total_norm)
