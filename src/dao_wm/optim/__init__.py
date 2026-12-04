"""Optimizers and differentiable trajectory optimization routines."""

from dao_wm.optim.bptt import (
    BPTTConfig,
    clip_cotangent_to_batch_median,
    compute_imagined_bptt_losses,
    compute_td_lambda_targets,
    with_cotangent_clip,
)
from dao_wm.optim.muon import (
    HybridMuonAdamW,
    build_hybrid_optimizer,
    zeropower_via_newtonschulz5,
)

__all__ = [
    "zeropower_via_newtonschulz5",
    "HybridMuonAdamW",
    "build_hybrid_optimizer",
    "BPTTConfig",
    "clip_cotangent_to_batch_median",
    "with_cotangent_clip",
    "compute_td_lambda_targets",
    "compute_imagined_bptt_losses",
]
