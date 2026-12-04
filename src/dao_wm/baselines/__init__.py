"""Compute-matched baseline trainers (Model-Free Clipped PPO and Action-Chunk DynamicVLA)."""

from dao_wm.baselines.ppo_trainer import PPOConfig, PPOTrainer
from dao_wm.baselines.vla_chunk_trainer import (
    DynamicVLAChunkPolicy,
    generate_cem_ballistic_demos,
    load_vla_chunk_policy,
    train_dynamic_vla_pipeline,
)

__all__ = [
    "PPOConfig",
    "PPOTrainer",
    "DynamicVLAChunkPolicy",
    "generate_cem_ballistic_demos",
    "load_vla_chunk_policy",
    "train_dynamic_vla_pipeline",
]
