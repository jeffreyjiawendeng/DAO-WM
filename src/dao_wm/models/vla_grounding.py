"""Pre-swing multimodal spatial goal and proprioceptive-heft physical context grounding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dao_wm.models.world_model import DifferentiableWorldModel


class LoRALinear(nn.Module):
    """Low-rank adapter wrapper around a frozen nn.Linear projection."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        """Initialize rank-r LoRA matrices A and B around frozen `base_linear`.

        Args:
            base_linear: Pre-existing linear layer whose base weights are frozen.
            rank: Low-rank bottleneck dimension r.
            alpha: LoRA scaling numerator (scale = alpha / r).
        """
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, rank))
        self.lora_a = nn.Parameter(torch.randn(rank, base_linear.in_features) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(base_linear.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate frozen base projection plus scaled low-rank delta.

        Args:
            x: Input feature tensor, shape (..., in_features).

        Returns:
            Projected tensor, shape (..., out_features).
        """
        delta = (x @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + self.scale * delta


class FastViTSpatialStem(nn.Module):
    """Hybrid depthwise-separable convolutional + self-attention dual-view visual stem."""

    def __init__(self, embed_dim: int = 256) -> None:
        """Initialize compact multi-stage spatial token encoder for 384x384 RGB views.

        Args:
            embed_dim: Output token channel dimensionality.
        """
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1, groups=48, bias=False),
            nn.Conv2d(48, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, groups=128, bias=False),
            nn.Conv2d(128, self.embed_dim, kernel_size=1, bias=False),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=4, batch_first=True)

    def forward(self, rgb_workspace: Tensor, rgb_wrist: Tensor) -> tuple[Tensor, Tensor]:
        """Encode workspace and wrist RGB frames into spatial tokens and pooled object features.

        Args:
            rgb_workspace: Third-person RGB tensor in [0, 1], shape (B, 3, H, W).
            rgb_wrist: Wrist-camera RGB tensor in [0, 1], shape (B, 3, H, W).

        Returns:
            Tuple of:
                vis_tokens: Concatenated dual-view spatial tokens, shape (B, 32, embed_dim).
                obj_token: Pooled wrist-centric object appearance vector, shape (B, embed_dim).
        """
        f_work = self.conv_stem(rgb_workspace).flatten(2).transpose(1, 2)
        f_wrist = self.conv_stem(rgb_wrist).flatten(2).transpose(1, 2)
        tokens = self.norm(torch.cat([f_work, f_wrist], dim=1))
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm(tokens + attn_out)
        obj_token = torch.mean(tokens[:, 16:, :], dim=1)
        return tokens, obj_token


class SmolLanguageBackbone(nn.Module):
    """16-layer causal multimodal sequence backbone with optional HuggingFace SmolLM2 weights."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_layers: int = 16,
        model_id: str = "HuggingFaceTB/SmolLM2-360M",
        load_pretrained: bool = False,
        vocab_buckets: int = 4096,
    ) -> None:
        """Initialize either truncated HuggingFace SmolLM2-360M or native 16-layer Transformer.

        Args:
            embed_dim: Shared multimodal hidden dimension.
            num_layers: Number of causal transformer blocks to execute (default 16).
            model_id: HuggingFace repository identifier when `load_pretrained=True`.
            load_pretrained: Whether to load pretrained weights via `transformers`.
            vocab_buckets: Hash vocabulary size for offline deterministic tokenization.
        """
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.vocab_buckets = int(vocab_buckets)
        self.use_hf = False
        self.hf_tokenizer = None
        self.hf_model = None
        self.in_adapter: nn.Module = nn.Identity()
        self.out_adapter: nn.Module = nn.Identity()

        if load_pretrained:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(model_id)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                lm = AutoModelForCausalLM.from_pretrained(model_id)
                if hasattr(lm, "model") and hasattr(lm.model, "layers"):
                    lm.model.layers = lm.model.layers[: self.num_layers]
                for p in lm.parameters():
                    p.requires_grad_(False)
                hf_dim = int(lm.config.hidden_size)
                self.hf_tokenizer = tok
                self.hf_model = lm
                self.in_adapter = nn.Linear(self.embed_dim, hf_dim)
                self.out_adapter = nn.Linear(hf_dim, self.embed_dim)
                self.use_hf = True
            except Exception:
                self.use_hf = False

        if not self.use_hf:
            self.token_embed = nn.Embedding(self.vocab_buckets, self.embed_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=4,
                dim_feedforward=self.embed_dim * 2,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.layers = nn.TransformerEncoder(
                enc_layer, num_layers=self.num_layers, enable_nested_tensor=False
            )
            self.final_norm = nn.LayerNorm(self.embed_dim)

    def _hash_prompts(self, prompts: list[str], max_len: int, device: torch.device) -> Tensor:
        """Deterministically hash whitespace-split language tokens into integer IDs."""
        batch_ids = torch.zeros((len(prompts), max_len), dtype=torch.long, device=device)
        for i, text in enumerate(prompts):
            words = text.lower().replace(",", " ").replace(".", " ").split()
            for j, w in enumerate(words[:max_len]):
                h_val = sum((idx + 1) * ord(ch) for idx, ch in enumerate(w))
                batch_ids[i, j] = (h_val % (self.vocab_buckets - 1)) + 1
        return batch_ids

    def forward(self, prefix_tokens: Tensor, prompts: list[str]) -> Tensor:
        """Fuse visual/proprioceptive prefix tokens with natural-language instructions.

        Args:
            prefix_tokens: Multimodal prefix embeddings, shape (B, N_prefix, embed_dim).
            prompts: List of B natural-language task instructions.

        Returns:
            Pooled semantic conditioning vector, shape (B, embed_dim).
        """
        dev = prefix_tokens.device
        if self.use_hf and self.hf_model is not None and self.hf_tokenizer is not None:
            enc = self.hf_tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=24,
                return_tensors="pt",
            ).to(dev)
            txt_emb = self.hf_model.get_input_embeddings()(enc["input_ids"])
            vis_proj = self.in_adapter(prefix_tokens)
            inputs_embeds = torch.cat([vis_proj, txt_emb], dim=1)
            out = self.hf_model.model(inputs_embeds=inputs_embeds)
            last_hidden = out.last_hidden_state[:, -1, :]
            return self.out_adapter(last_hidden)

        tok_ids = self._hash_prompts(prompts, max_len=16, device=dev)
        txt_tokens = self.token_embed(tok_ids)
        seq = torch.cat([prefix_tokens, txt_tokens], dim=1)
        hidden = self.final_norm(self.layers(seq))
        return hidden[:, -1, :]


class ProprioceptiveHeftEncoder(nn.Module):
    """Temporal encoder over 5-step (100 ms) pre-swing lift proprioception (q, dq, tau)."""

    def __init__(self, heft_steps: int = 5, out_dim: int = 256) -> None:
        """Initialize 1D temporal convolution and residual MLP over (q, dq, tau) history.

        Args:
            heft_steps: Number of 50 Hz pre-swing proprioceptive samples (default 5).
            out_dim: Output embedding dimension.
        """
        super().__init__()
        self.heft_steps = int(heft_steps)
        self.conv = nn.Sequential(
            nn.Conv1d(21, 128, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(128, out_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, q_hist: Tensor, dq_hist: Tensor, tau_hist: Tensor) -> Tensor:
        """Encode 100 ms lift micro-history into physical inertia/mass embedding h_grasp.

        Args:
            q_hist: Joint angle history in radians, shape (B, 5, 7).
            dq_hist: Joint velocity history in rad/s, shape (B, 5, 7).
            tau_hist: Joint torque history in N*m, shape (B, 5, 7).

        Returns:
            Grasp heft feature vector h_grasp, shape (B, out_dim).
        """
        tau_scaled = tau_hist / 50.0
        feats = torch.cat([q_hist, dq_hist, tau_scaled], dim=-1).transpose(1, 2)
        temporal = self.conv(feats).mean(dim=-1)
        return self.proj(temporal)


class VLAGroundingModule(nn.Module):
    """Pre-swing VLA module outputting 6D spatial target pose and 8D physical context."""

    def __init__(
        self,
        embed_dim: int = 256,
        language_layers: int = 16,
        goal_dim: int = 6,
        context_dim: int = 8,
        heft_steps: int = 5,
        use_heft_history: bool = True,
        load_pretrained: bool = False,
    ) -> None:
        """Construct visual stem, 16-layer language backbone, heft encoder, and dual heads.

        Args:
            embed_dim: Backbone feature dimension.
            language_layers: Number of causal transformer layers (default 16).
            goal_dim: Spatial target output dimension (default 6: xyz + unit normal).
            context_dim: Physical context output dimension (default 8).
            heft_steps: Number of pre-swing lift steps (default 5).
            use_heft_history: If False, zero out proprioceptive heft input for ablations.
            load_pretrained: Whether to load HuggingFace SmolLM2 pretrained weights.
        """
        super().__init__()
        self.goal_dim = int(goal_dim)
        self.context_dim = int(context_dim)
        self.use_heft_history = bool(use_heft_history)

        self.vision_stem = FastViTSpatialStem(embed_dim=embed_dim)
        self.lang_backbone = SmolLanguageBackbone(
            embed_dim=embed_dim,
            num_layers=language_layers,
            load_pretrained=load_pretrained,
        )
        self.heft_encoder = ProprioceptiveHeftEncoder(heft_steps=heft_steps, out_dim=embed_dim)

        self.goal_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.goal_dim),
        )
        self.context_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.context_dim),
        )

    def forward(
        self,
        rgb_workspace: Tensor,
        rgb_wrist: Tensor,
        prompts: list[str],
        q_hist: Tensor,
        dq_hist: Tensor,
        tau_hist: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Infer episode-level spatial goal g_hat and physical context xi_hat once at t=0.

        Args:
            rgb_workspace: Workspace RGB image in [0, 1], shape (B, 3, H, W).
            rgb_wrist: Wrist RGB image in [0, 1], shape (B, 3, H, W).
            prompts: List of B natural-language instructions.
            q_hist: Pre-swing joint positions in radians, shape (B, 5, 7).
            dq_hist: Pre-swing joint velocities in rad/s, shape (B, 5, 7).
            tau_hist: Pre-swing joint torques in N*m, shape (B, 5, 7).

        Returns:
            Tuple of:
                goal_pred: Predicted target pose, shape (B, goal_dim) in meters & unit normal.
                context_pred: Predicted physical context vector xi_hat, shape (B, context_dim).
        """
        vis_tokens, z_obj = self.vision_stem(rgb_workspace, rgb_wrist)
        sem_latent = self.lang_backbone(vis_tokens, prompts)

        raw_goal = self.goal_head(sem_latent)
        if self.goal_dim >= 6:
            xyz = raw_goal[:, :3]
            norm_vec = raw_goal[:, 3:6]
            unit_norm = norm_vec * torch.rsqrt(
                torch.sum(norm_vec * norm_vec, dim=-1, keepdim=True) + 1e-8
            )
            goal_pred = torch.cat([xyz, unit_norm, raw_goal[:, 6:]], dim=-1)
        else:
            goal_pred = raw_goal

        if self.use_heft_history:
            h_grasp = self.heft_encoder(q_hist, dq_hist, tau_hist)
        else:
            h_grasp = torch.zeros_like(z_obj)

        context_pred = self.context_head(torch.cat([z_obj, h_grasp], dim=-1))
        return goal_pred, context_pred

    def compute_grounding_loss(
        self,
        rgb_workspace: Tensor,
        rgb_wrist: Tensor,
        prompts: list[str],
        q_hist: Tensor,
        dq_hist: Tensor,
        tau_hist: Tensor,
        target_goal_gt: Tensor,
        context_gt: Tensor,
        frozen_world_model: DifferentiableWorldModel | None = None,
        wm_states: Tensor | None = None,
        wm_actions: Tensor | None = None,
        wm_next_states: Tensor | None = None,
        wm_grad_weight: float = 0.25,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute supervised grounding MSE plus optional frozen world-model consistency loss.

        Args:
            rgb_workspace: Workspace RGB batch, shape (B, 3, H, W).
            rgb_wrist: Wrist RGB batch, shape (B, 3, H, W).
            prompts: Batch of B text prompts.
            q_hist: Pre-swing joint positions, shape (B, 5, 7).
            dq_hist: Pre-swing joint velocities, shape (B, 5, 7).
            tau_hist: Pre-swing joint torques, shape (B, 5, 7).
            target_goal_gt: Ground-truth target pose, shape (B, goal_dim).
            context_gt: Ground-truth physical context vector, shape (B, context_dim).
            frozen_world_model: Optional frozen DifferentiableWorldModel for physics fine-tuning.
            wm_states: Optional trajectory window states, shape (B, K, 29).
            wm_actions: Optional trajectory window actions, shape (B, K, 8).
            wm_next_states: Optional ground-truth next states, shape (B, K, 29).
            wm_grad_weight: Weight applied to end-to-end world-model transition loss.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        goal_pred, ctx_pred = self.forward(
            rgb_workspace, rgb_wrist, prompts, q_hist, dq_hist, tau_hist
        )
        goal_mse = F.mse_loss(goal_pred, target_goal_gt)
        ctx_mse = F.mse_loss(ctx_pred, context_gt)
        total_loss = goal_mse + ctx_mse

        wm_ft_loss = torch.zeros((), device=goal_pred.device, dtype=goal_pred.dtype)
        if (
            frozen_world_model is not None
            and wm_states is not None
            and wm_actions is not None
            and wm_next_states is not None
        ):
            k_steps = wm_actions.shape[1]
            ctx_seq = ctx_pred.unsqueeze(1).expand(ctx_pred.shape[0], k_steps, ctx_pred.shape[-1])
            wm_loss, _, _ = frozen_world_model.compute_multistep_loss(
                states=wm_states,
                actions=wm_actions,
                next_states=wm_next_states,
                contexts=ctx_seq,
            )
            wm_ft_loss = wm_loss
            total_loss = total_loss + wm_grad_weight * wm_ft_loss

        return total_loss, {
            "goal_mse": goal_mse.detach(),
            "context_mse": ctx_mse.detach(),
            "wm_finetune_loss": wm_ft_loss.detach(),
        }
