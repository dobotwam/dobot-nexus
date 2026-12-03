# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi0 model for PyTorch, aligned with JAX models/pi0.py.

Flow matching model for continuous action generation.
"""

from __future__ import annotations

import logging

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import gemma, model, pointnet, siglip
from .pi0_config import Pi0Config
from .utils import _str_to_dtype

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask: torch.Tensor, mask_ar: torch.Tensor) -> torch.Tensor:
    """Create attention mask from input mask and autoregressive mask.

    Tokens can attend to valid input tokens which have a cumulative mask_ar
    smaller or equal to theirs.

    Args:
        input_mask: bool[B, N] - true if token is valid
        mask_ar: bool[N] - true where next token starts a new autoregressive block
    """
    mask_ar = mask_ar.expand(input_mask.shape[0], -1)
    cumsum = torch.cumsum(mask_ar.int(), dim=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return torch.logical_and(attn_mask, valid_mask)


def posemb_sincos(
    pos: torch.Tensor,
    embedding_dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Sine-cosine positional embedding for scalar positions.

    Args:
        pos: (B,) float positions
        embedding_dim: output dimension (must be even)

    Returns:
        (B, embedding_dim) positional embedding
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = torch.linspace(
        0.0, 1.0, embedding_dim // 2, device=pos.device, dtype=torch.float32
    )
    period = min_period * (max_period / min_period) ** fraction
    inv_period = 1.0 / period * 2 * torch.pi
    sinusoid_input = (
        torch.einsum("i,j->ij", pos.float(), inv_period)
        if pos.dim() == 1
        else torch.einsum("...i,j->...ij", pos.float(), inv_period)
    )
    # Match JAX which keeps posemb in float32. However, PT Linear does not support
    # mixed float32/bf16 matmul, so cast back to the model's embed_dtype.
    # The caller should upcast to float32 if needed for high-precision ops.
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1).to(
        pos.dtype
    )


class Pi0(model.BaseModel):
    """Pi0 flow matching model for continuous action generation."""

    def __init__(self, config: Pi0Config):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.pcd = config.pcd
        self.embed_dtype = _str_to_dtype(config.dtype)
        self._config = config
        self.memory_encoder = None

        paligemma_config = gemma.get_config(config.paligemma_variant)
        action_expert_config = gemma.get_config(config.action_expert_variant)

        # Gemma LLM with dual experts
        # Expert 0 (PaliGemma) uses regular RMSNorm; Expert 1 (Action Expert) may use adaRMS
        adarms = [False, config.pi05]
        self.llm = gemma.Module(
            configs=[paligemma_config, action_expert_config],
            embed_dtype=config.dtype,
            adarms=adarms,
            use_gradient_checkpointing=False,
        )

        # SigLIP vision encoder
        self.img = siglip.SigLIPViT(
            variant="So400m/14",
            pool_type="none",
            num_classes=paligemma_config.width,
            use_gradient_checkpointing=False,
            dtype_mm=config.dtype,
        )

        action_expert_width = action_expert_config.width
        self.action_dim = config.action_dim

        # Action input projection
        self.action_in_proj = nn.Linear(config.action_dim, action_expert_width)

        if config.pi05:
            self.time_mlp_in = nn.Linear(action_expert_width, action_expert_width)
            self.time_mlp_out = nn.Linear(action_expert_width, action_expert_width)
        else:
            self.state_proj = nn.Linear(config.action_dim, action_expert_width)
            self.action_time_mlp_in = nn.Linear(
                2 * action_expert_width, action_expert_width
            )
            self.action_time_mlp_out = nn.Linear(
                action_expert_width, action_expert_width
            )

        # Action output projection
        self.action_out_proj = nn.Linear(action_expert_width, config.action_dim)

        # Optional PointNet
        if config.pcd:
            pointnet_config = pointnet.get_config(config.pointnet_variant)
            self.pointnet = pointnet.UncoloredPointNet(
                n_coordinates=pointnet_config.n_coordinates,
                output_dim=pointnet_config.output_dim,
                hidden_dim=pointnet_config.hidden_dim,
                hidden_depth=pointnet_config.hidden_depth,
            )

        self._init_weights()

    def _init_weights(self):
        """Initialize projection weights."""
        nn.init.normal_(self.action_in_proj.weight, std=0.02)
        nn.init.zeros_(self.action_in_proj.bias)
        nn.init.normal_(self.action_out_proj.weight, std=0.02)
        nn.init.zeros_(self.action_out_proj.bias)

        if self.pi05:
            nn.init.normal_(self.time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_in.bias)
            nn.init.normal_(self.time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_out.bias)
        else:
            nn.init.normal_(self.state_proj.weight, std=0.02)
            nn.init.zeros_(self.state_proj.bias)
            nn.init.normal_(self.action_time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_in.bias)
            nn.init.normal_(self.action_time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_out.bias)

    def embed_prefix(
        self, obs: model.Observation
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed the prefix (images + language + optional point cloud).

        Returns:
            tokens: (B, S, emb_dim) embedded tokens
            input_mask: (B, S) mask of valid tokens
            ar_mask: (S,) autoregressive mask (all False for prefix)
        """
        tokens = []
        input_mask = []
        ar_mask = []

        # Embed images through SigLIP
        for name in obs.images:
            image_tokens, _ = self.img(obs.images[name])  # (B, num_patches, width)
            tokens.append(image_tokens)

            # Image tokens use bidirectional attention
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]
                )
            )
            ar_mask += [False] * image_tokens.shape[1]

        # Add language tokens
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.llm.embed(obs.tokenized_prompt)
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]

        # Add point cloud tokens
        if self.pcd and obs.pcd_xyz is not None:
            # pcd_xyz: (B, 16, 2025, 3)
            # PointNet expects (B, num_points, 3)
            B = obs.pcd_xyz.shape[0]
            pcd_flat = obs.pcd_xyz.reshape(B, -1, 3)  # (B, 16*2025, 3)
            pcd_tokens = self.pointnet(pcd_flat)  # (B, 16, 2048)
            # Reshape to match expected dimensions
            if pcd_tokens.dim() == 2:
                pcd_tokens = pcd_tokens.unsqueeze(1)  # (B, 1, 2048)

            tokens.append(pcd_tokens)
            input_mask.append(
                torch.ones(
                    pcd_tokens.shape[:2], dtype=torch.bool, device=pcd_tokens.device
                )
            )
            ar_mask += [False] * pcd_tokens.shape[1]

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)
        ar_mask = torch.zeros(len(ar_mask), dtype=torch.bool, device=tokens.device)
        return tokens, input_mask, ar_mask

    def embed_suffix(
        self,
        obs: model.Observation,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        cached_state_token: torch.Tensor | None = None,
        cached_time_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Embed the suffix (state + noisy actions + time embedding).

        Args:
            obs: observation
            noisy_actions: (B, action_horizon, action_dim)
            timestep: (B,) float timestep values

        Returns:
            tokens: (B, S, emb_dim)
            input_mask: (B, S)
            ar_mask: (S,)
            adarms_cond: (B, emb_dim) or None
        """
        input_mask = []
        tokens = []

        B = noisy_actions.shape[0]

        # Cast to embed_dtype to ensure consistency between training and inference
        # (during training FSDP2 casts forward inputs, but inference may pass float32).
        noisy_actions = noisy_actions.to(self.embed_dtype)

        if not self.pi05:
            # Add a single state token
            # Eval transforms keep state in fp32 after normalization, while
            # the model is commonly loaded directly in bf16. Match the state
            # projection input to its compute dtype just like actions/time.
            state_token = cached_state_token
            if state_token is None:
                state_token = self.state_proj(obs.state.to(self.embed_dtype))[:, None, :]
            tokens.append(state_token)
            input_mask.append(
                torch.ones(B, 1, dtype=torch.bool, device=state_token.device)
            )

        # Embed actions
        action_tokens = self.action_in_proj(noisy_actions)

        # Time embedding
        time_emb = cached_time_tokens
        if time_emb is None:
            time_emb = posemb_sincos(
                timestep.to(self.embed_dtype), self.action_in_proj.out_features
            )

        if self.pi05:
            # Time MLP for adaRMS conditioning
            time_emb = self.time_mlp_in(time_emb)
            time_emb = F.silu(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = F.silu(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # Mix timestep + action through MLP
            time_tokens = (
                einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
                if time_emb.dim() == 2
                else time_emb
            )
            action_time_tokens = torch.cat([action_tokens, time_tokens], dim=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = F.silu(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None

        tokens.append(action_expert_tokens)
        input_mask.append(
            torch.ones(
                action_expert_tokens.shape[:2],
                dtype=torch.bool,
                device=action_expert_tokens.device,
            )
        )

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)

        # Build ar_mask with correct length matching input_mask.shape[1]
        ar_mask = torch.zeros(
            input_mask.shape[1], dtype=torch.bool, device=tokens.device
        )
        if not self.pi05:
            ar_mask[:2] = True
        else:
            ar_mask[0] = True

        return tokens, input_mask, ar_mask, adarms_cond

    def _encode_memory(self, memory_inputs):
        if self.memory_encoder is None:
            if memory_inputs is not None:
                raise ValueError("Memory inputs require a configured memory encoder.")
            return {}
        if memory_inputs is None:
            raise ValueError("This Pi0 model requires explicit history inputs.")
        features, positions, mask = memory_inputs
        return {"memory_tokens": self.memory_encoder(features, positions), "memory_mask": mask}

    def compute_loss(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = False,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        memory_inputs=None,
        rtc_delays: torch.Tensor | None = None,
        rtc_clean_time: float = 0.0,
    ) -> torch.Tensor:
        """Compute flow matching loss.

        Returns:
            loss: (B, action_horizon) per-timestep MSE loss
        """
        B = actions.shape[0]
        device = actions.device

        # Preprocess first (requries float32 for image ops),
        # then cast to model dtype for FSDP2 mixed precision compatibility.
        observation = model.preprocess_observation(observation, train=train, rng=rng)

        embed_dtype = self.embed_dtype
        observation = model._observation_to_dtype(observation, embed_dtype)
        actions = actions.to(dtype=embed_dtype)
        dtype = actions.dtype

        # Sample noise and time (or use provided values for reproducibility)
        if noise is None:
            noise = torch.randn(
                actions.shape, device=device, dtype=dtype, generator=rng
            )
        else:
            noise = noise.to(dtype=dtype)
        if time is None:
            time = (
                torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
                .sample((B,))
                .to(device=device, dtype=dtype)
            )
            time = time * 0.999 + 0.001
        else:
            time = time.to(dtype=dtype)
        if rtc_delays is None:
            time_expanded = time[:, None, None]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
            time_for_suffix = time
        else:
            step_idx = torch.arange(self.action_horizon, device=device)[None, :]
            is_prefix = step_idx < rtc_delays.to(device=device, dtype=torch.long)[:, None]
            base_time = time[:, None].expand(B, self.action_horizon) if time.dim() == 1 else time
            time_expanded = base_time.unsqueeze(-1)
            x_t_noisy = time_expanded * noise + (1 - time_expanded) * actions
            x_t = torch.where(is_prefix.unsqueeze(-1), actions, x_t_noisy)
            time_for_suffix = torch.where(
                is_prefix, torch.full_like(base_time, float(rtc_clean_time)), base_time
            )
        u_t = noise - actions

        # One forward pass for prefix + suffix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, time_for_suffix
        )

        input_mask = torch.cat([prefix_mask, suffix_mask], dim=1)
        ar_mask = torch.cat([prefix_ar_mask, suffix_ar_mask], dim=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = torch.cumsum(input_mask.int(), dim=1) - 1

        prefix_out, suffix_out = self.llm(
            [prefix_tokens, suffix_tokens],
            positions=positions,
            mask=attn_mask,
            adarms_cond=[None, adarms_cond],
            **self._encode_memory(memory_inputs),
        )[0]

        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return torch.mean(torch.square(v_t - u_t), dim=-1)

    def build_prefix_cache(
        self, observation: model.Observation
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """Embed prefix tokens and run one LLM pass to build the KV cache.

        The caller is responsible for preprocessing the observation (image
        resize/pad, mask defaults) — this method only consumes the prepared
        observation so it can be shared between the eval Euler sampler and the
        RL train-time forward where the observation has already been built.

        Returns:
            prefix_out:  (B, prefix_len, paligemma_width) paligemma-side hidden states.
            prefix_mask: (B, prefix_len) bool mask of valid prefix positions.
            kv_cache:    per-layer KV cache to feed into subsequent suffix passes.
        """
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = torch.cumsum(prefix_mask.int(), dim=1) - 1
        outputs, kv_cache = self.llm(
            [prefix_tokens, None],
            positions=positions,
            mask=prefix_attn_mask,
        )
        return outputs[0], prefix_mask, kv_cache

    def run_suffix(
        self,
        observation: model.Observation,
        x_t: torch.Tensor,
        t_tensor: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
        cached_state_token=None, cached_time_tokens=None,
        cached_attn_mask=None, cached_positions=None,
        **memory_kwargs,
    ) -> torch.Tensor:
        """One suffix forward pass (action expert) given the prefix KV cache.

        Returns the action-expert hidden states sliced to the last
        ``action_horizon`` positions: (B, action_horizon, action_expert_width).
        """
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, t_tensor, cached_state_token, cached_time_tokens
        )
        if cached_attn_mask is None:
            prefix_part = prefix_mask[:, None, :].expand(-1, suffix_tokens.shape[1], -1)
            suffix_part = make_attn_mask(suffix_mask, suffix_ar_mask)
            cached_attn_mask = torch.cat([prefix_part, suffix_part], -1)
        if cached_positions is None:
            cached_positions = prefix_mask.sum(-1)[:, None] + suffix_mask.int().cumsum(-1) - 1
        outputs, _ = self.llm(
            [None, suffix_tokens],
            positions=cached_positions,
            mask=cached_attn_mask,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
            **memory_kwargs,
        )
        return outputs[1][:, -self.action_horizon :]

    def velocity_from_suffix(self, suffix_out_act: torch.Tensor) -> torch.Tensor:
        """Project action-expert hidden states to a velocity prediction v_t."""
        return self.action_out_proj(suffix_out_act)

    def sample_actions(
        self,
        observation: model.Observation,
        *,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
        memory_inputs=None,
        prefix_actions: torch.Tensor | None = None,
        inference_delay: int = 0,
        rtc_clean_time: float = 0.0,
        rtc_prefix_mask: torch.Tensor | None = None,
        rtc_guided_target: torch.Tensor | None = None,
        rtc_guided_weights: torch.Tensor | None = None,
        rtc_guided_betas: torch.Tensor | None = None,
        _prefix_fn=None,
        _suffix_fn=None,
        _step_fn=None,
        _cache_memory: bool = False,
    ) -> torch.Tensor:
        """Sample actions using Euler ODE solver.

        Args:
            observation: input observation
            num_steps: number of ODE solver steps
            noise: optional initial noise of shape (B, action_horizon, action_dim)
            rng: random generator

        Returns:
            actions: (B, action_horizon, action_dim)
        """
        if _cache_memory and self.training:
            raise RuntimeError("Memory KV caching requires eval mode.")
        observation = model.preprocess_observation(observation, train=False)
        memory_kwargs = self._encode_memory(memory_inputs)
        if _cache_memory and memory_kwargs:
            memory_kwargs["memory_kv"] = tuple(
                layer.memory_modulation.attention.prepare_memory(memory_kwargs["memory_tokens"])
                for layer in self.llm.layers
            )

        dt = -1.0 / num_steps
        B = observation.state.shape[0]
        device = observation.state.device

        if noise is None:
            noise = torch.randn(
                B, self.action_horizon, self.action_dim, device=device, generator=rng
            )

        prefix_fn = self.build_prefix_cache if _prefix_fn is None else _prefix_fn
        suffix_fn = self.run_suffix if _suffix_fn is None else _suffix_fn
        _, prefix_mask, kv_cache = prefix_fn(observation)
        if prefix_mask is not None:
            length = self.action_horizon + int(not self.pi05)
            ar = torch.arange(length, device=device) < (1 if self.pi05 else 2)
            valid = torch.ones(B, length, device=device, dtype=torch.bool)
            memory_kwargs.update(
                cached_attn_mask=torch.cat([prefix_mask[:, None, :].expand(-1, length, -1),
                                            make_attn_mask(valid, ar)], -1),
                cached_positions=prefix_mask.sum(-1)[:, None] + torch.arange(length, device=device),
            )
            if not self.pi05:
                memory_kwargs["cached_state_token"] = self.state_proj(
                    observation.state.to(self.embed_dtype))[:, None, :]

        if rtc_guided_target is not None:
            from dobot_nexus.modules.rtc.guidance import guided_vjp_velocity

            kv_cache = tuple((k.detach(), v.detach()) for k, v in kv_cache)
            betas = iter(rtc_guided_betas.unbind())

            def _step_fn(x_t, time, denoiser_fn):
                return guided_vjp_velocity(
                    x_t, time=time, denoiser_fn=denoiser_fn, target=rtc_guided_target,
                    weights=rtc_guided_weights, beta=next(betas),
                )

        use_mask_tensor = (
            rtc_prefix_mask is not None and prefix_actions is not None and _step_fn is None
        )

        eff_delay = (
            min(max(int(inference_delay), 0), int(prefix_actions.shape[1]), self.action_horizon)
            if prefix_actions is not None and _step_fn is None and not use_mask_tensor
            else 0
        )
        if use_mask_tensor:
            prefix = prefix_actions[:, :self.action_horizon].to(noise)
            if prefix.shape[1] < self.action_horizon:
                prefix = F.pad(prefix, (0, 0, 0, self.action_horizon - prefix.shape[1]))
            mask = rtc_prefix_mask.unsqueeze(-1)
            x_t = torch.where(mask, prefix, noise)
        elif eff_delay > 0:
            prefix_slice = prefix_actions[:, :eff_delay].to(device=device, dtype=noise.dtype)
            x_t = torch.cat([prefix_slice, noise[:, eff_delay:]], dim=1)
        else:
            prefix_slice = None
            x_t = noise
        t = 1.0

        # Euler integration
        while t >= -dt / 2:
            if use_mask_tensor:
                t_tensor = torch.where(rtc_prefix_mask, float(rtc_clean_time),
                                       torch.full((B, self.action_horizon), t, device=device,
                                                  dtype=torch.float32))
            elif eff_delay > 0:
                t_tensor = torch.full(
                    (B, self.action_horizon), t, device=device, dtype=torch.float32
                )
                t_tensor[:, :eff_delay] = float(rtc_clean_time)
            else:
                t_tensor = torch.full((B,), t, device=device, dtype=torch.float32)

            if _step_fn is not None:
                def _denoise(x_in, _t=t_tensor):
                    out_act = suffix_fn(
                        observation, x_in, _t, kv_cache, prefix_mask, **memory_kwargs
                    )
                    return self.velocity_from_suffix(out_act)

                step_time = t_tensor[0] if rtc_guided_target is not None else t
                v_t = _step_fn(x_t, step_time, _denoise)
            else:
                suffix_out_act = suffix_fn(
                    observation, x_t, t_tensor, kv_cache, prefix_mask, **memory_kwargs
                )
                v_t = self.velocity_from_suffix(suffix_out_act)

            x_next = x_t + dt * v_t
            if use_mask_tensor:
                x_t = torch.where(mask, prefix.to(x_next.dtype), x_next)
            elif eff_delay > 0 and prefix_slice is not None:
                x_t = torch.cat(
                    [prefix_slice.to(dtype=x_next.dtype), x_next[:, eff_delay:]], dim=1
                )
            else:
                x_t = x_next.detach() if rtc_guided_target is not None else x_next
            t = t + dt

        return x_t

    def forward(
        self,
        observation: model.Observation,
        actions: torch.Tensor,
        *,
        train: bool = True,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        memory_inputs=None,
    ) -> torch.Tensor:
        """Default forward computes loss."""
        return self.compute_loss(
            observation, actions, train=train, rng=rng, noise=noise, time=time,
            memory_inputs=memory_inputs,
        )

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict | None = None
    ):
        """Enable gradient checkpointing for memory efficiency.

        Args:
            gradient_checkpointing_kwargs: Optional kwargs forwarded to the activation
                checkpoint. Currently honors ``use_reentrant`` (default ``False``), so
                the FSDP ``gradient_checkpointing_use_reentrant`` setting is respected.
        """
        kwargs = gradient_checkpointing_kwargs or {}
        use_reentrant = kwargs.get("use_reentrant", False)
        self.llm.gradient_checkpointing = True
        self.llm.gradient_checkpointing_use_reentrant = use_reentrant
        self.img.encoder.gradient_checkpointing = True
        self.img.encoder.gradient_checkpointing_use_reentrant = use_reentrant

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing (used by the eval / no-recompute path)."""
        self.llm.gradient_checkpointing = False
        self.img.encoder.gradient_checkpointing = False
