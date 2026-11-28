from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from dobot_nexus.core.config import load_config
from dobot_nexus.core.contracts import ObservationBatch, RTCGuidanceOptions, SamplingOptions
from dobot_nexus.models.pi05.configuration_pi05 import Pi05Config
from dobot_nexus.models.pi05.data import Pi05Pipeline
from dobot_nexus.models.pi05.modeling_pi05 import Pi05Model
from dobot_nexus.models.pi05.torch_core import gemma
from dobot_nexus.models.pi05.torch_core import model as core_model_mod
from dobot_nexus.models.pi05.torch_core import pi0 as core_pi0
from dobot_nexus.models.pi05.torch_core.pi0_config import Pi0Config as CorePi0Config

ROOT = Path(__file__).resolve().parents[3]


def _write_stats(directory: Path, dim: int = 4) -> Path:
    stats_path = directory / "norm_stats.json"
    stats_path.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {
                        "mean": [0.5] * dim,
                        "std": [2.0] * dim,
                        "q01": [-1.5] * dim,
                        "q99": [2.5] * dim,
                    },
                    "actions": {
                        "mean": [-0.25] * dim,
                        "std": [1.5] * dim,
                        "q01": [-2.0] * dim,
                        "q99": [3.0] * dim,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return stats_path


def _dummy_core() -> core_pi0.Pi0:
    cfg = CorePi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=8,
        action_horizon=6,
        max_token_len=16,
        dtype="float32",
    )
    core = core_pi0.Pi0.__new__(core_pi0.Pi0)
    core_model_mod.BaseModel.__init__(core, 8, 6, 16)
    core.pi05 = True
    core.pcd = False
    core.embed_dtype = torch.float32
    core._config = cfg
    core.memory_encoder = None
    core.preserve_projection_inputs = False
    p_cfg = gemma.get_config("dummy")
    a_cfg = gemma.get_config("dummy")
    core.llm = gemma.Module(
        configs=[p_cfg, a_cfg],
        embed_dtype="float32",
        adarms=[False, True],
        use_gradient_checkpointing=False,
    )
    core.img = torch.nn.Module()
    core.img.encoder = torch.nn.Module()
    core.img.forward = lambda img: (
        torch.zeros((img.shape[0], 4, p_cfg.width), device=img.device, dtype=img.dtype),
        None,
    )
    core.action_dim = 8
    core.action_in_proj = torch.nn.Linear(8, a_cfg.width)
    core.time_mlp_in = torch.nn.Linear(a_cfg.width, a_cfg.width)
    core.time_mlp_out = torch.nn.Linear(a_cfg.width, a_cfg.width)
    core.action_out_proj = torch.nn.Linear(a_cfg.width, 8)
    core._init_weights()
    return core


class Pi05RTCTest(unittest.TestCase):
    def test_pipeline_encode_decode_round_trip_for_absolute_and_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stats = _write_stats(Path(tmp), dim=4)
            for norm in ("zscore", "quantile"):
                for transform_type, mask in (
                    ("absolute", None),
                    ("delta", [True, True, False, True]),
                ):
                    overrides = [
                        "model.artifact=null",
                        "model.checkpoint=unused",
                        "model.state_dim=4",
                        "model.action_dim=4",
                        "model.model_action_dim=8",
                        "model.action_horizon=6",
                        "data.field_mapping.images.base=observation.images.top_camera",
                        "data.field_mapping.images.left_wrist=observation.images.left_camera",
                        "data.field_mapping.images.right_wrist=observation.images.right_camera",
                        f"data.norm_stats_path={stats}",
                        f"data.normalization={norm}",
                        f"data.transforms.action.type={transform_type}",
                    ]
                    if mask is not None:
                        overrides.append(f"data.transforms.action.delta_mask={mask}")
                    cfg = load_config(
                        ROOT / "examples/configs/infer/pi05.yaml",
                        overrides,
                        expected_task="infer",
                    )
                    pi05_cfg = Pi05Config.from_config(cfg, mode="infer")
                    pipeline = Pi05Pipeline(cfg, pi05_cfg)

                    rng = np.random.default_rng(7)
                    raw_state = rng.normal(size=(2, 4)).astype(np.float32)
                    prefix_actions = rng.normal(size=(2, 6, 4)).astype(np.float32)
                    encoded = pipeline.encode_actions(prefix_actions, raw_state)
                    self.assertEqual(encoded.shape, (2, 6, 8))
                    np.testing.assert_allclose(encoded[:, :, 4:], 0.0)
                    decoded = pipeline.decode_actions(encoded, raw_state)
                    np.testing.assert_allclose(decoded, prefix_actions, rtol=1e-5, atol=1e-5)

            # Regression for Findings #4 & #5: per-timestep [H, A] stats with short prefix L=2
            # and oversized prefix L=200 (> H=6) with shared [1, L, A] input.
            step_stats_path = Path(tmp) / "step_norm_stats.json"
            means = [[float(h + d * 0.1) for d in range(4)] for h in range(6)]
            stds = [[float(1.0 + 0.2 * h) for _ in range(4)] for h in range(6)]
            step_stats_path.write_text(
                json.dumps(
                    {
                        "norm_stats": {
                            "state": {"mean": [0.0] * 4, "std": [1.0] * 4},
                            "actions": {"mean": means, "std": stds},
                        }
                    }
                ),
                encoding="utf-8",
            )
            step_cfg = load_config(
                ROOT / "examples/configs/infer/pi05.yaml",
                [
                    "model.artifact=null",
                    "model.checkpoint=unused",
                    "model.state_dim=4",
                    "model.action_dim=4",
                    "model.model_action_dim=8",
                    "model.action_horizon=6",
                    "data.field_mapping.images.base=observation.images.top_camera",
                    "data.field_mapping.images.left_wrist=observation.images.left_camera",
                    "data.field_mapping.images.right_wrist=observation.images.right_camera",
                    f"data.norm_stats_path={step_stats_path}",
                    "data.normalization=zscore",
                ],
                expected_task="infer",
            )
            step_pipe = Pi05Pipeline(step_cfg, Pi05Config.from_config(step_cfg, mode="infer"))
            short_prefix = np.array(
                [[[1.5, -0.5, 2.0, 0.25], [3.0, 1.0, -1.0, 0.5]]], dtype=np.float32
            )
            zero_state = np.zeros((1, 4), dtype=np.float32)
            enc_short = step_pipe.encode_actions(short_prefix, zero_state)
            self.assertEqual(enc_short.shape, (1, 2, 8))
            padded_for_decode = np.zeros((1, 6, 8), dtype=np.float32)
            padded_for_decode[:, :2, :] = enc_short
            dec_short = step_pipe.decode_actions(padded_for_decode, zero_state)
            np.testing.assert_allclose(dec_short[:, :2, :], short_prefix, rtol=1e-5, atol=1e-5)

            oversized = np.ones((1, 200, 4), dtype=np.float32)
            enc_over = step_pipe.encode_actions(oversized, np.zeros((3, 4), dtype=np.float32))
            self.assertEqual(enc_over.shape, (3, 6, 8))

    def test_torch_core_tokenwise_timesteps_loss_and_sampling_modes(self) -> None:
        torch.manual_seed(42)
        core = _dummy_core()
        obs = core_model_mod.Observation(
            images={
                k: torch.zeros((2, 224, 224, 3), dtype=torch.float32)
                for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            },
            image_masks={
                k: torch.ones((2,), dtype=torch.bool)
                for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            },
            state=torch.zeros((2, 8), dtype=torch.float32),
            tokenized_prompt=torch.ones((2, 16), dtype=torch.long),
            tokenized_prompt_mask=torch.ones((2, 16), dtype=torch.bool),
        )
        actions = torch.randn((2, 6, 8), dtype=torch.float32)
        noise = torch.randn_like(actions)
        time = torch.tensor([0.4, 0.8], dtype=torch.float32)

        # Delay=0 with rtc_delays must match baseline compute_loss exactly.
        rng1 = torch.Generator().manual_seed(99)
        rng2 = torch.Generator().manual_seed(99)
        loss_base = core.compute_loss(obs, actions, train=False, rng=rng1, noise=noise, time=time)
        loss_zero_d = core.compute_loss(
            obs,
            actions,
            train=False,
            rng=rng2,
            noise=noise,
            time=time,
            rtc_delays=torch.zeros((2,), dtype=torch.long),
        )
        torch.testing.assert_close(loss_base, loss_zero_d)

        # Non-zero delays produce finite tokenwise loss and backpropagate cleanly.
        loss_rtc = core.compute_loss(
            obs,
            actions,
            train=False,
            rng=torch.Generator().manual_seed(99),
            noise=noise,
            time=time,
            rtc_delays=torch.tensor([2, 4], dtype=torch.long),
        )
        self.assertEqual(tuple(loss_rtc.shape), (2, 6))
        self.assertTrue(bool(torch.isfinite(loss_rtc).all()))
        loss_rtc[:, 4:].mean().backward()

        # Prefix-mode sampling pins [:inference_delay] exactly to prefix_actions.
        core.eval()
        core.requires_grad_(False)
        prefix = torch.full((2, 6, 8), 1.75, dtype=torch.float32)
        sampled_prefix = core.sample_actions(
            obs,
            num_steps=4,
            noise=noise,
            prefix_actions=prefix,
            inference_delay=3,
        )
        torch.testing.assert_close(sampled_prefix[:, :3, :], prefix[:, :3, :])
        self.assertFalse(torch.allclose(sampled_prefix[:, 3:, :], prefix[:, 3:, :]))

    def test_pi05_model_rtc_training_step_and_guided_plus_prefix_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stats = _write_stats(Path(tmp), dim=4)
            fake_core = _dummy_core()
            ckpt_path = Path(tmp) / "full_weights.pt"
            torch.save(fake_core.state_dict(), ckpt_path)

            train_cfg = load_config(
                ROOT / "examples/configs/train/pi05_rtc.yaml",
                [
                    f"model.checkpoint={ckpt_path}",
                    "model.precision=fp32",
                    "runtime.precision=fp32",
                    "model.state_dim=4",
                    "model.action_dim=4",
                    "model.model_action_dim=8",
                    "model.action_horizon=6",
                    "model.max_token_len=16",
                    "model.rtc.max_delay=3",
                    "model.rtc.zero_delay_prob=0.0",
                    f"data.norm_stats_path={stats}",
                    "train.gradient_checkpointing=false",
                ],
                expected_task="train",
            )
            with mock.patch.object(
                CorePi0Config, "create", side_effect=lambda *a, **kw: _dummy_core()
            ):
                train_model = Pi05Model.from_config(train_cfg, mode="train")
            self.assertEqual(train_model.rtc_modes, ("prefix", "guided", "blend"))
            self.assertIn("rtc", train_model.artifact_metadata())

            raw_batch = {
                "image": {
                    k: torch.zeros((2, 224, 224, 3), dtype=torch.uint8)
                    for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                },
                "image_mask": {
                    k: torch.ones((2,), dtype=torch.bool)
                    for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                },
                "state": torch.zeros((2, 8), dtype=torch.float32),
                "tokenized_prompt": torch.ones((2, 16), dtype=torch.long),
                "tokenized_prompt_mask": torch.ones((2, 16), dtype=torch.bool),
                "actions": torch.randn((2, 6, 8), dtype=torch.float32),
            }
            encoded_batch = train_model.adapter.encode_train_batch(raw_batch, torch.device("cpu"))
            out = train_model.training_step(encoded_batch)
            self.assertTrue(bool(torch.isfinite(out.loss)))
            self.assertIn("rtc_delay_mean", out.metrics)
            optimizer = torch.optim.AdamW(train_model.parameters(), lr=1e-4)
            optimizer.zero_grad()
            out.loss.backward()
            optimizer.step()

            # Inference model tests both 'prefix' and 'guided' modes end-to-end.
            infer_cfg = load_config(
                ROOT / "examples/configs/infer/pi05_rtc.yaml",
                [
                    "model.artifact=null",
                    f"model.checkpoint={ckpt_path}",
                    "model.precision=fp32",
                    "model.inference_parameter_precision=fp32",
                    "model.state_dim=4",
                    "model.action_dim=4",
                    "model.model_action_dim=8",
                    "model.action_horizon=6",
                    "model.max_token_len=16",
                    "data.field_mapping.images.base=observation.images.top_camera",
                    "data.field_mapping.images.left_wrist=observation.images.left_camera",
                    "data.field_mapping.images.right_wrist=observation.images.right_camera",
                    f"data.norm_stats_path={stats}",
                    "runtime.compile=false",
                    "runtime.cuda_graph=false",
                ],
                expected_task="infer",
            )
            with mock.patch.object(
                CorePi0Config, "create", side_effect=lambda *a, **kw: _dummy_core()
            ):
                infer_model = Pi05Model.from_config(infer_cfg, mode="infer")
            infer_model.eval()
            infer_model.requires_grad_(False)

            obs = ObservationBatch.from_value(
                {
                    "images": {
                        name: np.zeros((224, 224, 3), dtype=np.uint8)
                        for name in ("base", "left_wrist", "right_wrist")
                    },
                    "state": np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32),
                    "prompt": "grasp cube",
                }
            )
            target_prefix = np.full((1, 4, 4), 1.25, dtype=np.float32)

            res_prefix = infer_model.predict_action_chunk(
                obs,
                SamplingOptions(
                    seed=7,
                    num_steps=3,
                    rtc=RTCGuidanceOptions(
                        mode="prefix", prefix_actions=target_prefix, inference_delay=2
                    ),
                ),
            )
            self.assertEqual(res_prefix.actions.shape, (1, 6, 4))
            self.assertEqual(res_prefix.aux["rtc"]["mode"], "prefix")
            np.testing.assert_allclose(
                res_prefix.actions[:, :2, :], target_prefix[:, :2, :], rtol=1e-5, atol=1e-5
            )

            res_guided = infer_model.predict_action_chunk(
                obs,
                SamplingOptions(
                    seed=7,
                    num_steps=3,
                    rtc=RTCGuidanceOptions(
                        mode="guided",
                        prefix_actions=target_prefix,
                        inference_delay=2,
                        execution_horizon=4,
                    ),
                ),
            )
            self.assertEqual(res_guided.actions.shape, (1, 6, 4))
            self.assertEqual(res_guided.aux["rtc"]["mode"], "guided")
            self.assertTrue(np.isfinite(res_guided.actions).all())

            # Regression for Finding #6: guided mode works inside caller's torch.inference_mode()!
            with torch.inference_mode():
                res_guided_inf = infer_model.predict_action_chunk(
                    obs,
                    SamplingOptions(
                        seed=7,
                        num_steps=3,
                        rtc=RTCGuidanceOptions(
                            mode="guided",
                            prefix_actions=target_prefix,
                            inference_delay=2,
                            execution_horizon=4,
                        ),
                    ),
                )
            np.testing.assert_allclose(res_guided_inf.actions, res_guided.actions, atol=1e-5)

            # Regression for Finding #14: TorchPi05Engine dynamic-delay rtc_prefix_mask matches
            # direct core.sample_actions across varying delays without keying on eff_delay.
            from dobot_nexus.models.pi05.openpi_torch import TorchPi05Engine
            from dobot_nexus.models.pi05.openpi_torch.conditioning import prepare_rtc_modulations

            engine = TorchPi05Engine(infer_model.core_model, compile=False, cuda_graph=False)
            enc_obs = infer_model.adapter.move_encoded(
                infer_model.adapter.encode_observation(obs), torch.device("cpu")
            )
            pref_t, _ = infer_model.adapter.encode_prefix_actions(
                target_prefix, enc_obs.raw_state, torch.device("cpu")
            )
            fixed_noise = torch.randn((1, 6, 8), dtype=torch.float32)
            rtc_mods = prepare_rtc_modulations(
                infer_model.core_model, enc_obs.observation, fixed_noise, 3, rtc_clean_time=0.0
            )
            for delay_val in (1, 2, 4):
                direct = engine.sample_actions(
                    enc_obs.observation,
                    num_steps=3,
                    noise=fixed_noise,
                    prefix_actions=pref_t,
                    inference_delay=delay_val,
                )
                mask_t = (torch.arange(6)[None, :] < delay_val).contiguous()
                via_mask = engine._sample(
                    (
                        enc_obs.observation,
                        fixed_noise,
                        {"prefix_actions": pref_t, "rtc_prefix_mask": mask_t},
                    ),
                    3,
                    modulations=rtc_mods,
                    rtc_clean_time=0.0,
                )
                torch.testing.assert_close(direct, via_mask, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
