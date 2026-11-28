from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dobot_nexus.core.config import load_config
from dobot_nexus.core.contracts import ObservationBatch, RTCGuidanceOptions, SamplingOptions
from dobot_nexus.models.pi0.configuration_pi0 import Pi0Config
from dobot_nexus.models.pi0.data.pipeline import Pi0Pipeline
from dobot_nexus.models.pi0.modeling_pi0 import Pi0Model
from tests.models.pi0.fixtures import ROOT, small_backbone


def _write_stats(directory: Path, dim: int = 4) -> Path:
    stats_path = directory / "norm_stats.json"
    stats_path.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {"mean": [0.2] * dim, "std": [1.5] * dim},
                    "actions": {"mean": [-0.1] * dim, "std": [0.8] * dim},
                }
            }
        ),
        encoding="utf-8",
    )
    return stats_path


class Pi0RTCTest(unittest.TestCase):
    def test_pi0_encode_decode_and_rtc_train_infer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, small_backbone(8) as source:
            stats = _write_stats(Path(tmp), dim=4)
            base = source.Pi0Config(
                pi05=False, dtype="float32", action_dim=32, action_horizon=6, max_token_len=16
            ).create()
            ckpt_path = Path(tmp) / "full_weights.pt"
            torch.save(base.state_dict(), ckpt_path)

            infer_cfg = load_config(
                ROOT / "examples/configs/infer/pi0_rtc.yaml",
                [
                    "model.artifact=null",
                    f"model.checkpoint={ckpt_path}",
                    "model.precision=fp32",
                    "model.inference_parameter_precision=fp32",
                    "model.state_dim=4",
                    "model.action_dim=4",
                    "model.action_horizon=6",
                    "model.max_token_len=16",
                    "data.field_mapping.images.base=observation.images.top_camera",
                    "data.field_mapping.images.left_wrist=observation.images.left_camera",
                    "data.field_mapping.images.right_wrist=observation.images.right_camera",
                    f"data.norm_stats_path={stats}",
                ],
                expected_task="infer",
            )
            pi0_cfg = Pi0Config.from_config(infer_cfg, mode="infer")
            pipeline = Pi0Pipeline(infer_cfg, pi0_cfg)
            state = np.array([[0.1, 0.2, -0.3, 0.4]], dtype=np.float32)
            actions = np.ones((1, 6, 4), dtype=np.float32) * 0.75
            encoded = pipeline.encode_actions(actions, state)
            np.testing.assert_allclose(pipeline.decode_actions(encoded, state), actions, atol=1e-5)

            # Regression for Findings #4 & #5: [H, A] per-step stats + short/oversized prefixes.
            step_stats = Path(tmp) / "pi0_step_stats.json"
            step_stats.write_text(
                json.dumps(
                    {
                        "norm_stats": {
                            "state": {"mean": [0.0] * 4, "std": [1.0] * 4},
                            "actions": {
                                "mean": [[float(h)] * 4 for h in range(6)],
                                "std": [[float(1 + h)] * 4 for h in range(6)],
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            step_cfg = load_config(
                ROOT / "examples/configs/infer/pi0_rtc.yaml",
                [
                    "model.artifact=null",
                    f"model.checkpoint={ckpt_path}",
                    "model.precision=fp32",
                    "model.inference_parameter_precision=fp32",
                    "model.state_dim=4",
                    "model.action_dim=4",
                    "model.action_horizon=6",
                    "model.max_token_len=16",
                    "data.field_mapping.images.base=observation.images.top_camera",
                    "data.field_mapping.images.left_wrist=observation.images.left_camera",
                    "data.field_mapping.images.right_wrist=observation.images.right_camera",
                    f"data.norm_stats_path={step_stats}",
                ],
                expected_task="infer",
            )
            step_pipe = Pi0Pipeline(step_cfg, Pi0Config.from_config(step_cfg, mode="infer"))
            short_p = np.ones((1, 2, 4), dtype=np.float32) * 2.5
            enc_s = step_pipe.encode_actions(short_p, state)
            self.assertEqual(enc_s.shape, (1, 2, 32))
            pad_s = np.zeros((1, 6, 32), dtype=np.float32)
            pad_s[:, :2, :] = enc_s
            dec_s = step_pipe.decode_actions(pad_s, state)[:, :2, :]
            np.testing.assert_allclose(dec_s, short_p, atol=1e-5)
            over_p = np.ones((1, 150, 4), dtype=np.float32)
            enc_over = step_pipe.encode_actions(over_p, np.zeros((2, 4), dtype=np.float32))
            self.assertEqual(enc_over.shape, (2, 6, 32))

            train_cfg = load_config(
                ROOT / "examples/configs/train/pi0_rtc.yaml",
                [
                    f"model.checkpoint={ckpt_path}",
                    "model.precision=fp32",
                    "runtime.precision=fp32",
                    "model.state_dim=4",
                    "model.action_dim=4",
                    "model.action_horizon=6",
                    "model.max_token_len=16",
                    "model.rtc.max_delay=3",
                    "model.rtc.zero_delay_prob=0.0",
                    f"data.norm_stats_path={stats}",
                    "train.gradient_checkpointing=false",
                ],
                expected_task="train",
            )
            train_model = Pi0Model.from_config(train_cfg, mode="train")
            infer_model = Pi0Model.from_config(infer_cfg, mode="infer")
            infer_model.adapter.pipeline.tokenize_prompt = lambda prompt, state=None, **kw: (
                np.ones(16, dtype=np.int64),
                np.ones(16, dtype=np.bool_),
            )
            infer_model.eval()
            infer_model.requires_grad_(False)

            raw_batch = {
                "image": {
                    k: torch.zeros((2, 224, 224, 3), dtype=torch.uint8)
                    for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                },
                "image_mask": {
                    k: torch.ones((2,), dtype=torch.bool)
                    for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                },
                "state": torch.zeros((2, 32), dtype=torch.float32),
                "tokenized_prompt": torch.ones((2, 16), dtype=torch.long),
                "tokenized_prompt_mask": torch.ones((2, 16), dtype=torch.bool),
                "actions": torch.randn((2, 6, 32), dtype=torch.float32),
            }
            out_train = train_model.training_step(
                train_model.adapter.encode_train_batch(raw_batch, torch.device("cpu"))
            )
            self.assertTrue(bool(torch.isfinite(out_train.loss)))
            out_train.loss.backward()

            obs = ObservationBatch.from_value(
                {
                    "images": {
                        name: np.zeros((224, 224, 3), dtype=np.uint8)
                        for name in ("base", "left_wrist", "right_wrist")
                    },
                    "state": np.array([0.1, 0.2, -0.3, 0.4], dtype=np.float32),
                    "prompt": "place object",
                }
            )
            prefix = np.full((1, 4, 4), -0.5, dtype=np.float32)
            out_prefix = infer_model.predict_action_chunk(
                obs,
                SamplingOptions(
                    seed=3,
                    num_steps=3,
                    rtc=RTCGuidanceOptions(mode="prefix", prefix_actions=prefix, inference_delay=2),
                ),
            )
            np.testing.assert_allclose(out_prefix.actions[:, :2, :], prefix[:, :2, :], atol=1e-5)

            out_guided = infer_model.predict_action_chunk(
                obs,
                SamplingOptions(
                    seed=3,
                    num_steps=3,
                    rtc=RTCGuidanceOptions(
                        mode="guided",
                        prefix_actions=prefix,
                        inference_delay=2,
                        execution_horizon=4,
                    ),
                ),
            )
            self.assertEqual(out_guided.actions.shape, (1, 6, 4))
            self.assertTrue(np.isfinite(out_guided.actions).all())

            # Regression for Finding #6: guided mode inside outer torch.inference_mode().
            with torch.inference_mode():
                out_guided_inf = infer_model.predict_action_chunk(
                    obs,
                    SamplingOptions(
                        seed=3,
                        num_steps=3,
                        rtc=RTCGuidanceOptions(
                            mode="guided",
                            prefix_actions=prefix,
                            inference_delay=2,
                            execution_horizon=4,
                        ),
                    ),
                )
            np.testing.assert_allclose(out_guided_inf.actions, out_guided.actions, atol=1e-5)

            # Regression for Finding #10: external legacy Pi0 core without RTC hooks advertises
            # ('blend',) and routes mode='auto' through universal blending without crashing.
            orig_sample = infer_model.core_model.sample_actions

            def _legacy_sample_actions(observation, *, num_steps=10, noise=None, rng=None):
                return orig_sample(observation, num_steps=num_steps, noise=noise, rng=rng)

            infer_model.core_model.sample_actions = _legacy_sample_actions
            self.assertEqual(infer_model.rtc_modes, ("blend",))
            out_legacy = infer_model.predict_action_chunk(
                obs,
                SamplingOptions(
                    seed=3,
                    num_steps=3,
                    rtc=RTCGuidanceOptions(
                        mode="auto",
                        prefix_actions=prefix,
                        inference_delay=2,
                        execution_horizon=4,
                    ),
                ),
            )
            self.assertEqual(out_legacy.aux["rtc"]["mode"], "blend")
            np.testing.assert_allclose(out_legacy.actions[:, :2, :], prefix[:, :2, :], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
