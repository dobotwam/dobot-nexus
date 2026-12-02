from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dobot_nexus.core.config import load_config
from dobot_nexus.core.contracts import ObservationBatch, RTCGuidanceOptions, SamplingOptions
from dobot_nexus.models.pi05.configuration_pi05 import Pi05Config
from dobot_nexus.models.pi05.data.pipeline import Pi05Pipeline
from dobot_nexus.models.pi05.modeling_pi05 import Pi05Model
from dobot_nexus.models.pi05.rltoken.modeling_stage1 import Pi05RLTokenModel
from dobot_nexus.models.pi05.torch_core import gemma, siglip
from dobot_nexus.models.pi05.torch_core.pi0_config import Pi0Config as CoreConfig

ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def small_backbone():
    expert = gemma.Config(width=8, depth=1, mlp_dim=16, num_heads=2, num_kv_heads=1, head_dim=4)
    vision = dict(width=8, depth=1, mlp_dim=12, num_heads=2, patch_size=(112, 112))
    with (
        patch.object(gemma, "get_config", return_value=expert),
        patch.object(gemma, "PALIGEMMA_VOCAB_SIZE", 32),
        patch.object(siglip, "_decode_variant", return_value=vision),
    ):
        yield


def config(root, mode, *overrides):
    common = [
        f"model.checkpoint={root / 'weights.pt'}",
        f"data.norm_stats_path={root / 'stats.json'}",
        "model.precision=fp32",
        "model.state_dim=4",
        "model.action_dim=4",
        "model.action_horizon=6",
        "model.max_token_len=16",
        "model.model_action_dim=8",
    ]
    if mode == "infer":
        common.extend(
            [
                "model.artifact=null",
                "model.inference_parameter_precision=fp32",
                "data.field_mapping.images.base=observation.images.top_camera",
                "data.field_mapping.images.left_wrist=observation.images.left_camera",
                "data.field_mapping.images.right_wrist=observation.images.right_camera",
                "runtime.compile=false",
                "runtime.cuda_graph=false",
            ]
        )
    else:
        common.extend(
            [
                "runtime.precision=fp32",
                "train.gradient_checkpointing=false",
                "model.rtc.max_delay=3",
                "model.rtc.zero_delay_prob=0.0",
            ]
        )
    return load_config(ROOT / f"examples/configs/{mode}/pi05_rtc.yaml", common + list(overrides))


class Pi05RTCTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        stats = {
            "state": {"mean": [0.0] * 4, "std": [1.0] * 4},
            "actions": {"mean": [[float(t)] * 4 for t in range(6)], "std": [[1.0] * 4] * 6},
        }
        (self.root / "stats.json").write_text(json.dumps(stats))

    def test_rltoken_provider_uses_unconditioned_reference_sampling(self):
        cfg = config(self.root, "train")
        with self.assertRaisesRegex(ValueError, "Stage 1.*model.rtc"):
            Pi05RLTokenModel.from_config(cfg, mode="train")
        self.assertEqual(Pi05RLTokenModel.rtc_modes, ())

    def test_prefix_encoding_anchors_to_current_state(self):
        state = np.array([[0.0] * 4, [1.0] * 4], np.float32)
        for kind in ("absolute", "delta"):
            with self.subTest(kind=kind):
                cfg = config(self.root, "infer", f"data.transforms.action.type={kind}")
                cfg.data.transforms.action.delta_mask = [True, False, True, False]
                pipe = Pi05Pipeline(cfg, Pi05Config.from_config(cfg, mode="infer"))
                for length in (2, 8):
                    prefix = np.full((1, length, 4), 2.0, np.float32)
                    encoded = pipe.encode_actions(prefix, state)
                    steps = min(length, 6)
                    self.assertEqual(encoded.shape, (2, steps, 8))
                    expected = np.full((steps, 4), 2.0) - np.arange(steps)[:, None]
                    np.testing.assert_allclose(encoded[0, :, :4], expected, atol=1e-5)
                    if kind == "delta":
                        expected[:, [0, 2]] -= 1.0
                    np.testing.assert_allclose(encoded[1, :, :4], expected, atol=1e-5)
                    padded = np.pad(encoded, ((0, 0), (0, 6 - steps), (0, 0)))
                    np.testing.assert_allclose(
                        pipe.decode_actions(padded, state)[:, :steps], 2.0, atol=1e-5
                    )

    @small_backbone()
    def test_train_and_infer_with_prefix_and_guidance(self):
        base = CoreConfig(
            pi05=True, dtype="float32", action_dim=8, action_horizon=6, max_token_len=16
        ).create()
        weights = self.root / "weights.pt"
        torch.save(base.state_dict(), weights)
        train = Pi05Model.from_config(config(self.root, "train"), mode="train")
        images = {
            name: torch.zeros((2, 224, 224, 3), dtype=torch.uint8)
            for name in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        }
        raw = {
            "image": images,
            "image_mask": {key: torch.ones(2, dtype=torch.bool) for key in images},
            "state": torch.zeros(2, 8),
            "actions": torch.randn(2, 6, 8),
            "tokenized_prompt": torch.ones(2, 16, dtype=torch.long),
            "tokenized_prompt_mask": torch.ones(2, 16, dtype=torch.bool),
        }
        batch = train.adapter.encode_train_batch(raw, torch.device("cpu"))
        output = train.training_step(batch)
        self.assertTrue(torch.isfinite(output.loss))
        self.assertIn("rtc_delay_mean", output.metrics)
        output.loss.backward()
        torch.optim.SGD(train.parameters(), lr=0.001).step()
        torch.save(train.core_model.state_dict(), weights)

        core = train.core_model.eval()
        args = dict(noise=torch.zeros_like(raw["actions"]), time=torch.tensor([0.4, 0.8]))
        obs = batch["observation"]
        baseline = core.compute_loss(obs, raw["actions"], **args)
        zero = core.compute_loss(
            obs, raw["actions"], rtc_delays=torch.zeros(2, dtype=torch.long), **args
        )
        torch.testing.assert_close(zero, baseline)
        with patch.object(core, "embed_suffix", wraps=core.embed_suffix) as embed:
            loss, prefix, mask = core.compute_loss(
                obs, raw["actions"], rtc_delays=torch.tensor([2, 4]), _return_prefix=True, **args
            )
        self.assertEqual(loss.shape, baseline.shape)
        self.assertEqual(prefix.shape[:2], mask.shape)
        timestep = embed.call_args.args[2]
        torch.testing.assert_close(
            timestep,
            torch.tensor(
                [
                    [0, 0, 0.4, 0.4, 0.4, 0.4],
                    [0, 0, 0, 0, 0.8, 0.8],
                ]
            ),
        )

        infer = Pi05Model.from_config(config(self.root, "infer"), mode="infer")
        self.assertFalse(any(p.requires_grad for p in infer.core_model.parameters()))
        infer.adapter.pipeline.tokenize_prompt = lambda *args, **kwargs: (
            np.ones(16, np.int64),
            np.ones(16, bool),
        )
        observation = ObservationBatch.from_value(
            {
                "images": {
                    key: np.zeros((224, 224, 3), np.uint8)
                    for key in ("base", "left_wrist", "right_wrist")
                },
                "state": [0.1, -0.2, 0.3, 0.4],
                "prompt": "place object",
            }
        )
        prefix = np.full((1, 4, 4), 0.75, np.float32)
        for mode in ("prefix", "guided"):
            with self.subTest(mode=mode), torch.inference_mode():
                rtc = RTCGuidanceOptions(
                    mode=mode, prefix_actions=prefix, inference_delay=2, execution_horizon=4
                )
                engine = infer._get_torch_engine()
                with patch.object(engine, "sample_actions", wraps=engine.sample_actions) as sample:
                    result = infer.predict_action_chunk(
                        observation, SamplingOptions(seed=7, num_steps=3, rtc=rtc)
                    )
                if mode == "guided":
                    self.assertIn("rtc_guided_target", sample.call_args.kwargs)
                    self.assertTrue(all(p.grad is None for p in infer.core_model.parameters()))
                self.assertEqual(result.aux["rtc"]["mode"], mode)
                self.assertEqual(result.actions.shape, (1, 6, 4))
                self.assertTrue(np.isfinite(result.actions).all())
                if mode == "prefix":
                    np.testing.assert_allclose(result.actions[:, :2], prefix[:, :2], atol=1e-5)
