from __future__ import annotations

import ast
import unittest
from importlib.util import resolve_name
from pathlib import Path

import numpy as np
import torch

from dobot_nexus.core.contracts import RTCGuidanceOptions
from dobot_nexus.modules.rtc import (
    ActionChunkQueue,
    InferRTCConfig,
    LatencyTracker,
    TrainRTCConfig,
    blend_action_chunks,
    build_prefix_timesteps,
    compute_guidance_weight,
    get_prefix_weights,
    guided_denoise_step,
    masked_rtc_loss,
    numpy_prefix_weights,
    pin_prefix_actions,
    prepare_rtc_flow_targets,
    reduce_masked_rtc_partitions,
    restore_artifact_rtc_config,
    rtc_training_metrics,
    sample_inference_delays,
)


def _forbidden_imports() -> list[str]:
    src = Path(__file__).resolve().parents[3] / "src"
    forbidden = (
        "dobot_nexus.models",
        "dobot_nexus.algorithms",
        "dobot_nexus.training",
        "dobot_nexus.inference",
        "dobot_nexus.data",
    )
    found: list[str] = []
    for path in (src / "dobot_nexus/modules/rtc").rglob("*.py"):
        package = ".".join(path.parent.relative_to(src).parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in names:
                if any(name == p or name.startswith(p + ".") for p in forbidden):
                    found.append(f"{path.name}:{node.lineno} {name}")
    return found


class RTCConfigTest(unittest.TestCase):
    def test_module_has_no_model_data_or_job_imports(self):
        self.assertEqual(_forbidden_imports(), [])

    def test_config_validation(self):
        self.assertFalse(TrainRTCConfig.from_mapping(None).enabled)
        self.assertEqual(InferRTCConfig.from_mapping({"mode": False}).mode, "off")
        self.assertEqual(RTCGuidanceOptions(mode=False).mode, "off")
        for config, values, error in [
            (TrainRTCConfig, {"unknown": 1}, "Unknown training RTC"),
            (TrainRTCConfig, {"max_delay": 10, "enabled": True}, "action_horizon"),
            (TrainRTCConfig, {"zero_delay_prob": 1.0, "enabled": True}, "zero_delay_prob"),
            (InferRTCConfig, {"bad_key": 1}, "Unknown inference RTC"),
            (InferRTCConfig, {"mode": True}, "mode"),
            (InferRTCConfig, {"execution_horizon": 11, "enabled": True}, "action_horizon"),
        ]:
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, error):
                config.from_mapping(values, action_horizon=10)

    def test_artifact_config_restores_and_checks_conflicts(self):
        saved = {"rtc": {"enabled": True, "max_delay": 6}}
        target = {}
        self.assertTrue(restore_artifact_rtc_config(target, saved, saved).enabled)
        self.assertEqual(target["rtc"]["max_delay"], 6)
        with self.assertRaisesRegex(ValueError, "does not match artifact"):
            restore_artifact_rtc_config(saved, {}, {})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            restore_artifact_rtc_config({}, {"rtc": {"enabled": False}}, saved)


class RTCTrainingTest(unittest.TestCase):
    def test_seeded_delay_distributions(self):
        for dist in ("exp", "uniform", "constant"):
            with self.subTest(distribution=dist):
                cfg = TrainRTCConfig(
                    enabled=True, max_delay=6, delay_distribution=dist, zero_delay_prob=0.25
                )

                rng = torch.Generator().manual_seed(123)
                delays = sample_inference_delays(256, 20, cfg, generator=rng)
                repeated = sample_inference_delays(256, 20, cfg, generator=rng.manual_seed(123))
                torch.testing.assert_close(delays, repeated)
                self.assertEqual(delays.min().item(), 0)
                self.assertTrue(0 < delays.max().item() <= 6)

    def test_tokenwise_flow_targets_and_masked_loss(self):
        actions = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3)
        noise = torch.full_like(actions, -2)
        delays = torch.tensor([0, 3])
        flow = prepare_rtc_flow_targets(actions, noise, torch.tensor([0.3, 0.7]), delays)
        times = torch.tensor([[0.3] * 6, [0.0] * 3 + [0.7] * 3])
        torch.testing.assert_close(flow.timestep, times)
        torch.testing.assert_close(flow.x_t, torch.lerp(actions, noise, times.unsqueeze(-1)))
        torch.testing.assert_close(flow.loss_mask, times > 0)
        loss = torch.ones_like(times).masked_fill(~flow.loss_mask, 9999)
        self.assertEqual(masked_rtc_loss(loss, flow.loss_mask).item(), 1)
        self.assertEqual(rtc_training_metrics(delays, flow.loss_mask)["rtc_delay_mean"], 1.5)

    def test_masked_loss_precision_and_partition_weighting(self):
        loss = torch.full((2, 100), 1000.0, dtype=torch.float16)
        loss[1] = 3000
        mask = torch.ones_like(loss, dtype=torch.bool)
        mask[1, 25:] = False
        expected = (100 * 1000 + 25 * 3000) / 125
        self.assertEqual(masked_rtc_loss(loss, mask).item(), expected)
        partitions = list(zip(loss.split(1), mask.split(1), strict=True))
        self.assertEqual(reduce_masked_rtc_partitions(partitions).item(), expected)


class RTCGuidanceTest(unittest.TestCase):
    def test_prepared_schedule_matches_eager_vjp(self):
        from dobot_nexus.modules.rtc.guidance import guided_vjp_velocity, prepare_guided_schedule

        with torch.inference_mode():
            x = torch.randn(2, 7, 5)
            prefix = torch.randn(4, 3)
            for schedule in ("zeros", "ones", "linear", "exp"):
                kwargs = dict(inference_delay=1, execution_horizon=6, valid_action_dim=2,
                              schedule=schedule, max_guidance_weight=4.5)
                target, weights, betas = prepare_guided_schedule(
                    prefix, batch_size=2, action_horizon=7, total_dim=5, num_steps=4, **kwargs,
                )
                self.assertEqual(target.shape, x.shape)
                self.assertEqual(weights.shape, (1, 7, 5))
                for step, beta in enumerate(betas):
                    time = 1 - step / 4
                    actual = guided_vjp_velocity(x, time=time, denoiser_fn=torch.sin,
                                                 target=target, weights=weights, beta=beta)
                    expected = guided_denoise_step(x, time=time, denoiser_fn=torch.sin,
                                                   prefix_actions=prefix, **kwargs)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    self.assertFalse(actual.requires_grad)

    def test_weight_schedules(self):
        for schedule in ("exp", "linear", "ones", "zeros"):
            weights = get_prefix_weights(3, 8, 12, schedule=schedule)
            expected = numpy_prefix_weights(3, 8, 12, schedule=schedule)
            np.testing.assert_allclose(weights.numpy(), expected, rtol=1e-6)
            torch.testing.assert_close(weights[:3], torch.ones(3))
            torch.testing.assert_close(weights[8:], torch.zeros(4))
            self.assertTrue((weights.diff() <= 0).all())
        for time in (1.0, 0.5, 0.001, 0.0):
            self.assertTrue(0 < compute_guidance_weight(time, max_guidance_weight=7.5) <= 7.5)

    def test_guidance_reduces_prefix_error_and_preserves_padding(self):
        plain = torch.randn(2, 10, 6, generator=torch.Generator().manual_seed(0))
        guided = plain.clone()
        prefix = torch.full((2, 8, 4), 3.0)
        with torch.inference_mode():
            for step in range(10):
                t = 1 - step / 10
                # Velocity of the standard-normal flow at time t.
                scale = (2 * t - 1) / (t * t + (1 - t) ** 2)
                velocity = guided_denoise_step(
                    guided,
                    time=t,
                    prefix_actions=prefix,
                    inference_delay=3,
                    execution_horizon=7,
                    denoiser_fn=lambda x, scale=scale: scale * x,
                    valid_action_dim=4,
                    max_guidance_weight=5.0,
                )
                plain = plain - 0.1 * scale * plain
                guided = guided - 0.1 * velocity
        torch.testing.assert_close(guided[..., 4:], plain[..., 4:])
        plain_error = (plain[:, :3, :4] - 3).abs().mean()
        self.assertLess((guided[:, :3, :4] - 3).abs().mean(), plain_error / 4)

    def test_prefix_pinning_and_linear_blending(self):
        chunk = torch.zeros(1, 8, 2)
        prefix = torch.full((1, 6, 2), 4.0)
        pinned, delay = pin_prefix_actions(chunk, prefix, 2)
        self.assertEqual(delay, 2)
        torch.testing.assert_close(pinned[:, :2], prefix[:, :2])
        torch.testing.assert_close(pinned[:, 2:], chunk[:, 2:])
        times = build_prefix_timesteps(1, 8, time=0.6, inference_delay=2, device="cpu")
        torch.testing.assert_close(times, torch.tensor([[0.0] * 2 + [0.6] * 6]))
        mixed = blend_action_chunks(
            chunk.numpy(), prefix.numpy(), inference_delay=2, execution_horizon=5, schedule="linear"
        )
        np.testing.assert_allclose(mixed[:, :2], 4)
        np.testing.assert_allclose(mixed[:, 5:], 0)
        self.assertTrue(np.all((mixed[:, 2:5] > 0) & (mixed[:, 2:5] < 4)))


class RTCQueueTest(unittest.TestCase):
    def test_delay_estimate_includes_margin(self):
        tracker = LatencyTracker(maxlen=10)
        self.assertEqual(tracker.estimate_delay_steps(20, default_delay=2), 2)
        for latency in (0.08, 0.09, 0.10, 0.12):
            tracker.add(latency)
        self.assertEqual(tracker.estimate_delay_steps(20, percentile=0.95, margin_steps=1), 4)

    def test_merge_respects_cursor_generation_and_mask(self):
        queue = ActionChunkQueue()
        chunk = np.arange(6, dtype=np.float32).reshape(1, 6, 1)
        mask = np.array([[True, True, True, False, False, False]])
        self.assertEqual(queue.replace(chunk, delay_steps=0, valid_mask=mask), 3)
        self.assertEqual(queue.get().item(), 0)
        leftover, cursor, generation = queue.snapshot_leftover()
        np.testing.assert_array_equal(leftover.ravel(), [1, 2])
        self.assertEqual(queue.get().item(), 1)
        at_submit = dict(cursor_at_submit=cursor, generation_at_submit=generation)
        for delay in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "override_delay"):
                queue.merge_async(chunk, **at_submit, override_delay=delay)
        self.assertEqual(queue.merge_async(chunk + 10, **at_submit, valid_mask=mask), (True, 1))
        self.assertEqual([queue.get().item(), queue.get().item()], [11, 12])
        self.assertTrue(queue.empty)
        _, cursor, generation = queue.snapshot_leftover()
        queue.reset()
        merged, _ = queue.merge_async(
            chunk, cursor_at_submit=cursor, generation_at_submit=generation
        )
        self.assertFalse(merged)
        with self.assertRaisesRegex(ValueError, "no valid executable action"):
            queue.replace(chunk, delay_steps=0, valid_mask=np.zeros_like(mask))
