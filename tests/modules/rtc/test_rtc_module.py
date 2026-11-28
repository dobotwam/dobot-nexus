from __future__ import annotations

import ast
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import resolve_name
from pathlib import Path

import numpy as np
import torch
import yaml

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
    pin_prefix_actions,
    prepare_rtc_flow_targets,
    reduce_masked_rtc_partitions,
    restore_artifact_rtc_config,
    rtc_training_metrics,
    sample_inference_delays,
)
from tests.modules import model_imports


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


class RTCModuleIsolationAndConfigTest(unittest.TestCase):
    def test_module_has_zero_model_algorithm_or_job_imports(self) -> None:
        self.assertEqual(model_imports("rtc"), [])
        self.assertEqual(_forbidden_imports(), [])

    def test_train_rtc_config_validation(self) -> None:
        default = TrainRTCConfig.from_mapping(None, action_horizon=50)
        self.assertFalse(default.enabled)
        enabled = TrainRTCConfig.from_mapping(
            {
                "enabled": True,
                "max_delay": 8,
                "delay_distribution": "exp",
                "exp_decay": 0.4,
                "zero_delay_prob": 0.15,
            },
            action_horizon=50,
        )
        self.assertTrue(enabled.enabled)
        self.assertEqual(enabled.max_delay, 8)
        with self.assertRaisesRegex(ValueError, "Unknown training RTC"):
            TrainRTCConfig.from_mapping({"enabled": True, "unknown": 1})
        with self.assertRaisesRegex(ValueError, "strictly less than action_horizon"):
            TrainRTCConfig.from_mapping({"enabled": True, "max_delay": 10}, action_horizon=10)
        with self.assertRaisesRegex(ValueError, "zero_delay_prob"):
            TrainRTCConfig.from_mapping(
                {"enabled": True, "max_delay": 4, "zero_delay_prob": 1.0}, action_horizon=10
            )

    def test_infer_rtc_config_validation(self) -> None:
        cfg = InferRTCConfig.from_mapping(
            {
                "enabled": True,
                "mode": "guided",
                "inference_delay": 4,
                "execution_horizon": 16,
                "prefix_schedule": "exp",
                "max_guidance_weight": 8.0,
                "control_hz": 20.0,
                "async_execution": True,
            },
            action_horizon=50,
        )
        self.assertTrue(cfg.enabled)
        self.assertTrue(cfg.async_execution)
        with self.assertRaisesRegex(ValueError, "Unknown inference RTC"):
            InferRTCConfig.from_mapping({"bad_key": 1})
        with self.assertRaisesRegex(ValueError, "cannot exceed action_horizon"):
            InferRTCConfig.from_mapping(
                {"enabled": True, "execution_horizon": 20}, action_horizon=16
            )

        # Unquoted YAML `mode: off` parses as False and must normalize to "off", while True fails.
        parsed_yaml = yaml.safe_load("enabled: false\nmode: off\n")
        off_cfg = InferRTCConfig.from_mapping(parsed_yaml, action_horizon=16)
        self.assertEqual(off_cfg.mode, "off")
        self.assertEqual(RTCGuidanceOptions(mode=False).mode, "off")
        with self.assertRaisesRegex(ValueError, "mode must be one of"):
            InferRTCConfig.from_mapping({"mode": True})

    def test_restore_artifact_rtc_config_validates_conflicts(self) -> None:
        # Ordinary BC artifact rejects inference-side model.rtc override
        model_cfg = {"rtc": {"enabled": True}}
        with self.assertRaisesRegex(ValueError, "does not match artifact"):
            restore_artifact_rtc_config(model_cfg, {}, {})

        # Disagreement between manifest and saved training config is rejected
        with self.assertRaisesRegex(ValueError, "disagrees with its saved configuration"):
            restore_artifact_rtc_config(
                {},
                {"rtc": {"enabled": False}},
                {"rtc": {"enabled": True, "max_delay": 4}},
            )

        # Valid RTC artifact restores cleanly
        restored_target: dict = {}
        restored = restore_artifact_rtc_config(
            restored_target,
            {"rtc": {"enabled": True, "max_delay": 6}},
            {"rtc": {"enabled": True, "max_delay": 6}},
        )
        self.assertTrue(restored.enabled)
        self.assertEqual(restored_target["rtc"]["max_delay"], 6)


class RTCTrainingMathTest(unittest.TestCase):
    def test_delay_sampling_distributions_and_determinism(self) -> None:
        for dist in ("exp", "uniform", "constant"):
            cfg = TrainRTCConfig(
                enabled=True, max_delay=6, delay_distribution=dist, zero_delay_prob=0.25
            )
            g1 = torch.Generator().manual_seed(123)
            g2 = torch.Generator().manual_seed(123)
            d1 = sample_inference_delays(256, 20, cfg, generator=g1)
            d2 = sample_inference_delays(256, 20, cfg, generator=g2)
            self.assertTrue(torch.equal(d1, d2))
            self.assertTrue(bool((d1 >= 0).all() and (d1 <= 6).all()))
            self.assertGreater(int((d1 == 0).sum()), 0)
            self.assertGreater(int((d1 > 0).sum()), 0)

    def test_prepare_rtc_flow_targets_and_masked_loss_parity(self) -> None:
        actions = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
        noise = torch.ones_like(actions) * -2.0
        time = torch.tensor([0.3, 0.7], dtype=torch.float32)
        delays = torch.tensor([0, 3], dtype=torch.long)

        batch = prepare_rtc_flow_targets(actions, noise, time, delays, clean_time=0.0)
        # Sample 0 has delay=0: standard noisy interpolation everywhere.
        expected_0 = 0.3 * noise[0] + 0.7 * actions[0]
        torch.testing.assert_close(batch.x_t[0], expected_0)
        torch.testing.assert_close(batch.timestep[0], torch.full((6,), 0.3))
        self.assertTrue(bool(batch.loss_mask[0].all()))

        # Sample 1 has delay=3: clean ground-truth prefix and timestep=0.0 on [:3].
        torch.testing.assert_close(batch.x_t[1, :3], actions[1, :3])
        torch.testing.assert_close(
            batch.x_t[1, 3:], 0.7 * noise[1, 3:] + 0.3 * actions[1, 3:]
        )
        torch.testing.assert_close(
            batch.timestep[1], torch.tensor([0.0, 0.0, 0.0, 0.7, 0.7, 0.7])
        )
        self.assertEqual(batch.loss_mask[1].tolist(), [False, False, False, True, True, True])

        # Loss mask ignores arbitrarily large prefix error and matches .mean() when d=0.
        per_step = torch.ones((2, 6), dtype=torch.float32)
        per_step[1, :3] = 9999.0
        self.assertAlmostEqual(float(masked_rtc_loss(per_step, batch.loss_mask)), 1.0, places=6)
        all_true = torch.ones((2, 6), dtype=torch.bool)
        random_loss = torch.rand((2, 6), dtype=torch.float32)
        torch.testing.assert_close(masked_rtc_loss(random_loss, all_true), random_loss.mean())
        metrics = rtc_training_metrics(delays, batch.loss_mask)
        self.assertAlmostEqual(float(metrics["rtc_delay_mean"]), 1.5, places=6)

    def test_masked_loss_fp16_no_overflow_and_partition_equivalence(self) -> None:
        # 100 active FP16 steps of 1000.0 sum to 100,000 (> FP16 max 65,504); must stay finite!
        fp16_loss = torch.full((10, 10), 1000.0, dtype=torch.float16)
        fp16_mask = torch.ones((10, 10), dtype=torch.bool)
        reduced_fp16 = masked_rtc_loss(fp16_loss, fp16_mask)
        self.assertTrue(bool(torch.isfinite(reduced_fp16)))
        self.assertAlmostEqual(float(reduced_fp16), 1000.0, places=3)

        # Partition equivalence: 8 valid steps of 1.0 + 2 valid steps of 9.0 -> (8 + 18)/10 = 2.6
        p1_loss = torch.ones((2, 4), dtype=torch.float32)
        p1_mask = torch.ones((2, 4), dtype=torch.bool)
        p2_loss = torch.full((2, 4), 9.0, dtype=torch.float32)
        p2_mask = torch.tensor(
            [[False, False, False, True], [False, False, False, True]], dtype=torch.bool
        )
        combined = masked_rtc_loss(
            torch.cat([p1_loss, p2_loss], dim=0),
            torch.cat([p1_mask, p2_mask], dim=0),
        )
        partitioned = reduce_masked_rtc_partitions([(p1_loss, p1_mask), (p2_loss, p2_mask)])
        self.assertAlmostEqual(float(combined), 2.6, places=6)
        self.assertAlmostEqual(float(partitioned), 2.6, places=6)


class RTCGuidanceAndQueueTest(unittest.TestCase):
    def test_prefix_weight_schedules_and_guidance_weight_bounds(self) -> None:
        for schedule in ("exp", "linear", "ones", "zeros"):
            w = get_prefix_weights(3, 8, 12, schedule=schedule)
            self.assertEqual(tuple(w.shape), (12,))
            torch.testing.assert_close(w[:3], torch.ones(3))
            torch.testing.assert_close(w[8:], torch.zeros(4))
            if schedule in ("exp", "linear"):
                diffs = w[2:9][:-1] - w[2:9][1:]
                self.assertTrue(bool((diffs >= 0).all()))
        for t_val in (1.0, 0.999, 0.5, 0.1, 0.001, 0.0):
            beta = compute_guidance_weight(t_val, max_guidance_weight=7.5)
            self.assertTrue(math.isfinite(float(beta)))
            self.assertGreater(float(beta), 0.0)
            self.assertLessEqual(float(beta), 7.5 + 1e-6)

    def test_guided_denoise_step_reduces_prefix_mismatch_and_ignores_padded_dims(self) -> None:
        # Exact standard-normal flow velocity v_t(x) = (2t - 1)x / (t^2 + (1 - t)^2);
        # PiGDM guidance steers [:delay, :4] toward prefix=3.0 while leaving [4:6] untouched.
        torch.manual_seed(0)
        x_t = torch.randn(2, 10, 6)
        prefix = torch.full((2, 8, 4), 3.0)
        dt = -0.1
        x_guided = x_t.clone()
        x_plain = x_t.clone()
        t = 1.0
        for _ in range(10):
            denom = t * t + (1.0 - t) * (1.0 - t)
            denoiser = lambda x, _t=t, _d=denom: ((2.0 * _t - 1.0) / _d) * x  # noqa: E731
            v_plain = denoiser(x_plain)
            v_guided = guided_denoise_step(
                x_guided,
                time=t,
                prefix_actions=prefix,
                inference_delay=3,
                execution_horizon=7,
                denoiser_fn=denoiser,
                valid_action_dim=4,
                schedule="exp",
                max_guidance_weight=5.0,
            )
            # Padded dimensions [4:6] are decoupled and must match plain flow at every step.
            torch.testing.assert_close(v_guided[:, :, 4:], v_plain[:, :, 4:], rtol=1e-5, atol=1e-5)
            x_plain = x_plain + dt * v_plain
            x_guided = x_guided + dt * v_guided
            t += dt

        guided_prefix_err = (x_guided[:, :3, :4] - 3.0).abs().mean().item()
        plain_prefix_err = (x_plain[:, :3, :4] - 3.0).abs().mean().item()
        self.assertLess(guided_prefix_err, plain_prefix_err * 0.25)

        # Guided VJP must succeed even when called inside an outer torch.inference_mode() block!
        linear = torch.nn.Linear(6, 6, bias=False)
        linear.requires_grad_(False)
        with torch.inference_mode():
            x_inf = torch.randn(1, 6, 6)
            pref_inf = torch.ones(1, 4, 4)
            v_inf = guided_denoise_step(
                x_inf,
                time=0.5,
                prefix_actions=pref_inf,
                inference_delay=2,
                execution_horizon=4,
                denoiser_fn=lambda inp: linear(inp),
                valid_action_dim=4,
            )
        self.assertTrue(bool(torch.isfinite(v_inf).all()))

    def test_prefix_pinning_timesteps_and_chunk_blending(self) -> None:
        x = torch.zeros((2, 8, 4))
        p = torch.ones((2, 5, 4)) * 2.5
        pinned, eff = pin_prefix_actions(x, p, 3)
        self.assertEqual(eff, 3)
        torch.testing.assert_close(pinned[:, :3], torch.full((2, 3, 4), 2.5))
        torch.testing.assert_close(pinned[:, 3:], torch.zeros((2, 5, 4)))
        ts = build_prefix_timesteps(2, 8, time=0.6, inference_delay=3, device="cpu")
        torch.testing.assert_close(ts[:, :3], torch.zeros((2, 3)))
        torch.testing.assert_close(ts[:, 3:], torch.full((2, 5), 0.6))

        new_np = np.zeros((1, 8, 2), dtype=np.float32)
        prev_np = np.ones((1, 6, 2), dtype=np.float32) * 4.0
        blended = blend_action_chunks(
            new_np, prev_np, inference_delay=2, execution_horizon=5, schedule="linear"
        )
        np.testing.assert_allclose(blended[:, :2, :], 4.0)
        np.testing.assert_allclose(blended[:, 5:, :], 0.0)
        self.assertTrue(np.all((blended[:, 2:5, :] > 0.0) & (blended[:, 2:5, :] < 4.0)))

    def test_latency_tracker_and_thread_safe_action_chunk_queue(self) -> None:
        tracker = LatencyTracker(maxlen=10)
        self.assertEqual(tracker.estimate_delay_steps(20.0, default_delay=2), 2)
        for val in (0.08, 0.09, 0.10, 0.12):
            tracker.add(val)
        # 0.12s * 20Hz = 2.4 -> ceil = 3 + margin(1) = 4
        self.assertEqual(tracker.estimate_delay_steps(20.0, percentile=0.95, margin_steps=1), 4)

        queue = ActionChunkQueue()
        chunk1 = np.arange(10, dtype=np.float32).reshape(1, 10, 1)
        queue.replace(chunk1, delay_steps=0)
        self.assertEqual(float(queue.get()[0, 0]), 0.0)
        self.assertEqual(float(queue.get()[0, 0]), 1.0)
        leftover, cursor_sub, gen_sub = queue.snapshot_leftover()
        self.assertEqual(cursor_sub, 2)
        self.assertEqual(leftover.shape, (1, 8, 1))
        # Simulate 3 servo steps consumed during background inference (actions 2, 3, 4).
        for expected in (2.0, 3.0, 4.0):
            self.assertEqual(float(queue.get()[0, 0]), expected)
        # New chunk starts at cursor_sub=2 (index 0 -> old index 2; index 3 -> old index 5).
        chunk2 = np.arange(100, 110, dtype=np.float32).reshape(1, 10, 1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            merged, consumed = pool.submit(
                queue.merge_async,
                chunk2,
                cursor_at_submit=cursor_sub,
                generation_at_submit=gen_sub,
            ).result()
        self.assertTrue(merged)
        self.assertEqual(consumed, 3)
        # Next action must be chunk2[3] == 103.0!
        self.assertEqual(float(queue.get()[0, 0]), 103.0)

        # Reset invalidates stale generation merges.
        _, cur2, gen2 = queue.snapshot_leftover()
        queue.reset()
        merged_stale, _ = queue.merge_async(
            chunk2, cursor_at_submit=cur2, generation_at_submit=gen2
        )
        self.assertFalse(merged_stale)

        # valid_mask truncates masked tail and rejects completely invalid starts.
        masked_chunk = np.arange(4, dtype=np.float32).reshape(1, 4, 1)
        valid_mask = np.array([[True, True, False, False]], dtype=np.bool_)
        self.assertEqual(queue.replace(masked_chunk, delay_steps=0, valid_mask=valid_mask), 2)
        self.assertEqual(float(queue.get()[0, 0]), 0.0)
        _, cur_m, gen_m = queue.snapshot_leftover()
        self.assertEqual(float(queue.get()[0, 0]), 1.0)
        self.assertTrue(queue.empty)
        # If async chunk has no valid steps after consumed=1, merge returns False.
        only_first_valid = np.array([[True, False, False, False]], dtype=np.bool_)
        merged_invalid, _ = queue.merge_async(
            masked_chunk,
            cursor_at_submit=cur_m,
            generation_at_submit=gen_m,
            valid_mask=only_first_valid,
        )
        self.assertFalse(merged_invalid)
        with self.assertRaisesRegex(ValueError, "no valid executable action"):
            queue.replace(
                masked_chunk,
                delay_steps=0,
                valid_mask=np.zeros((1, 4), dtype=np.bool_),
            )


if __name__ == "__main__":
    unittest.main()
