from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dobot_nexus.core.contracts import (
    ObservationBatch,
    PolicyOutput,
    PolicySpec,
    RTCGuidanceOptions,
    SamplingOptions,
    TrainOutput,
)
from dobot_nexus.inference import AsyncPolicySession, InferencePolicy, PolicySession
from dobot_nexus.models.base import BaseDataAdapter, BaseVLAModule
from dobot_nexus.modules.serving.openpi import NexusOpenPiPolicy, build_openpi_metadata


class _DummyAdapter(BaseDataAdapter):
    def encode_train_batch(self, raw_batch, device):
        return raw_batch

    def encode_observation(self, observation):
        return observation

    def decode_actions(self, actions, *, aux=None):
        return PolicyOutput(actions=actions, aux=dict(aux or {}))


class _BlackBoxVLA(BaseVLAModule):
    """Generic VLA without native flow RTC hooks; relies on InferencePolicy universal blend."""

    def __init__(self, horizon: int = 8, dim: int = 2) -> None:
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(1))
        self.adapter = _DummyAdapter()
        self._spec = PolicySpec("generic_vla", "stub", ("base",), dim, dim, horizon, (8, 8))
        self.call_count = 0
        self.received_rtc: list[RTCGuidanceOptions | None] = []

    @classmethod
    def from_config(cls, config, *, mode: str):
        return cls()

    def build_train_dataloader(self, config):
        return []

    def training_step(self, batch):
        return TrainOutput(loss=self.param.sum())

    def predict_action_chunk(
        self, observation: ObservationBatch, options: SamplingOptions
    ) -> PolicyOutput:
        self.call_count += 1
        self.received_rtc.append(options.rtc)
        val = float(self.call_count * 10.0)
        actions = np.full(
            (observation.batch_size, self._spec.action_horizon, self._spec.action_dim),
            val,
            dtype=np.float32,
        )
        return PolicyOutput(actions=actions)

    @property
    def policy_spec(self) -> PolicySpec:
        return self._spec


class _NativeRTCVLA(_BlackBoxVLA):
    """VLA declaring native 'prefix' and 'guided' RTC modes."""

    def __init__(self, horizon: int = 10, dim: int = 2, delay_s: float = 0.0) -> None:
        super().__init__(horizon=horizon, dim=dim)
        self._delay_s = delay_s

    @property
    def rtc_modes(self) -> tuple[str, ...]:
        return ("prefix", "guided", "blend")

    def predict_action_chunk(
        self, observation: ObservationBatch, options: SamplingOptions
    ) -> PolicyOutput:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        self.call_count += 1
        self.received_rtc.append(options.rtc)
        base = np.full(
            (observation.batch_size, self._spec.action_horizon, self._spec.action_dim),
            float(self.call_count),
            dtype=np.float32,
        )
        if options.rtc is not None and options.rtc.active:
            d = min(options.rtc.inference_delay, options.rtc.prefix_actions.shape[1], base.shape[1])
            if d > 0:
                base[:, :d, :] = options.rtc.prefix_actions[:, :d, :]
            return PolicyOutput(actions=base, aux={"rtc": {"mode": options.rtc.mode, "d": d}})
        return PolicyOutput(actions=base)


def _obs(dim: int = 2, size: int = 8) -> dict:
    return {
        "images": {"base": np.zeros((size, size, 3), dtype=np.uint8)},
        "state": np.zeros((dim,), dtype=np.float32),
        "prompt": "test rtc",
    }


class VLARoutingAndSessionTest(unittest.TestCase):
    def test_universal_blend_fallback_for_generic_vla_models(self) -> None:
        model = _BlackBoxVLA(horizon=8, dim=2)
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy({"model": {}, "runtime": {"device": "cpu"}})
        self.assertEqual(policy.resolve_rtc_mode("auto"), "blend")
        with self.assertRaisesRegex(ValueError, "does not support native RTC mode='prefix'"):
            policy.resolve_rtc_mode("prefix")

        prefix = np.zeros((1, 6, 2), dtype=np.float32)
        out = policy.predict_chunk(
            _obs(),
            SamplingOptions(
                rtc=RTCGuidanceOptions(
                    mode="auto",
                    prefix_actions=prefix,
                    inference_delay=2,
                    execution_horizon=5,
                    prefix_schedule="linear",
                )
            ),
        )
        # Model itself receives rtc=None because blending happens universally in InferencePolicy.
        self.assertIsNone(model.received_rtc[-1])
        self.assertEqual(out.aux["rtc"]["mode"], "blend")
        np.testing.assert_allclose(out.actions[:, :2, :], 0.0)
        np.testing.assert_allclose(out.actions[:, 5:, :], 10.0)
        self.assertTrue(np.all((out.actions[:, 2:5, :] > 0.0) & (out.actions[:, 2:5, :] < 10.0)))

    def test_synchronous_policy_session_passes_leftover_to_rtc(self) -> None:
        model = _NativeRTCVLA(horizon=8, dim=2)
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy(
                {
                    "model": {},
                    "runtime": {"device": "cpu"},
                    "inference": {
                        "execute_steps": 4,
                        "rtc": {
                            "enabled": True,
                            "mode": "auto",
                            "inference_delay": 1,
                            "execution_horizon": 4,
                            "async_execution": False,
                        },
                    },
                }
            )
        session = policy.create_session()
        self.assertIsInstance(session, PolicySession)
        for _ in range(4):
            session.act(_obs())
        self.assertEqual(model.call_count, 1)
        self.assertIsNone(model.received_rtc[0])

        # 5th step triggers second chunk with 4 leftover steps from chunk 1!
        action5 = session.act(_obs())
        self.assertEqual(model.call_count, 2)
        rtc_req = model.received_rtc[1]
        self.assertIsNotNone(rtc_req)
        self.assertEqual(rtc_req.mode, "prefix")
        self.assertEqual(rtc_req.prefix_actions.shape, (1, 4, 2))
        np.testing.assert_allclose(action5, np.ones((1, 2), dtype=np.float32))

    def test_async_policy_session_overlaps_inference_and_aligns_delay(self) -> None:
        started_bg = threading.Event()
        release_bg = threading.Event()

        class ControlledAsyncVLA(_NativeRTCVLA):
            def predict_action_chunk(self, observation, options):
                if self.call_count >= 1:
                    started_bg.set()
                    assert release_bg.wait(timeout=2.0)
                return super().predict_action_chunk(observation, options)

        model = ControlledAsyncVLA(horizon=10, dim=2)
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy(
                {
                    "model": {},
                    "runtime": {"device": "cpu"},
                    "inference": {
                        "execute_steps": 5,
                        "rtc": {
                            "enabled": True,
                            "mode": "prefix",
                            "inference_delay": 2,
                            "execution_horizon": 5,
                            "async_execution": True,
                        },
                    },
                }
            )
        with policy.create_session() as session:
            self.assertIsInstance(session, AsyncPolicySession)
            # Consume steps 0..4 (at remaining=5, prefetch triggers in background!)
            collected = []
            for _ in range(5):
                collected.append(session.act(_obs())[0, 0])
            self.assertTrue(started_bg.wait(timeout=2.0))
            # While background chunk 2 is STILL blocked, act() must return immediately from chunk 1!
            t0 = time.perf_counter()
            step5 = session.act(_obs())[0, 0]
            step6 = session.act(_obs())[0, 0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 50.0)
            self.assertEqual(step5, 1.0)
            self.assertEqual(step6, 1.0)

            # Release background chunk 2; next act() harvests and merges it cleanly.
            release_bg.set()
            time.sleep(0.05)
            step7 = session.act(_obs())[0, 0]
            self.assertEqual(step7, 2.0)
            self.assertGreaterEqual(session.stats["async_merges"], 1)

    def test_openpi_adapter_and_metadata_support_rtc_payload(self) -> None:
        model = _NativeRTCVLA(horizon=6, dim=2)
        model._spec = PolicySpec(
            "pi05", "pi05-pytorch", ("base", "left_wrist", "right_wrist"), 2, 2, 6, (8, 8)
        )
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy({"model": {}, "runtime": {"device": "cpu"}})
        meta = build_openpi_metadata(policy)
        self.assertTrue(meta["supports_rtc"])
        adapter = NexusOpenPiPolicy(policy, default_prompt="pick")
        wire_obs = {
            "images": {
                "top_camera": np.zeros((8, 8, 3), dtype=np.uint8),
                "left_camera": np.zeros((8, 8, 3), dtype=np.uint8),
                "right_camera": np.zeros((8, 8, 3), dtype=np.uint8),
            },
            "state": np.zeros((2,), dtype=np.float32),
            "rtc": {
                "mode": "prefix",
                "prefix_actions": np.full((4, 2), 7.0, dtype=np.float32),
                "inference_delay": 2,
            },
        }
        res = adapter.infer(wire_obs)
        self.assertEqual(res["actions"].shape, (6, 2))
        np.testing.assert_allclose(res["actions"][:2], 7.0)
        np.testing.assert_allclose(res["actions"][2:], 1.0)

    def test_async_session_ramp_trajectory_has_no_off_by_one_tick(self) -> None:
        """Regression for Finding #1 & #15: ramp policy [t, t+1, ...] must never repeat a tick."""
        gate = threading.Event()
        gate.set()

        class RampVLA(_NativeRTCVLA):
            def predict_action_chunk(self, observation, options):
                assert gate.wait(timeout=2.0)
                self.call_count += 1
                self.received_rtc.append(options.rtc)
                t0 = float(observation.state[0, 0])
                seq = t0 + np.arange(self._spec.action_horizon, dtype=np.float32)
                actions = np.broadcast_to(
                    seq[None, :, None],
                    (observation.batch_size, self._spec.action_horizon, self._spec.action_dim),
                ).copy()
                return PolicyOutput(actions=actions)

        for delayed in (False, True):
            model = RampVLA(horizon=4, dim=1)
            with patch("dobot_nexus.inference.policy.build_model", return_value=model):
                policy = InferencePolicy(
                    {
                        "model": {},
                        "runtime": {"device": "cpu"},
                        "inference": {
                            "execute_steps": 2,
                            "seed": None,
                            "rtc": {
                                "enabled": True,
                                "mode": "prefix",
                                "inference_delay": 1,
                                "execution_horizon": 2,
                                "async_execution": True,
                            },
                        },
                    }
                )
            with policy.create_session() as session:
                outputs = []
                for tick in range(6):
                    if delayed and tick == 1:
                        gate.clear()
                    obs_t = {
                        "images": {"base": np.zeros((8, 8, 3), dtype=np.uint8)},
                        "state": np.array([float(tick)], dtype=np.float32),
                        "prompt": "ramp",
                    }
                    act_t = float(session.act(obs_t)[0, 0])
                    outputs.append(act_t)
                    if not delayed:
                        time.sleep(0.02)
                    elif tick == 2:
                        gate.set()
                        time.sleep(0.02)
                self.assertEqual(outputs, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
                self.assertGreaterEqual(session.stats["chunks_predicted"], 2)

    def test_sessions_respect_valid_mask_and_one_step_leftover_delay(self) -> None:
        """Regression for Findings #2 and #7."""
        block_bg = threading.Event()

        class MaskedVLA(_NativeRTCVLA):
            def predict_action_chunk(self, observation, options):
                self.call_count += 1
                self.received_rtc.append(options.rtc)
                if self.call_count == 2:
                    # Simulate slow prefetch that returns after step 1 is consumed
                    block_bg.wait(timeout=0.05)
                actions = np.array([[[10.0], [20.0], [-999.0], [-999.0]]], dtype=np.float32)
                if self.call_count >= 2:
                    actions = np.array([[[20.0], [30.0], [40.0], [-999.0]]], dtype=np.float32)
                valid_mask = np.array([[True, True, self.call_count >= 2, False]], dtype=np.bool_)
                return PolicyOutput(actions=actions, valid_mask=valid_mask)

        model = MaskedVLA(horizon=4, dim=1)
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy(
                {
                    "model": {},
                    "runtime": {"device": "cpu"},
                    "inference": {
                        "execute_steps": 3,
                        "rtc": {
                            "enabled": True,
                            "mode": "prefix",
                            "inference_delay": 1,
                            "execution_horizon": 2,
                            "async_execution": True,
                        },
                    },
                }
            )
        with policy.create_session() as session:
            # Chunk 1 has only 2 valid steps (10.0, 20.0); masked -999.0 must NEVER be returned!
            a0 = float(session.act(_obs(dim=1))[0, 0])
            a1 = float(session.act(_obs(dim=1))[0, 0])
            block_bg.set()
            a2 = float(session.act(_obs(dim=1))[0, 0])
            self.assertEqual([a0, a1], [10.0, 20.0])
            self.assertNotEqual(a2, -999.0)

        # Finding #7: leftover_len == 1 with inference_delay == 1 must keep inference_delay == 1.
        sync_model = _NativeRTCVLA(horizon=5, dim=2)
        with patch("dobot_nexus.inference.policy.build_model", return_value=sync_model):
            sync_policy = InferencePolicy(
                {
                    "model": {},
                    "runtime": {"device": "cpu"},
                    "inference": {
                        "execute_steps": 4,
                        "rtc": {
                            "enabled": True,
                            "mode": "prefix",
                            "inference_delay": 1,
                            "execution_horizon": 2,
                            "async_execution": False,
                        },
                    },
                }
            )
        sync_sess = sync_policy.create_session()
        for _ in range(5):
            sync_sess.act(_obs())
        self.assertEqual(sync_model.received_rtc[-1].prefix_actions.shape, (1, 1, 2))
        self.assertEqual(sync_model.received_rtc[-1].inference_delay, 1)

    def test_memory_observation_preserved_in_async_prefetch_and_seed_none_respected(self) -> None:
        """Regression for Findings #3 and #8."""
        from dobot_nexus.modules.memory.types import MemoryObservationBatch, MemorySnapshot

        seen_obs: list[ObservationBatch] = []
        seen_seeds: list[int | None] = []

        class MemoryCheckVLA(_NativeRTCVLA):
            def predict_action_chunk(self, observation, options):
                seen_obs.append(observation)
                seen_seeds.append(options.seed)
                return super().predict_action_chunk(observation, options)

        model = MemoryCheckVLA(horizon=4, dim=2)
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy(
                {
                    "model": {},
                    "runtime": {"device": "cpu"},
                    "inference": {
                        "seed": 42,
                        "execute_steps": 2,
                        "rtc": {
                            "enabled": True,
                            "mode": "prefix",
                            "inference_delay": 1,
                            "execution_horizon": 2,
                            "async_execution": True,
                        },
                    },
                }
            )
        # Finding #8: omitted options uses configured seed=42; explicit seed=None passes None!
        policy.predict_chunk(_obs())
        policy.predict_chunk(_obs(), SamplingOptions(seed=None))
        self.assertEqual(seen_seeds[:2], [42, None])

        # Finding #3: MemoryObservationBatch subclass and its MemorySnapshot survive prefetch!
        snap = MemorySnapshot(
            features=np.ones((1, 16, 4), dtype=np.float32),
            positions=np.zeros((1, 16, 2), dtype=np.float32),
            mask=np.ones((1, 16), dtype=np.bool_),
        )
        mem_obs = MemoryObservationBatch(
            images={"base": np.zeros((1, 8, 8, 3), dtype=np.uint8)},
            state=np.zeros((1, 2), dtype=np.float32),
            prompt=["mem task"],
            memory=snap,
        )
        seen_obs.clear()
        with policy.create_session() as session:
            session.act(mem_obs)
            session.act(mem_obs)
            time.sleep(0.03)
            session.act(mem_obs)
        self.assertGreaterEqual(len(seen_obs), 2)
        for item in seen_obs:
            self.assertIsInstance(item, MemoryObservationBatch)
            self.assertIsNotNone(item.memory)
            np.testing.assert_allclose(item.memory.features, 1.0)

    def test_http_server_closing_session_does_not_stall_other_sessions(self) -> None:
        """Regression for Finding #13: closing an AsyncPolicySession releases server lock first."""
        try:
            from fastapi.testclient import TestClient  # noqa: F401
        except ImportError:
            self.skipTest("fastapi/httpx not installed")
        from dobot_nexus.inference.server import create_app

        bg_started = threading.Event()
        bg_release = threading.Event()

        class SlowWorkerVLA(_NativeRTCVLA):
            def predict_action_chunk(self, observation, options):
                if options.rtc is not None:
                    bg_started.set()
                    bg_release.wait(timeout=2.0)
                return super().predict_action_chunk(observation, options)

        model = SlowWorkerVLA(horizon=6, dim=2)
        with patch("dobot_nexus.inference.policy.build_model", return_value=model):
            policy = InferencePolicy(
                {
                    "model": {},
                    "runtime": {"device": "cpu"},
                    "inference": {
                        "execute_steps": 3,
                        "rtc": {
                            "enabled": True,
                            "mode": "prefix",
                            "inference_delay": 1,
                            "execution_horizon": 3,
                            "async_execution": True,
                        },
                    },
                }
            )
        token = "t" * 32
        app = create_app(policy, token=token)
        from fastapi.testclient import TestClient

        client = TestClient(app)
        headers = {"Authorization": f"Bearer {token}"}
        s1 = client.post("/sessions", headers=headers).json()["session_id"]
        s2 = client.post("/sessions", headers=headers).json()["session_id"]
        json_obs = {
            "images": {"base": np.zeros((8, 8, 3), dtype=np.uint8).tolist()},
            "state": [0.0, 0.0],
            "prompt": "serve",
        }
        # Warm session 2 so it has buffered actions ready without needing policy._lock.
        client.post("/act", json={"session_id": s2, "observation": json_obs}, headers=headers)
        # Trigger background prefetch on session 1 (blocks on bg_release).
        for _ in range(3):
            client.post("/act", json={"session_id": s1, "observation": json_obs}, headers=headers)
        self.assertTrue(bg_started.wait(timeout=2.0))

        # Delete session 1 in a background client thread while its worker is blocked.
        delete_done = threading.Event()

        def _delete_s1():
            resp = client.delete(f"/sessions/{s1}", headers=headers)
            assert resp.status_code == 200
            delete_done.set()

        deleter = threading.Thread(target=_delete_s1)
        deleter.start()
        time.sleep(0.03)
        # Session 2 /act must NOT be blocked by session 1's close()!
        t0 = time.perf_counter()
        r2 = client.post("/act", json={"session_id": s2, "observation": json_obs}, headers=headers)
        act_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(r2.status_code, 200)
        self.assertLess(act_ms, 200.0)
        bg_release.set()
        deleter.join(timeout=2.0)
        self.assertTrue(delete_done.is_set())

    def test_bctrainer_grad_accum_normalizes_by_effective_batch_valid_tokens(self) -> None:
        """Regression for Finding #11: unequal microbatch valid tokens match combined batch."""
        import tempfile

        from dobot_nexus.core.config import _wrap
        from dobot_nexus.training import BCTrainer

        class _PartitionModel(_BlackBoxVLA):
            def __init__(self) -> None:
                super().__init__(horizon=4, dim=1)
                self.weight = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

            @classmethod
            def from_config(cls, config, *, mode: str):
                return cls()

            def build_train_dataloader(self, config):
                # Microbatch 0: 8 valid tokens @ 1.0; Microbatch 1: 2 valid tokens @ 3.0.
                # Loss at w=0: (8*1 + 2*9)/10 = 2.6; exact grad: (-16 + -12)/10 = -2.8.
                mb0 = {
                    "target": torch.tensor(1.0),
                    "valid": torch.tensor(8.0),
                    "total": torch.tensor(8.0),
                }
                mb1 = {
                    "target": torch.tensor(3.0),
                    "valid": torch.tensor(2.0),
                    "total": torch.tensor(8.0),
                }
                return [mb0, mb1]

            def training_step(self, batch):
                loss = (self.weight - batch["target"]).square()
                return TrainOutput(
                    loss=loss,
                    metrics={"bc_loss": loss.detach(), "flow_loss": loss.detach()},
                    aux={
                        "loss_valid_tokens": batch["valid"],
                        "loss_total_tokens": batch["total"],
                    },
                )

            @property
            def policy_spec(self) -> PolicySpec:
                return self._spec

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _wrap(
                {
                    "schema_version": 1,
                    "task": "train",
                    "exp": {"name": "part_test", "output_dir": tmp, "seed": 0},
                    "model": {
                        "target": "stub:Part",
                        "state_dim": 1,
                        "action_dim": 1,
                        "action_horizon": 4,
                    },
                    "data": {"batch_size": 2},
                    "runtime": {"launcher": "local", "device": "cpu", "precision": "fp32"},
                    "optim": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0},
                    "scheduler": {"name": "constant"},
                    "train": {
                        "max_steps": 1,
                        "grad_accum_steps": 2,
                        "grad_clip_norm": 100.0,
                        "log_every": 1,
                        "save_every": 10,
                        "resume_limit": 0,
                    },
                    "tracking": {
                        "tensorboard": {"enabled": False},
                        "wandb": {"enabled": False},
                    },
                }
            )
            with patch(
                "dobot_nexus.training.bc_trainer.build_model", return_value=_PartitionModel()
            ):
                trainer = BCTrainer(cfg)
                trainer.artifacts.save = lambda **_kw: tmp
                res = trainer.run()
            # Effective loss must be 2.6 (NOT naive (1.0 + 9.0)/2 = 5.0),
            # and grad_norm must be |-2.8| = 2.8 (NOT |(-2 + -6)/2| = 4.0)!
            self.assertAlmostEqual(res.metrics["loss"], 2.6, places=5)
            self.assertAlmostEqual(res.metrics["grad_norm"], 2.8, places=5)


if __name__ == "__main__":
    unittest.main()
