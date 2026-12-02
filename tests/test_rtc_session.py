from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import patch

import numpy as np
import torch

from dobot_nexus.core.config import _wrap
from dobot_nexus.core.contracts import (
    PolicyOutput,
    PolicySpec,
    RTCGuidanceOptions,
    SamplingOptions,
    TrainOutput,
)
from dobot_nexus.inference import AsyncPolicySession, InferencePolicy, PolicySession
from dobot_nexus.inference.server import create_app
from dobot_nexus.modules.serving.openpi import NexusOpenPiPolicy, build_openpi_metadata
from dobot_nexus.training import BCTrainer
from tests.fakes import DummyVLAModule


def observation():
    return {"images": {"base": np.zeros((8, 8, 3), np.uint8)}, "state": [0.0], "prompt": "pick"}


class RampModel(torch.nn.Module):
    """Each prediction starts a distinct ramp so the chunk and cursor are observable."""

    def __init__(self, modes, mask):
        super().__init__()
        self.policy_spec = PolicySpec("dummy", "test", ("base",), 1, 1, 6, (8, 8))
        self.rtc_modes = modes
        self.mask = mask
        self.requests = []

    def predict_action_chunk(self, observation, options):
        self.requests.append(options.rtc)
        horizon = self.policy_spec.action_horizon
        actions = np.arange(horizon, dtype=np.float32).reshape(1, horizon, 1)
        actions += 10 * len(self.requests)
        if options.rtc is not None:
            delay = options.rtc.inference_delay
            actions[:, :delay] = options.rtc.prefix_actions[:, :delay]
        return PolicyOutput(actions=actions, valid_mask=self.mask)


def make_policy(*, modes=("prefix", "guided"), mask=None, execute_steps=3, asynchronous=False):
    model = RampModel(modes, mask)
    config = {
        "model": {},
        "runtime": {"device": "cpu"},
        "inference": {
            "execute_steps": execute_steps,
            "rtc": {
                "enabled": True,
                "inference_delay": 1,
                "execution_horizon": 4,
                "async_execution": asynchronous,
            },
        },
    }
    with patch("dobot_nexus.inference.policy.build_model", return_value=model):
        return InferencePolicy(config)


class RTCSessionTest(unittest.TestCase):
    def test_auto_routes_to_preferred_native_mode_or_blends(self):
        prefix = np.zeros((1, 4, 1), np.float32)
        options = SamplingOptions(
            rtc=RTCGuidanceOptions(
                mode="auto",
                prefix_actions=prefix,
                inference_delay=1,
                execution_horizon=4,
            )
        )
        for modes, expected in [
            (("prefix", "guided"), "prefix"),
            (("guided",), "guided"),
            ((), "blend"),
        ]:
            with self.subTest(modes=modes):
                policy = make_policy(modes=modes)
                out = policy.predict_chunk(observation(), options)
                request = policy.model.requests[0]
                if expected == "blend":
                    self.assertIsNone(request)
                    self.assertEqual(out.aux["rtc"]["mode"], expected)
                    self.assertTrue(0 < out.actions[0, 1, 0] < 11)
                else:
                    self.assertEqual(request.mode, expected)
                self.assertEqual(out.actions[0, 0, 0], 0)
                self.assertEqual(out.actions[0, -1, 0], 15)

    def test_sync_handoff_contains_only_remaining_valid_steps(self):
        policy = make_policy(mask=np.array([[True, True, True, True, False, True]]))
        session = policy.create_session()
        self.assertIsInstance(session, PolicySession)
        actions = [session.act(observation()).item() for _ in range(4)]
        self.assertEqual(actions, [10, 11, 12, 13])
        first, second = policy.model.requests
        self.assertIsNone(first)
        self.assertEqual(second.inference_delay, 1)
        np.testing.assert_array_equal(second.prefix_actions, [[[13]]])

    def test_sync_refills_when_valid_prefix_is_shorter_than_execute_steps(self):
        policy = make_policy(mask=np.array([[True, True, False, True, True, True]]))
        session = policy.create_session()
        actions = [session.act(observation()).item() for _ in range(4)]
        self.assertEqual(actions, [10, 11, 20, 21])
        self.assertEqual(policy.model.requests, [None, None])

    def test_sync_rejects_empty_valid_prefix(self):
        session = make_policy(mask=np.zeros((1, 6), bool)).create_session()
        with self.assertRaisesRegex(ValueError, "Policy returned zero valid action steps"):
            session.act(observation())

    def test_single_step_async_session_predicts_once_per_tick(self):
        policy = make_policy(asynchronous=True, execute_steps=1)
        policy.model.policy_spec = replace(policy.spec, action_horizon=1)
        policy.rtc_config = replace(policy.rtc_config, execution_horizon=1, inference_delay=0)
        with policy.create_session() as session:
            for tick in range(1, 4):
                self.assertEqual(session.act(observation()).item(), 10 * tick)
                self.assertFalse(session.stats["pending"])
            self.assertEqual(session.stats["sync_fallbacks"], 0)
        self.assertEqual(len(policy.model.requests), 3)

    def test_async_merge_skips_ticks_consumed_during_prefetch(self):
        policy = make_policy(asynchronous=True)
        started, release = Event(), Event()
        predict = policy.model.predict_action_chunk

        def predict_after_release(obs, options):
            if options.rtc is not None:
                started.set()
                self.assertTrue(release.wait(timeout=5))
            return predict(obs, options)

        with patch.object(policy.model, "predict_action_chunk", predict_after_release):
            with policy.create_session() as session:
                self.assertIsInstance(session, AsyncPolicySession)
                try:
                    self.assertEqual(
                        [session.act(observation()).item() for _ in range(3)], [10, 11, 12]
                    )
                    self.assertTrue(started.wait(timeout=5))
                    action, remaining = session.act_with_remaining(observation())
                    self.assertEqual((action.item(), remaining), (13, 2))
                finally:
                    release.set()
                session._pending.future.result(timeout=5)
                self.assertEqual(session.act(observation()).item(), 22)
                self.assertEqual(session.stats["async_merges"], 1)
                np.testing.assert_array_equal(
                    policy.model.requests[1].prefix_actions.ravel(), [12, 13, 14, 15]
                )

    def test_openpi_metadata_and_rtc_wire_formats(self):
        policy = make_policy()
        cameras = {"top_camera": "base"}
        adapter = NexusOpenPiPolicy(policy, camera_mapping=cameras, default_prompt="pick")
        metadata = build_openpi_metadata(policy, camera_mapping=cameras)
        self.assertTrue(metadata["supports_rtc"])
        wire = {"state": [0.0], "images": {"top_camera": np.zeros((8, 8, 3), np.uint8)}}
        rtc = {"prefix_actions": [[7.0], [8.0]], "inference_delay": 2}
        for nested in (True, False):
            with self.subTest(nested=nested):
                payload = {"rtc": rtc} if nested else rtc
                actions = adapter.infer({**wire, **payload})["actions"]
                self.assertEqual(list(actions.shape), metadata["output_schema"]["actions"])
                np.testing.assert_array_equal(actions[:2], rtc["prefix_actions"])
                for invalid in (True, 1.5):
                    bad = {**rtc, "inference_delay": invalid}
                    with self.assertRaisesRegex(ValueError, "inference_delay"):
                        adapter.infer({**wire, **({"rtc": bad} if nested else bad)})

    def test_http_predict_and_buffered_act(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("FastAPI test client unavailable")
        policy = make_policy()
        obs = observation()
        obs["images"]["base"] = obs["images"]["base"].tolist()
        with TestClient(create_app(policy, token="")) as client:
            session = client.post("/sessions").json()
            request = {**session, "observation": obs}
            self.assertEqual(
                client.post("/act", json=request).json(), {"action": [[10]], "remaining_steps": 2}
            )
            chunk = client.post("/predict", json={"observation": obs}).json()["actions"]
            self.assertEqual(chunk[0][0], [20])
            self.assertEqual(client.post("/act", json=request).json()["action"], [[11]])


class PartitionModel(DummyVLAModule):
    def build_train_dataloader(self, config):
        return [
            (torch.full((3, 4), 1.5), torch.tensor(8)),
            (torch.full((1, 4), 3.5), torch.tensor(2)),
        ]

    def training_step(self, batch):
        target, valid = batch
        return TrainOutput(
            loss=(self.scale - target).square().mean(),
            aux={"loss_valid_tokens": valid, "loss_total_tokens": torch.tensor(target.numel())},
        )


class RTCTrainingTest(unittest.TestCase):
    def config(self, tmp):
        return _wrap(
            {
                "schema_version": 1,
                "task": "train",
                "exp": {"name": "rtc", "output_dir": tmp, "seed": 0},
                "model": {
                    "target": f"{__name__}:PartitionModel",
                    "state_dim": 1,
                    "action_dim": 1,
                    "action_horizon": 4,
                },
                "data": {"batch_size": 3, "drop_last": False},
                "runtime": {"launcher": "local", "device": "cpu", "precision": "fp32"},
                "optim": {"name": "adamw", "lr": 0.001, "weight_decay": 0},
                "scheduler": {"name": "constant"},
                "train": {
                    "max_steps": 1,
                    "grad_accum_steps": 2,
                    "grad_clip_norm": 100,
                    "log_every": 1,
                    "save_every": 10,
                    "resume_limit": 0,
                },
            }
        )

    def test_mixed_rank_loss_metadata_fails_before_optimizer_step(self):
        original = PartitionModel.training_step
        # Exercise each rank's view of the metadata collective.
        for local, peer in (("valid", "absent"), ("absent", "valid"),
                            ("malformed", "valid"), ("valid", "malformed")):
            def training_step(model, batch, local=local):
                output = original(model, batch)
                if local == "absent":
                    return TrainOutput(loss=output.loss)
                if local == "malformed":
                    output.aux["loss_valid_tokens"] = torch.tensor([1, 2])
                return output

            def reduce(flags, op, peer=peer):
                self.assertEqual(op, torch.distributed.ReduceOp.MAX)
                peer_flags = [peer == "absent", peer != "absent", peer == "malformed", False]
                flags.copy_(torch.maximum(flags, flags.new_tensor(peer_flags)))

            with self.subTest(local=local, peer=peer), tempfile.TemporaryDirectory() as tmp:
                trainer = BCTrainer(self.config(tmp))
                with (
                    patch.object(PartitionModel, "training_step", training_step),
                    patch.object(torch.distributed, "is_initialized", return_value=True),
                    patch.object(torch.distributed, "all_reduce", side_effect=reduce),
                    patch.object(trainer.runtime, "backward") as backward,
                    patch.object(torch.optim.AdamW, "step") as step,
                    self.assertRaisesRegex(ValueError, "every micro-step and rank"),
                ):
                    trainer.run()
                backward.assert_not_called()
                step.assert_not_called()

    def test_zero_token_window_preserves_weights(self):
        original = PartitionModel.training_step
        weights = []

        def training_step(model, batch):
            if not weights:
                weights.extend((p, p.detach().clone()) for p in model.parameters())
            output = original(model, batch)
            output.aux["loss_valid_tokens"] = 0
            return output

        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(tmp)
            config.optim.weight_decay = 0.1
            with (
                patch.object(PartitionModel, "training_step", training_step),
                patch.object(torch.optim.AdamW, "step") as step,
                self.assertRaisesRegex(ValueError, "zero valid training tokens"),
            ):
                BCTrainer(config).run()
            step.assert_not_called()
            self.assertTrue(weights)
            for parameter, initial in weights:
                self.assertTrue(torch.equal(parameter.detach(), initial))

    def test_token_metadata_presence_changes_within_window(self):
        original = PartitionModel.training_step
        for first_present in (True, False):
            presence = iter((first_present, not first_present))

            def training_step(model, batch, presence=presence):
                output = original(model, batch)
                return output if next(presence) else TrainOutput(loss=output.loss)

            with self.subTest(first_present=first_present), tempfile.TemporaryDirectory() as tmp:
                with (
                    patch.object(PartitionModel, "training_step", training_step),
                    patch.object(torch.optim.AdamW, "step") as step,
                    self.assertRaisesRegex(ValueError, "every micro-step and rank"),
                ):
                    BCTrainer(self.config(tmp)).run()
                step.assert_not_called()

    def test_accumulated_loss_and_gradient_use_valid_token_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(tmp)
            trainer = BCTrainer(config)
            with patch.object(trainer.artifacts, "save", return_value=tmp):
                metrics = trainer.run().metrics
        self.assertAlmostEqual(metrics["loss"], (8 * 1 + 2 * 9) / 10, places=5)
        self.assertAlmostEqual(metrics["grad_norm"], (8 * 2 + 2 * 6) / 10, places=5)
