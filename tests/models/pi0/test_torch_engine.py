import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from dobot_nexus.core.contracts import PolicyOutput, SamplingOptions
from dobot_nexus.models.pi0.engine import TorchPi0Engine
from dobot_nexus.models.pi0.memory.torch import install_memory
from dobot_nexus.models.pi0.modeling_pi0 import Pi0Model
from dobot_nexus.modules.serving.sampler_engine import _autocast_signature, _signature
from tests.models.pi0.fixtures import small_backbone


class TorchPi0EngineTest(unittest.TestCase):
    def core_inputs(self, width=8):
        with small_backbone(width) as source:
            cfg = source.Pi0Config(pi05=False, dtype="float32", action_dim=4,
                                   action_horizon=4, max_token_len=4)
            return cfg.create().eval(), cfg.fake_obs(), torch.randn_like(cfg.fake_act())

    def test_guided_requires_frozen_parameters(self):
        core, obs, noise = self.core_inputs()
        engine = TorchPi0Engine(core)
        with self.assertRaisesRegex(RuntimeError, "requires frozen inference parameters"):
            engine.sample_actions(obs, noise=noise, rtc_guided_target=noise)

    @torch.inference_mode()
    def test_step_cache_parity(self):
        core, obs, noise = self.core_inputs(1024)
        engine = TorchPi0Engine(core)
        prefix = torch.randn_like(noise)[:, :2]
        for variant in ("bc", "rtc1", "rtc2", "memory"):
            with self.subTest(variant=variant):
                kwargs, baseline = {}, {}
                if variant.startswith("rtc"):
                    delay = int(variant[-1])
                    mask = torch.arange(4)[None] < delay
                    kwargs.update(prefix_actions=prefix, rtc_prefix_mask=mask)
                    baseline.update(prefix_actions=prefix, inference_delay=delay)
                if variant == "memory":
                    install_memory(core, torch.float32)
                    history = (torch.randn(1, 2, 2048), torch.randn(1, 2, 768),
                               torch.ones(1, 2, dtype=torch.bool))
                    kwargs.update(memory_inputs=history, _cache_memory=True)
                    baseline.update(memory_inputs=history)
                inputs = (obs, noise, kwargs)
                cache = engine._prepare_step_cache(
                    inputs, 3, has_rtc_mask="rtc_prefix_mask" in kwargs, rtc_clean_time=0.25
                )
                expected = core.sample_actions(obs, noise=noise, num_steps=3, rtc_clean_time=0.25,
                                               **baseline)
                actual = engine._sample(inputs, 3, cache, rtc_clean_time=0.25)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_compile_regions_refresh_inputs(self):
        core, obs, noise = self.core_inputs()
        engine = TorchPi0Engine(core, compile=True)
        compile_fn = torch.compile

        def eager(fn, *, options, **kwargs):
            return compile_fn(fn, backend="eager", **kwargs)

        with mock.patch("torch.compile", side_effect=eager) as compiler:
            for value in (1, 2):
                obs.state.fill_(value)
                actual = engine.sample_actions(obs, num_steps=2, noise=noise * value)
                expected = core.sample_actions(obs, num_steps=2, noise=noise * value)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual([call.args[0] for call in compiler.call_args_list],
                             [core.build_prefix_cache, core.run_suffix])

    def test_delays_share_graph_signature(self):
        core, obs, noise = self.core_inputs()
        engine = TorchPi0Engine(core, compile=True)
        keys = []
        with mock.patch.object(engine, "_sample") as sample:
            for delay in (1, 3):
                engine.sample_actions(obs, num_steps=2, noise=noise, prefix_actions=noise,
                                      inference_delay=delay, rtc_clean_time=0.25)
                inputs, steps = sample.call_args.args
                self.assertEqual(inputs[2]["rtc_prefix_mask"].sum().item(), delay)
                key = engine._graph_key(inputs, steps, sample.call_args.kwargs["rtc_clean_time"])
                self.assertEqual(key, (2, 0.25, _signature(inputs), _autocast_signature("cpu")))
                keys.append(key)
        self.assertEqual(*keys)

    def test_model_lifecycle_and_timing(self):
        core, obs, noise = self.core_inputs()
        model = Pi0Model.__new__(Pi0Model)
        torch.nn.Module.__init__(model)
        model.core_model, model.mode = core, "infer"
        model.core_source = SimpleNamespace(core_dir="tiny", revision="test", embedded=True)
        model.pi0_config = SimpleNamespace(torch_dtype=torch.float32, autocast="off",
            torch_compile=False, cuda_graph=False, torch_compile_mode="default",
            torch_compile_preserve_precision=True, cuda_graph_max_entries=2)
        model.adapter = SimpleNamespace(
            decode_actions=lambda actions, aux: PolicyOutput(actions.numpy()))
        encoded = SimpleNamespace(observation=obs, raw_state=obs.state)
        with mock.patch.object(model, "_prepare_sampling_inputs", return_value=(encoded, None,
                                                                               noise)):
            for reset in (lambda: model.to("cpu"), lambda: model.train(True),
                          lambda: model.load_state_dict(model.state_dict())):
                self.assertFalse(model.inference_metadata["cuda_graph"])
                output = model.predict_action_chunk(obs, SamplingOptions(num_steps=1))
                self.assertLessEqual(output.timing["model_ms"], output.timing["total_ms"])
                self.assertEqual(model.inference_metadata["cuda_graph_entries"], 0)
                engine = model.torch_engine
                with mock.patch.object(engine, "clear") as clear:
                    reset()
                    clear.assert_called_once()
                self.assertIs(model.torch_engine, engine)
