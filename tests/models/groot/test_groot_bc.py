from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dobot_nexus.core.config import clone_config, load_config, save_config
from dobot_nexus.core.contracts import ObservationBatch
from dobot_nexus.models.groot.configuration_groot import GrootConfig
from dobot_nexus.models.groot.modeling_groot import GrootModel
from dobot_nexus.models.groot.torch_core.configuration import Gr00tN1d7CoreConfig
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core
from tests.models.groot.fakes import (
    ROOT,
    StubBackbone,
    StubProcessor,
    frame,
    stub_core,
    tiny_config,
)


def setUpModule():
    if os.environ.get("NEXUS_REQUIRE_GROOT_DEPS") == "1":
        required = ("diffusers", "transformers.models.qwen3_vl", "safetensors", "pyarrow")
        for module in required:
            if not find_spec(module.split(".")[0]) or not find_spec(module):
                raise AssertionError(f"NEXUS_REQUIRE_GROOT_DEPS=1 requires {module}")


class GrootBCTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = tiny_config(self.root)
        self.frame = frame()
        self.obs = ObservationBatch.from_value(
            dict(
                state=self.frame["observation.state"],
                images={"wrist": self.frame["rgb"]},
                prompt="Move",
            )
        )

    def model(self):
        torch.manual_seed(42)
        core = stub_core(Gr00tN1d7CoreConfig.from_dict(self.cfg.model))
        return GrootModel(self.cfg, mode="train", core_model=core, processor=StubProcessor())

    def test_auto_fsdp_defaults_to_bf16_only_when_enabled(self):
        self.cfg.model.precision = self.cfg.runtime.precision = "fp32"
        self.cfg.runtime.launcher = "auto"
        self.cfg.runtime.fsdp = {"enabled": "auto"}
        with patch.dict(os.environ, WORLD_SIZE="1"):
            self.assertEqual(GrootConfig.from_config(self.cfg, mode="train").torch_dtype, torch.float32)
        with patch.dict(os.environ, WORLD_SIZE="2"), self.assertRaisesRegex(
            ValueError, r"runtime\.fsdp\.param_dtype.*model\.precision"
        ):
            GrootConfig.from_config(self.cfg, mode="train")

    def test_training_rtc_rejected(self):
        self.cfg.model["rtc"] = {"enabled": True}
        with self.assertRaisesRegex(ValueError, "GR00T does not support training-time model.rtc"):
            GrootConfig.from_config(self.cfg, mode="train")

    def test_action_codec(self):
        for normalization in ("quantile", "zscore"):
            for transform in ("absolute", "delta"):
                with self.subTest(normalization=normalization, transform=transform):
                    self.cfg.data.normalization = normalization
                    self.cfg.data.transforms.action.update(type=transform, delta_mask=[True, False])
                    model = self.model()
                    batch = model.adapter.encode_train_batch(self.frame)
                    data = batch["action_input"]
                    self.assertEqual(tuple(data["state"].shape), (1, 1, 4))
                    self.assertEqual(data["embodiment_id"].tolist(), [2])
                    self.assertTrue(torch.all(data["action_mask"][..., :2] == 1))
                    self.assertTrue(torch.all(data["action_mask"][..., 2:] == 0))
                    self.assertTrue(torch.all(data["action"][..., 2:] == 0))
                    output = model.adapter.decode_actions(data["action"], aux=batch)
                    np.testing.assert_allclose(output.actions[0], self.frame["action"], atol=1e-5)

    @unittest.skipUnless(find_spec("pyarrow"), "requires PyArrow for the local v2.1 dataset")
    def test_local_episode_padding(self):
        from tests.test_inline_source import dataset

        dataset(self.root, reverse_meta=True, split=True)
        self.cfg.data.update(path=str(self.root), format_version="v2.1")
        self.cfg.data.field_mapping.update(images={"wrist": "image"}, state="state")
        self.cfg.model.update(action_horizon=3, action_dim=1, state_dim=1)
        stats = {"mean": [0], "std": [1], "q01": [0], "q99": [103]}
        Path(self.cfg.data.norm_stats_path).write_text(
            json.dumps({"norm_stats": {"state": stats, "actions": stats}})
        )
        for setting, expected in (
            ("true", [[1, 1, 0], [1, 0, 0]]),
            ("false", [[1, 1, 1], [1, 1, 1]]),
        ):
            self.cfg.data.mask_episode_padding = setting
            pipeline = self.model().adapter.pipeline
            source = pipeline.build_source()
            first, last = source[2], source[3]
            np.testing.assert_array_equal(first["action"][:, 0], [102, 103, 103])
            mask = pipeline.collate_items([first, last])["action_input"]["action_mask"]
            self.assertEqual(mask[..., 0].tolist(), expected)
            self.assertFalse(mask[..., 1:].any())
            self.assertIs(self.cfg.data.mask_episode_padding, setting == "true")

    def test_cameras_and_language_follow_the_trained_order(self):
        cfg = self.cfg
        cfg.data.field_mapping.images = {"wrist": "rgb", "base": "rgb2"}
        cfg.model.formalize_language = True
        model = self.model()
        frames = [
            dict(
                self.frame,
                rgb2=np.full((8, 8, 3), 255, dtype=np.uint8),
                task="Move!",
                action_is_pad=[False, True],
            )
        ] * 2
        with patch.object(
            model.adapter.pipeline.processor,
            "apply_chat_template",
            wraps=model.adapter.pipeline.processor.apply_chat_template,
        ) as template:
            batch = model.adapter.encode_train_batch(frames)
        for call in template.call_args_list:
            parts = call.args[0][0]["content"]
            self.assertEqual([x["type"] for x in parts], ["image", "image", "text"])
            self.assertEqual([p["image"].getpixel((0, 0))[0] for p in parts[:2]], [0, 255])
            self.assertEqual(parts[-1]["text"], "move")
        self.assertFalse(batch["action_input"]["action_mask"][:, 1].any())
        with self.assertRaisesRegex(KeyError, "base"):
            model.adapter.encode_observation(self.obs)

    def test_b300_patch_rotary_order_and_image_split(self):
        from dobot_nexus.models.groot.torch_core.qwen3_backbone import _patch_qwen3_vl_b300_nvrtc

        class Visual:
            spatial_merge_size = 2
            dtype = torch.float32
            rot_pos_emb = None

            def rotary_pos_emb(self, length):
                return torch.arange(length)[:, None]

            def __call__(self, pixels, grid_thw):
                return pixels, []

        class Model:
            get_image_features = None

            def __init__(self):
                self.visual = Visual()

        model, other = Model(), Model()
        _patch_qwen3_vl_b300_nvrtc(model)
        rotary, split = model.visual.rot_pos_emb, model.get_image_features
        _patch_qwen3_vl_b300_nvrtc(model)
        self.assertIs(model.visual.rot_pos_emb, rotary)
        self.assertIs(model.get_image_features, split)
        self.assertIsNone(other.visual.rot_pos_emb)
        self.assertIsNone(other.get_image_features)

        grid = torch.tensor([[1, 4, 2], [2, 2, 2]])
        coords = model.visual.rot_pos_emb(grid)
        self.assertEqual(coords.shape, (16, 2))
        self.assertEqual(coords[:8].tolist(), [[i, j] for i in range(4) for j in range(2)])
        splits, deep = model.get_image_features(torch.arange(4), grid)
        self.assertEqual([v.tolist() for v in splits], [[0, 1], [2, 3]])
        self.assertEqual(deep, [])

    def test_imports_without_model_extras(self):
        import subprocess
        import sys

        script = """
import sys
for pkg in ('transformers', 'diffusers', 'gr00t'):
    sys.modules[pkg] = None
import dobot_nexus
from dobot_nexus.models.groot.modeling_groot import GrootModel
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    @unittest.skipUnless(find_spec("safetensors"), "requires safetensors for shard reading")
    def test_sharded_qwen_key_mapping_layer_truncation_and_tying(self):
        from safetensors.torch import save_file

        from dobot_nexus.models.groot.training.checkpoint import load_groot_checkpoint

        with torch.device("meta"):
            core = nn.Module()
            core.action_head = nn.Linear(2, 2)
            core.backbone = nn.Module()
            qwen = core.backbone.model = nn.Module()
            qwen.model = nn.Module()
            qwen.model.visual = nn.Linear(2, 2)
            language = qwen.model.language_model = nn.Module()
            language.layers = nn.ModuleList([nn.Linear(2, 2)])
            language.embed_tokens = nn.Embedding(4, 2)
            qwen.lm_head = nn.Linear(2, 4, bias=False)
            qwen.lm_head.weight = language.embed_tokens.weight

        base = self.root / "base"
        base.mkdir()
        first = {"model.visual.weight": torch.randn(2, 2), "visual.bias": torch.randn(2)}
        second = {
            "language_model.embed_tokens.weight": torch.randn(4, 2),
            "model.language_model.layers.0.weight": torch.randn(2, 2),
            "language_model.layers.0.bias": torch.randn(2),
            "model.language_model.layers.1.weight": torch.randn(2, 2),
        }
        index = {}
        for i, shard in enumerate((first, second)):
            name = f"part-{i}.safetensors"
            index.update(dict.fromkeys(shard, name))
            save_file(shard, base / name)
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        head = self.root / "groot"
        head.mkdir()
        save_file(
            {"action_head.weight": torch.randn(2, 2), "action_head.bias": torch.randn(2)},
            head / "model.safetensors",
        )
        for config in (None, {"model_type": "qwen3_vl"}):
            if config:
                (head / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(RuntimeError, "Missing GR00T checkpoint keys"):
                load_groot_checkpoint(core, head, backbone_path=base, select_layer=1)
        (head / "config.json").write_text(json.dumps({"model_type": "Gr00tN1d7"}))
        with self.assertRaisesRegex(RuntimeError, r"layers\.1\.weight"):
            load_groot_checkpoint(core, head, backbone_path=base, select_layer=1, mode="infer")
        for path in (head / "model.safetensors", head):
            with self.subTest(checkpoint=path):
                load_groot_checkpoint(core, path, backbone_path=base, select_layer=1)
                self.assertIs(qwen.lm_head.weight, language.embed_tokens.weight)
                torch.testing.assert_close(
                    qwen.lm_head.weight, second["language_model.embed_tokens.weight"]
                )
                self.assertTrue(all(not p.is_meta for p in core.parameters()))

    def test_nan_padding_is_isolated_from_flow_loss_and_gradients(self):
        model = self.model()
        batch = model.adapter.encode_train_batch(self.frame)
        inputs = batch["action_input"]
        inputs["action_mask"][:, -1] = 0
        mask = inputs["action_mask"].bool()
        actions = inputs["action"]

        def evaluate(target):
            inputs["action"] = target.requires_grad_()
            output = model.core_model.compute_loss(
                batch["vl_input"], inputs, rng=torch.Generator().manual_seed(12)
            )
            (grad,) = torch.autograd.grad(output["loss"], target)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertFalse(grad[~mask].any())
            self.assertFalse(output["action_loss"][~mask].any())
            return output["loss"], grad

        expected = evaluate(actions.clone())
        for value in (float("nan"), float("inf")):
            actual = evaluate(actions.masked_fill(~mask, value))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "finite"):
                evaluate(actions.masked_fill(mask, value))

        pred = actions.detach().masked_fill(~mask, float("nan")).requires_grad_()
        inputs["action"] = actions
        with patch.object(model.core_model.action_head, "_velocity", return_value=pred):
            loss = model.core_model.compute_loss(batch["vl_input"], inputs)["loss"]
        (grad,) = torch.autograd.grad(loss, pred)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertFalse(grad[~mask].any())

    def test_action_encoder_selects_each_samples_embodiment(self):
        from dobot_nexus.models.groot.torch_core.embodiment_mlp import MultiEmbodimentActionEncoder

        encoder = MultiEmbodimentActionEncoder(action_dim=4, hidden_size=8, num_embodiments=3)
        actions = torch.randn(2, 3, 4)
        times = torch.tensor([10, 20])
        categories = torch.tensor([2, 0])
        actual = encoder(actions, times, categories)
        expected = torch.cat(
            [
                encoder(actions[i : i + 1], times[i : i + 1], category)
                for i, category in enumerate(categories.tolist())
            ]
        )
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertFalse(encoder.W1.W.grad[1].any())
        self.assertTrue(encoder.W1.W.grad[2].any())

    def test_bf16_compute_with_fp32_master_parameters(self):
        self.cfg.model.precision = self.cfg.runtime.precision = "bf16"
        model = self.model()
        batch = model.adapter.encode_train_batch(self.frame)
        activations = []
        denoiser = model.core_model.action_head.model
        with (
            denoiser.register_forward_hook(
                lambda module, inputs, out: activations.append(out.dtype)
            ),
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            loss = model.training_step(batch).loss
        loss.backward()
        decoder = model.core_model.action_head.action_decoder.layer1.W
        self.assertTrue(loss.isfinite())
        self.assertEqual(activations, [torch.bfloat16])
        self.assertEqual(decoder.grad.dtype, torch.float32)
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.float32})

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_native_dit_checkpointed_gradients_and_backbone_only(self):
        from safetensors.torch import save_file

        from dobot_nexus.models.groot.training.checkpoint import load_groot_checkpoint

        self.cfg.model.diffusion_model_cfg = tiny_diffusion_config()
        cfg = Gr00tN1d7CoreConfig.from_dict(self.cfg.model)
        native = Gr00tN1d7Core(cfg, backbone=StubBackbone(), attention_backend="eager")
        model = GrootModel(self.cfg, mode="train", core_model=native, processor=StubProcessor())
        batch = model.adapter.encode_train_batch([self.frame, self.frame])
        first_grad = None
        for enabled in (False, True):
            native.zero_grad()
            if enabled:
                native.gradient_checkpointing_enable()
            with patch(
                "dobot_nexus.models.groot.torch_core.dit.checkpoint",
                wraps=torch.utils.checkpoint.checkpoint,
            ) as checkpoint:
                out = native.compute_loss(
                    batch["vl_input"], batch["action_input"], rng=torch.Generator().manual_seed(9)
                )
                out["loss"].backward()
                self.assertEqual(checkpoint.call_count, 3 if enabled else 0)
            grad = native.action_head.model.transformer_blocks[0].attn1.to_q.weight.grad
            if enabled:
                torch.testing.assert_close(grad, first_grad)
            else:
                first_grad = grad.clone()
        native.gradient_checkpointing_disable()
        self.assertFalse(native.action_head.model.gradient_checkpointing)
        self.assertTrue(native.action_head.model.transformer_blocks[0].force_math_sdpa)
        file = self.root / "model.safetensors"
        save_file({"backbone.embed.weight": native.backbone.embed.weight}, file)
        with torch.device("meta"):
            restored = Gr00tN1d7Core(cfg, backbone=StubBackbone())
        with self.assertRaisesRegex(RuntimeError, "Missing GR00T checkpoint keys"):
            load_groot_checkpoint(restored, file)
        load_groot_checkpoint(restored, file, init_from_backbone_only=True)
        self.assertTrue(all(p.isfinite().all() and not p.is_meta for p in restored.parameters()))
        torch.testing.assert_close(native.backbone.embed.weight, restored.backbone.embed.weight)
        self.assertTrue(torch.all(restored.action_head.state_encoder.layer1.b == 0))

    @unittest.skipUnless(
        find_spec("transformers") and find_spec("transformers.models.qwen3_vl"),
        "requires the GR00T Qwen3-VL environment",
    )
    def test_qwen_backbone_truncates_decoder_layers(self):
        from dobot_nexus.models.groot.torch_core.qwen3_backbone import Qwen3Backbone

        backbone = Qwen3Backbone(
            backbone_config={
                "text_config": dict(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=3,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                ),
                "vision_config": dict(
                    depth=1,
                    hidden_size=16,
                    intermediate_size=32,
                    num_heads=2,
                    out_hidden_size=16,
                    deepstack_visual_indexes=[],
                ),
            },
            select_layer=1,
        )
        self.assertEqual(len(backbone.model.language_model.layers), 1)
        self.assertEqual(backbone.backbone_config_dict()["text_config"]["num_hidden_layers"], 1)

    def test_trainer_exports_offline_session_and_inheritable_codec(self):
        from dobot_nexus.core.artifacts import load_manifest
        from dobot_nexus.inference import InferencePolicy
        from dobot_nexus.training.bc_trainer import BCTrainer

        self.cfg.data.transforms.action.update(type="delta", delta_mask=[True, False])
        checkpoint = self.root / "base.pt"
        initial = self.model().core_model.state_dict()
        torch.save(initial, checkpoint)
        self.cfg.model.checkpoint = str(checkpoint)
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=StubProcessor(),
            ) as processor,
            patch(
                "dobot_nexus.models.groot.data.pipeline.GrootPipeline.build_source",
                return_value=[self.frame],
            ),
        ):
            artifact = Path(BCTrainer(self.cfg).run().checkpoint)
            manifest = load_manifest(artifact)
            self.assertEqual(manifest["schema_version"], 2)
            for name in (
                "weights",
                "processor_config",
                "groot_config",
                "backbone_config",
                "norm_stats",
            ):
                self.assertTrue((artifact / manifest["files"][name]).is_file(), name)
            checkpoint.unlink()
            Path(self.cfg.data.norm_stats_path).unlink()
            infer = load_config(
                ROOT / "examples/configs/infer/groot.yaml",
                [
                    f"model.artifact={artifact}",
                    "runtime.device=cpu",
                    "model.precision=fp32",
                    "inference.execute_steps=2",
                ],
            )
            policy = InferencePolicy(infer)
            processor.assert_called_with(artifact / "deployment/processor", True)
            key = "action_head.action_decoder.layer2.b"
            self.assertFalse(torch.equal(policy.model.core_model.state_dict()[key], initial[key]))
            action = policy.create_session().act(self.obs)
            self.assertEqual(action.shape, (1, 2))
            self.assertTrue(np.isfinite(action).all())

            transfer = clone_config(self.cfg)
            transfer.data.norm_stats_path = str(artifact / manifest["files"]["norm_stats"])
            transfer.model.checkpoint = str(artifact / "deployment")
            reloaded = GrootModel.from_config(transfer, mode="train")
            torch.testing.assert_close(
                reloaded.core_model.state_dict(), policy.model.core_model.state_dict()
            )

        overrides = [f"model.checkpoint={artifact}"]
        stock = load_config("groot", overrides, expected_task="train")
        resumed = copy.deepcopy(stock)
        resumed.train.resume_from = str(artifact)
        resolved = GrootConfig.from_config(resumed, mode="train")
        self.assertEqual(resolved.action_horizon, 2)
        self.assertEqual(resumed.data.transforms.action.type, "delta")
        explicit = load_config(
            "groot", overrides + ["model.action_horizon=40"], expected_task="train"
        )
        with self.assertRaisesRegex(ValueError, "action_horizon.*allow_artifact_codec_override"):
            GrootConfig.from_config(explicit, mode="train")

        sidecar = artifact / "config_resolved.yaml"
        saved = load_config(sidecar)
        saved.model.embodiment_id += 1
        save_config(saved, sidecar)
        for cfg, mode in ((stock, "train"), (infer, "infer")):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "embodiment_id"):
                GrootConfig.from_config(cfg, mode=mode)


def tiny_diffusion_config():
    return dict(
        num_layers=3,
        num_attention_heads=2,
        attention_head_dim=4,
        output_dim=8,
        dropout=0.0,
        interleave_self_attention=True,
        positional_embeddings=None,
    )
