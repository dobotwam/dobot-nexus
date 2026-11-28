from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dobot_nexus.core.config import load_config
from dobot_nexus.core.contracts import ObservationBatch, SamplingOptions
from dobot_nexus.models.groot.configuration_groot import GrootConfig
from dobot_nexus.models.groot.modeling_groot import GrootModel
from dobot_nexus.models.groot.torch_core.configuration import Gr00tN1d7CoreConfig
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core

ROOT = Path(__file__).resolve().parents[3]


def setUpModule():
    if os.environ.get("NEXUS_REQUIRE_GROOT_DEPS") == "1":
        required = ("diffusers", "transformers.models.qwen3_vl", "safetensors", "pyarrow")
        for module in required:
            if not find_spec(module.split(".")[0]) or not find_spec(module):
                raise AssertionError(f"NEXUS_REQUIRE_GROOT_DEPS=1 requires {module}")


class StubBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(4, 8)

    def forward(self, inputs):
        return {
            "backbone_features": self.embed(inputs["input_ids"]),
            "backbone_attention_mask": inputs["attention_mask"].bool(),
            "image_mask": inputs["input_ids"] == 1,
        }

    def backbone_config_dict(self):
        return {"model_type": "test", "text_config": {"hidden_size": 8}}


class StubDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        return self.proj(hidden_states + encoder_hidden_states.mean(1, keepdim=True))


class StubProcessor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(padding_side="right")

    def apply_chat_template(self, conversation, **kwargs):
        return conversation[0]["content"][-1]["text"]

    def __call__(self, text, images, **kwargs):
        words = [prompt.split() for prompt in text]
        length = max(map(len, words))
        ids = torch.tensor(
            [[0] * (length - len(row)) + [1, 2] + [3] * (len(row) - 1) for row in words]
        )
        return dict(
            input_ids=ids,
            attention_mask=(ids != 0).long(),
            pixel_values=torch.zeros(len(images), 8),
            image_grid_thw=torch.ones(len(images), 3, dtype=torch.long),
        )

    def save_pretrained(self, root):
        (root / "processor_config.json").write_text("{}")


def stub_core(config, **kwargs):
    return Gr00tN1d7Core(config, backbone=StubBackbone(), denoiser=StubDenoiser())


class GrootBCTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = load_config(ROOT / "examples/configs/train/groot.yaml")
        self.cfg.model.update(
            state_dim=2,
            action_dim=2,
            action_horizon=2,
            image_size=[8, 8],
            max_state_dim=4,
            max_action_dim=4,
            hidden_size=8,
            input_embedding_dim=8,
            backbone_embedding_dim=8,
            max_num_embodiments=3,
            embodiment_tag="LIBERO_SIM",
            precision="fp32",
            state_history_length=1,
            checkpoint=None,
        )
        self.cfg.runtime.precision = "fp32"
        self.cfg.train.update(gradient_checkpointing=False, resume_limit=0)
        self.cfg.data.field_mapping.images = {"wrist": "rgb"}
        self.cfg.data.norm_stats_path = str(self.root / "stats.json")
        stats = dict(mean=[1, 2], std=[2, 4], q01=[-1, -2], q99=[3, 6])
        Path(self.cfg.data.norm_stats_path).write_text(
            json.dumps({"norm_stats": {"state": stats, "actions": stats}})
        )
        self.frame = {
            "observation.state": np.array([1.0, 2.0]),
            "rgb": np.zeros((8, 8, 3), "uint8"),
            "action": np.array([[1.0, 3.0], [2.0, 3.0]]),
            "task": "Move",
        }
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

    def test_category_specific_linear_grouping_matches_batched_weights_and_gradients(self):
        from dobot_nexus.models.groot.torch_core.embodiment_mlp import CategorySpecificLinear

        layer = CategorySpecificLinear(4, 5, 7).double()
        x = torch.randn(6, 3, 5, dtype=torch.float64, requires_grad=True)
        upstream = torch.randn(6, 3, 7, dtype=torch.float64)
        saved_shapes = []

        def record_shape(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor.detach()

        for ids in (torch.full((6,), 2), torch.tensor([1, 2, 1, 0, 2, 1])):
            with torch.autograd.graph.saved_tensors_hooks(record_shape, lambda tensor: tensor):
                value = layer(x, ids)
            self.assertNotIn((len(ids), 5, 7), saved_shapes)
            reference = torch.bmm(x, layer.W[ids]) + layer.b[ids].unsqueeze(1)
            torch.testing.assert_close(value, reference)
            inputs = (x, layer.W, layer.b)
            for actual, expected in zip(
                torch.autograd.grad(value, inputs, upstream),
                torch.autograd.grad(reference, inputs, upstream),
                strict=True,
            ):
                torch.testing.assert_close(actual, expected)

    def test_uniform_projector_needs_no_tensor_to_host_reads(self):
        model = self.model().eval()
        batch = model.adapter.encode_train_batch([self.frame, self.frame])
        vl, inputs = batch["vl_input"], batch["action_input"]
        observation = model.adapter.move_encoded(model.adapter.encode_observation(self.obs), "cpu")
        self.assertIs(type(inputs["embodiment_index"]), int)
        self.assertEqual(observation.action_input["embodiment_index"], 2)
        self.assertTrue(torch.all(inputs["embodiment_id"] == inputs["embodiment_index"]))
        ids_only = {k: v for k, v in inputs.items() if k != "embodiment_index"}

        def predict_and_train(action_input):
            pred = model.core_model.sample_actions(
                vl, action_input, num_steps=4, rng=torch.Generator().manual_seed(2)
            )["action_pred"]
            loss = model.core_model.compute_loss(
                vl, action_input, rng=torch.Generator().manual_seed(3)
            )["loss"]
            return pred, loss

        expected = predict_and_train(ids_only)
        with (
            patch.object(torch.Tensor, "tolist", side_effect=AssertionError("tensor.tolist")),
            patch.object(torch.Tensor, "item", side_effect=AssertionError("tensor.item")),
            patch.object(torch, "unique", side_effect=AssertionError("tensor grouping")),
        ):
            actual = predict_and_train(inputs)
        torch.testing.assert_close(actual, expected)

    def test_native_checkpoint_language_preprocessing(self):
        from dobot_nexus.models.groot.data.pipeline import GrootPipeline

        (self.root / "config.json").write_text(
            json.dumps({"model_type": "Gr00tN1d7", "formalize_language": True})
        )
        cfg = load_config(
            ROOT / "examples/configs/train/groot.yaml", overrides=[f"model.checkpoint={self.root}"]
        )
        native = GrootConfig.from_config(cfg, mode="train")
        self.assertEqual((native.embodiment_tag, native.embodiment_id), ("new_embodiment", 10))
        pipeline = GrootPipeline(cfg, native, processor=StubProcessor())
        self.assertEqual(pipeline.normalization, "quantile")
        cfg.model.pop("formalize_language", None)
        self.assertIs(GrootConfig.from_config(cfg, mode="train").formalize_language, True)
        for value, expected in ((None, True), ("false", False), (True, True)):
            cfg.model.formalize_language = value
            self.assertIs(GrootConfig.from_config(cfg, mode="train").formalize_language, expected)

    def test_nested_attention_booleans(self):
        flags = (
            "interleave_self_attention",
            "attention_bias",
            "upcast_attention",
            "norm_elementwise_affine",
            "final_dropout",
            "ff_bias",
            "attention_out_bias",
        )
        for section in ("diffusion_model_cfg", "vl_self_attention_cfg"):
            self.cfg.model[section] = dict.fromkeys(flags, "FaLsE")
            config = GrootConfig.from_config(self.cfg, mode="train")
            self.assertTrue(all(getattr(config, section)[key] is False for key in flags))
            self.cfg.model[section]["attention_bias"] = "yes"
            with self.assertRaisesRegex(ValueError, f"{section}.attention_bias"):
                GrootConfig.from_config(self.cfg, mode="train")
            self.cfg.model.pop(section)

    def test_direct_weight_file_config_and_shard_validation(self):
        for field, name, payload in (
            ("checkpoint", "weights.pt", {"model_type": "Gr00tN1d7", "select_layer": 5}),
            (
                "backbone_path",
                "model.safetensors",
                {"model_type": "qwen3_vl", "text_config": {"hidden_size": 8}},
            ),
        ):
            folder = self.root / field
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps(payload))
            path = folder / name
            path.touch()
            self.cfg.model[field] = str(path)
            cfg = GrootConfig.from_config(self.cfg, mode="train")
            if field == "checkpoint":
                self.assertEqual(cfg.select_layer, 5)
            else:
                self.assertEqual(cfg.backbone_config, payload)
            shard = folder / "model-00001-of-00002.safetensors"
            shard.touch()
            (folder / "model.safetensors.index.json").write_text("{}")
            self.cfg.model[field] = str(shard)
            with self.assertRaisesRegex(ValueError, "Pass the checkpoint directory"):
                GrootConfig.from_config(self.cfg, mode="train")
            self.cfg.model.pop(field)

    def test_training_loss_and_precision(self):
        model = self.model()
        batch = model.adapter.encode_train_batch(self.frame)
        optim = torch.optim.AdamW(model.parameters(), lr=0.02)
        losses = []
        for _ in range(10):
            torch.manual_seed(12)
            optim.zero_grad()
            out = model.training_step(batch)
            out.loss.backward()
            optim.step()
            losses.append(out.loss.item())
            self.assertFalse(out.metrics["bc_loss"].requires_grad)
        self.assertLess(losses[-1], losses[0])
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.float32})

    def test_config_and_embodiment_validation(self):
        from dobot_nexus.core.config import clone_config

        config = GrootConfig.from_config(self.cfg, mode="train")
        self.assertEqual(config.embodiment_id, 2)
        for field, value in (
            ("embodiment_id", -1),
            ("embodiment_id", 3),
            ("embodiment_tag", "unknown"),
            ("parameter_precision", "bf16"),
            ("attention_backend", "automatic"),
            ("action_dim", 5),
            ("state_dim", 0),
            ("state_history_length", 2),
            ("camera_names", None),
            ("camera_names", "wrist"),
            ("action_horizon", 0),
            ("num_steps", 0),
        ):
            cfg = clone_config(self.cfg)
            cfg.model[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                GrootConfig.from_config(cfg, mode="train")
        self.cfg.model.update(embodiment_tag="custom", embodiment_id=1)
        self.assertEqual(GrootConfig.from_config(self.cfg, mode="train").embodiment_id, 1)
        self.cfg.runtime.precision = "bf16"
        with self.assertRaisesRegex(ValueError, "runtime.precision"):
            GrootConfig.from_config(self.cfg, mode="train")
        self.cfg.model.init_from_backbone_only = True
        with self.assertRaisesRegex(ValueError, "init_from_backbone_only"):
            GrootConfig.from_config(self.cfg, mode="infer")
        self.cfg.data.field_mapping.images = {}
        with self.assertRaisesRegex(ValueError, "field_mapping.images"):
            GrootConfig.from_config(self.cfg, mode="train")

    def test_operator_parameters_and_generator_isolation(self):
        model = self.model()
        head = model.core_model.action_head
        self.assertEqual(
            set(head.state_encoder.state_dict()), {"layer1.W", "layer1.b", "layer2.W", "layer2.b"}
        )
        self.assertEqual(
            set(head.action_encoder.state_dict()),
            {f"W{i}.{j}" for i in (1, 2, 3) for j in ("W", "b")},
        )
        batch = model.adapter.encode_train_batch(self.frame)
        state = torch.get_rng_state()

        def loss():
            return model.core_model.compute_loss(
                batch["vl_input"], batch["action_input"], rng=torch.Generator().manual_seed(4)
            )

        first, second = loss(), loss()
        torch.testing.assert_close(first["loss"], second["loss"])
        self.assertFalse(torch.any(first["action_loss"][..., 2:]))
        self.assertEqual(tuple(first["state_features"].shape), (1, 1, 8))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(model.adapter.pipeline.processor.tokenizer.padding_side, "left")

    def test_boolean_environment_settings_and_fsdp_dtype(self):
        from dobot_nexus.core.config import resolve_environment
        from dobot_nexus.models.groot.training.checkpoint import load_groot_checkpoint

        with patch.dict(os.environ, GROOT_BACKBONE_ONLY="false"):
            self.cfg.model.init_from_backbone_only = resolve_environment(
                "${env:GROOT_BACKBONE_ONLY}"
            )
        self.assertEqual(self.cfg.model.init_from_backbone_only, "false")
        self.assertIs(
            GrootConfig.from_config(self.cfg, mode="infer").init_from_backbone_only, False
        )
        for field in (
            "init_from_backbone_only",
            "allow_artifact_codec_override",
            "tune_llm",
            "tune_visual",
            "tune_projector",
            "tune_diffusion_model",
            "tune_vlln",
            "use_alternate_vl_dit",
            "use_vlln",
            "add_pos_embed",
            "formalize_language",
            "local_files_only",
            "reproject_vision",
        ):
            for value, expected in (("FaLsE", False), ("TRUE", True)):
                self.cfg.model[field] = value
                self.assertIs(
                    getattr(GrootConfig.from_config(self.cfg, mode="train"), field), expected
                )
            for invalid in (0, "no"):
                self.cfg.model[field] = invalid
                with (
                    self.subTest(field=field, value=invalid),
                    self.assertRaisesRegex(ValueError, field),
                ):
                    GrootConfig.from_config(self.cfg, mode="train")
            self.cfg.model.pop(field)
        with self.assertRaisesRegex(ValueError, "init_from_backbone_only must"):
            load_groot_checkpoint(None, init_from_backbone_only=1)
        with self.assertRaisesRegex(ValueError, "requires model.checkpoint"):
            load_groot_checkpoint(None, init_from_backbone_only="false", mode="infer")
        with patch.dict(os.environ, WORLD_SIZE="2"):
            for enabled in (True, "auto"):
                self.cfg.runtime.fsdp.update(enabled=enabled, param_dtype="bf16")
                with self.assertRaisesRegex(ValueError, "param_dtype"):
                    GrootConfig.from_config(self.cfg, mode="train")
                self.cfg.runtime.fsdp.param_dtype = "float32"
                GrootConfig.from_config(self.cfg, mode="train")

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
        self.cfg.data.mask_episode_padding = "invalid"
        with self.assertRaisesRegex(ValueError, "mask_episode_padding"):
            self.model()

    def test_data_fps_requires_native_action_stride(self):
        meta = self.root / "meta"
        meta.mkdir()
        info = meta / "info.json"
        info.write_text(json.dumps({"codebase_version": "v3.0", "fps": 30}))
        self.cfg.data.path = str(self.root)
        pipeline = self.model().adapter.pipeline
        with patch("dobot_nexus.models.groot.data.pipeline.build_source") as build:
            self.cfg.data.fps = 15
            with self.assertRaisesRegex(ValueError, "data.fps=15.*native fps=30"):
                pipeline.build_dataloader()
            build.assert_not_called()
            for fractional in (29.97, 30.0000001):
                self.cfg.data.fps = fractional
                with self.assertRaisesRegex(ValueError, "data.fps must be a positive integer"):
                    pipeline.build_dataloader()
            self.cfg.data.fps = "30.0"
            pipeline.build_source()
            self.assertEqual(build.call_args.kwargs["fps"], 30)
            del self.cfg.data["fps"]
            pipeline.build_source()
            self.assertIsNone(build.call_args.kwargs["fps"])
            info.write_text(json.dumps({"codebase_version": "v3.0", "fps": 29.97}))
            for override in ({}, {"fps": 30}):
                self.cfg.data.update(override)
                with self.assertRaisesRegex(ValueError, "native fps must be a positive integer"):
                    pipeline.build_dataloader()
            self.assertEqual(build.call_count, 2)

    def test_training_input_dtype_with_and_without_autocast(self):
        self.cfg.model.precision = self.cfg.runtime.precision = "bf16"
        model = self.model()
        batch = model.adapter.encode_train_batch(self.frame)
        for dtype, autocast in (
            (torch.float32, True),
            (torch.float32, False),
            (torch.bfloat16, False),
        ):
            with self.subTest(parameters=dtype, autocast=autocast):
                model.core_model.to(dtype=dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                    loss = model.training_step(batch).loss
                self.assertTrue(loss.isfinite())
                loss.backward()
                self.assertEqual(
                    model.core_model.action_head.action_decoder.layer1.W.grad.dtype, dtype
                )

    @unittest.skipUnless(find_spec("pyarrow"), "requires PyArrow for automatic LeRobot statistics")
    def test_automatic_stats_match_valid_episode_windows_and_separate_cache(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from tests.test_inline_source import dataset

        rows = dataset(self.root)[:2]
        rows[1]["state"] = [1.0]
        pq.write_table(pa.Table.from_pylist(rows), self.root / "data/000.parquet")
        (self.root / "meta/episodes.jsonl").write_text(
            json.dumps({"episode_index": 0, "length": 2})
        )
        self.cfg.data.update(
            path=str(self.root),
            norm_stats_path=None,
            num_workers=0,
            norm_stats_cache_dir=str(self.root / "cache"),
        )
        self.cfg.data.field_mapping.update(images={"wrist": "image"}, state="state")
        self.cfg.model.update(action_horizon=4, action_dim=1, state_dim=1)
        cache_paths = set()
        for transform, masked, mean in (
            ("absolute", True, 2 / 3),
            ("absolute", False, 7 / 8),
            ("delta", True, 1 / 3),
            ("delta", False, 3 / 8),
        ):
            self.cfg.data.mask_episode_padding = masked
            self.cfg.data.transforms.action.update(type=transform, delta_mask=[True])
            pipeline = self.model().adapter.pipeline
            pipeline.build_dataloader()
            self.assertAlmostEqual(pipeline.stats["actions"].mean.item(), mean)
            self.assertEqual(pipeline.stats["state"].mean.item(), 0.5)
            cache_paths.add(pipeline.norm_stats_path)
        self.assertEqual(len(cache_paths), 4)

    def test_masked_loss_requires_exact_shape_and_weights_ranks_by_valid_elements(self):
        model = self.model()
        batch = model.adapter.encode_train_batch(self.frame)
        inputs = batch["action_input"]

        def compute():
            return model.core_model.compute_loss(
                batch["vl_input"], inputs, rng=torch.Generator().manual_seed(3)
            )

        mask = inputs["action_mask"]
        inputs["action_mask"] = mask[..., :1]
        with self.assertRaisesRegex(ValueError, "action_mask shape"):
            compute()
        inputs["action_mask"] = mask
        inputs["action_mask"][:, -1] = 0
        local = compute()
        param = model.core_model.action_head.action_decoder.layer2.b
        local_grad = torch.autograd.grad(local["action_loss"].sum(), param)[0]
        remote_sum, remote_count = 12, 4
        count = mask.sum() + remote_count
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch(
                "torch.distributed.all_reduce",
                side_effect=lambda x: x.add_(x.new_tensor([remote_sum, remote_count])),
            ),
        ):
            loss = compute()["loss"]
        torch.testing.assert_close(loss, (local["action_loss"].sum() + remote_sum) / (count + 1e-6))
        torch.testing.assert_close(
            torch.autograd.grad(loss, param)[0], 2 * local_grad / (count + 1e-6)
        )

    def test_video_episode_bounds_and_source_provided_masks(self):
        from dobot_nexus.models.groot.data.source import GrootLeRobotSource

        class VideoSource(list):
            dataset = SimpleNamespace(episode_bounds={7: (0, 2)})

        supplied = np.array([False, True, True])
        source = VideoSource([{"episode_index": 7, "cmd_is_pad": supplied}, {"episode_index": 7}])
        reader = GrootLeRobotSource(source, "cmd", 3)
        self.assertIs(reader[0]["cmd_is_pad"], supplied)
        np.testing.assert_array_equal(reader[1]["cmd_is_pad"], [False, True, True])
        self.assertNotIn("cmd_is_pad", source[1])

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

    def test_strict_checkpoint_materialization(self):
        from dobot_nexus.models.groot.training.checkpoint import load_groot_checkpoint

        model = self.model()
        core = model.core_model
        path = self.root / "weights.pt"
        with torch.device("meta"):
            target = stub_core(core.config)
        state = {
            "module._orig_mod._fsdp_wrapped_module.core_model." + k: v
            for k, v in core.state_dict().items()
        }
        torch.save(state, path)
        load_groot_checkpoint(target, path)
        for name, value in target.state_dict().items():
            self.assertEqual(value.device.type, "cpu")
            torch.testing.assert_close(value, core.state_dict()[name])
        loaded = torch.load(path, weights_only=True)
        ptr = loaded[
            "module._orig_mod._fsdp_wrapped_module.core_model.backbone.embed.weight"
        ].data_ptr()
        with patch("torch.load", return_value=loaded):
            load_groot_checkpoint(target, path)
        self.assertFalse(loaded)
        self.assertEqual(target.backbone.embed.weight.data_ptr(), ptr)
        for failure in ("missing", "nonfinite", "unexpected"):
            bad = dict(state)
            if failure == "missing":
                bad.pop(next(iter(bad)))
            elif failure == "nonfinite":
                bad[next(iter(bad))] = torch.full_like(next(iter(bad.values())), float("nan"))
            else:
                bad["other.weight"] = torch.zeros(1)
            torch.save(bad, path)
            with self.subTest(failure=failure), self.assertRaises(RuntimeError):
                load_groot_checkpoint(target, path)
        for bad in (
            {},
            {"core_model.foo": torch.ones(1).bfloat16()},
            {"core_model.foo": torch.tensor(float("inf"))},
        ):
            with self.assertRaises(RuntimeError):
                model.export_backend_state_dict(bad)

    def test_deployment_checkpoint_never_supplements_missing_backbone(self):
        from dobot_nexus.models.groot.training.checkpoint import load_groot_checkpoint

        core = self.model().core_model
        state = core.state_dict()
        external = self.root / "backbone.pt"
        torch.save({k: v for k, v in state.items() if k.startswith("backbone.")}, external)
        weights = self.root / "deployment/pytorch/full_weights.pt"
        weights.parent.mkdir(parents=True)
        torch.save({k: v for k, v in state.items() if k.startswith("action_head.")}, weights)
        (self.root / "config.json").write_text(json.dumps({"model_type": "Gr00tN1d7"}))
        for path in (weights, self.root):
            for backbone_only in (False, True):
                with (
                    self.subTest(path=path, backbone_only=backbone_only),
                    self.assertRaisesRegex(RuntimeError, "Missing.*backbone"),
                ):
                    load_groot_checkpoint(
                        core, path, backbone_path=external, init_from_backbone_only=backbone_only
                    )

    def test_pt_load_keeps_disjoint_views_and_separates_overlapping_parameters(self):
        from dobot_nexus.models.groot.training.checkpoint import load_groot_checkpoint

        path = self.root / "weights.pt"
        core = nn.Module()
        core.backbone = nn.Linear(4, 2, bias=False)
        core.action_head = nn.Linear(4, 2, bias=False)
        values = torch.arange(16, dtype=torch.float32).view(4, 4)
        for start in (1, 2):
            torch.save(
                {"backbone.weight": values[:2], "action_head.weight": values[start : start + 2]},
                path,
            )
            load_groot_checkpoint(core, path)
            shared = (
                core.backbone.weight.untyped_storage().data_ptr()
                == core.action_head.weight.untyped_storage().data_ptr()
            )
            self.assertEqual(shared, start == 2)
            with torch.no_grad():
                core.action_head.weight.zero_()
            torch.testing.assert_close(core.backbone.weight, values[:2])

    def save_artifact(self, model):
        from dobot_nexus.core.artifacts import ArtifactManager
        from dobot_nexus.training.runtime import LocalRuntime

        return ArtifactManager(self.root / "run").save(
            model=model,
            runtime=LocalRuntime(self.cfg),
            optimizer=None,
            scheduler=None,
            config=self.cfg,
            step=2,
            metrics={"bc_loss": 1.0},
        )

    def infer_config(self, artifact):
        config = load_config(ROOT / "examples/configs/infer/groot.yaml")
        config.model.update(artifact=str(artifact), precision="fp32")
        config.inference.update(num_steps=2, execute_steps=2, seed=42)
        config.runtime.device = "cpu"
        return config

    def test_artifact_and_session_offline(self):
        from dobot_nexus.core.artifacts import load_manifest
        from dobot_nexus.inference.policy import InferencePolicy

        model = self.model()
        # Use the production dataloader and persist its resolved configuration.
        self.cfg.data.update(batch_size=1, num_workers=0)
        with patch.object(model.adapter.pipeline, "build_source", return_value=[self.frame]):
            batch = next(iter(model.build_train_dataloader(self.cfg)))
        model.training_step(model.adapter.encode_train_batch(batch)).loss.backward()
        optim = torch.optim.AdamW(model.parameters(), lr=0.01)
        optim.step()
        artifact = self.save_artifact(model)
        manifest = load_manifest(artifact)
        self.assertEqual(manifest["schema_version"], 2)
        for name in (
            "norm_stats",
            "weights",
            "processor_config",
            "groot_config",
            "backbone_config",
        ):
            self.assertTrue((artifact / manifest["files"][name]).is_file(), name)
        Path(self.cfg.data.norm_stats_path).unlink()
        cfg = self.infer_config(artifact)
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=StubProcessor(),
            ) as processor,
        ):
            policy = InferencePolicy(cfg)
        processor.assert_called_once_with(artifact / "deployment/processor", True)
        for name, value in model.core_model.state_dict().items():
            torch.testing.assert_close(policy.model.core_model.state_dict()[name], value)
        self.assertEqual(policy.spec.camera_names, ("wrist",))
        out = policy.predict_chunk(self.obs)
        self.assertEqual(out.actions.dtype, np.float32)
        self.assertEqual(out.actions.shape, (1, 2, 2))
        session = policy.create_session()
        np.testing.assert_array_equal(
            np.stack([session.act(self.obs), session.act(self.obs)], 1), out.actions
        )
        noise = torch.randn(1, 2, 4, generator=torch.Generator().manual_seed(42))
        for value in (noise, noise[0]):
            np.testing.assert_array_equal(
                policy.predict_chunk(self.obs, SamplingOptions(noise=value, num_steps=2)).actions,
                out.actions,
            )
        public_noise = noise[..., :2]
        padded = torch.nn.functional.pad(public_noise, (0, 2))
        expected = policy.predict_chunk(self.obs, SamplingOptions(noise=padded)).actions
        for value in (public_noise, public_noise[0]):
            np.testing.assert_array_equal(
                policy.predict_chunk(self.obs, SamplingOptions(noise=value)).actions, expected
            )
        for key in ("max_state_dim", "max_action_dim", "embodiment_id", "select_layer"):
            bad = self.infer_config(artifact)
            bad.model[key] = 99
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                InferencePolicy(bad)

    def test_manifest_and_saved_architecture_must_agree(self):
        import yaml

        from dobot_nexus.inference.policy import InferencePolicy

        artifact = self.save_artifact(self.model())
        path = artifact / "manifest.yaml"
        manifest = yaml.safe_load(path.read_text())
        for key, corrupt in (
            ("select_layer", 99),
            ("normalization", "zscore"),
            ("camera_names", ["base"]),
            ("formalize_language", True),
            ("image_size", [16, 16]),
        ):
            altered = dict(manifest, model={**manifest["model"], key: corrupt})
            path.write_text(yaml.safe_dump(altered))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                InferencePolicy(self.infer_config(artifact))

    def test_artifact_preserves_training_codec_and_rejects_overrides(self):
        from dobot_nexus.core.artifacts import load_manifest
        from dobot_nexus.data import load_norm_stats
        from dobot_nexus.inference.policy import InferencePolicy

        self.cfg.data.field_mapping.images = {"wrist": "rgb", "base": "rgb2"}
        self.cfg.data.transforms.action.update(type="delta", delta_mask=[True, False])
        self.cfg.model.formalize_language = "true"
        model = self.model()
        Path(self.cfg.data.norm_stats_path).write_text("{}")
        artifact = self.save_artifact(model)
        manifest = load_manifest(artifact)
        saved = load_config(artifact / "config_resolved.yaml")
        for key in ("formalize_language", "attention_backend", "state_history_length"):
            self.assertEqual(saved.model[key], getattr(model.groot_config, key))
        self.assertEqual(saved.model.image_size, [8, 8])
        self.assertIs(saved.data.mask_episode_padding, True)
        self.assertIs(manifest["model"]["formalize_language"], True)
        self.assertEqual(manifest["model"]["camera_names"], ["wrist", "base"])
        self.assertEqual(manifest["model"]["image_size"], [8, 8])
        exported = load_norm_stats(artifact / manifest["files"]["norm_stats"])
        for name, stats in model.adapter.pipeline.stats.items():
            for key in ("mean", "std", "q01", "q99"):
                np.testing.assert_array_equal(getattr(exported[name], key), getattr(stats, key))
        for section, override, field in (
            ("data", {"normalization": "zscore"}, "normalization"),
            ("data", {"transforms": {"action": {"type": "absolute"}}}, "transforms.action.type"),
            (
                "data",
                {"transforms": {"action": {"delta_mask": [False, True]}}},
                "transforms.action.delta_mask",
            ),
            (
                "data",
                {"field_mapping": {"images": {"base": "rgb2", "wrist": "rgb"}}},
                "field_mapping.images",
            ),
            (
                "data",
                {"field_mapping": {"images": {"wrist": "rgb2", "base": "rgb"}}},
                "field_mapping.images",
            ),
            ("model", {"formalize_language": "false"}, "formalize_language"),
            ("model", {"image_size": [16, 16]}, "image_size"),
        ):
            cfg = self.infer_config(artifact)
            cfg.setdefault(section, {}).update(override)
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, field):
                InferencePolicy(cfg)
            with self.assertRaisesRegex(ValueError, field):
                GrootConfig.from_config(cfg, mode="infer")

    def test_finetune_from_export_and_reject_extra_deployment_layers(self):
        from dobot_nexus.core.config import clone_config
        from dobot_nexus.inference.policy import InferencePolicy

        self.cfg.model.formalize_language = True
        self.cfg.data.update(normalization="zscore", mask_episode_padding=False)
        self.cfg.data.transforms.action.update(type="delta", delta_mask=[True, False])
        train = self.model()
        artifact = self.save_artifact(train)
        weights = artifact / "deployment/pytorch/full_weights.pt"
        for checkpoint in (artifact, weights):
            fresh = load_config(ROOT / "examples/configs/train/groot.yaml")
            fresh.model = {"checkpoint": str(checkpoint), "precision": "fp32"}
            fresh.runtime.precision = "fp32"
            fresh.data = {
                "field_mapping": self.cfg.data.field_mapping,
                "norm_stats_path": self.cfg.data.norm_stats_path,
            }
            self.cfg.model.checkpoint = str(checkpoint)
            with (
                patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core),
                patch(
                    "dobot_nexus.models.groot.data.pipeline._load_processor",
                    return_value=StubProcessor(),
                ) as load,
            ):
                changed = clone_config(fresh)
                changed.model.update(embodiment_tag="simpler_env_google", formalize_language=False)
                changed.data.update(
                    normalization="quantile", transforms={"action": {"type": "absolute"}}
                )
                with self.assertRaisesRegex(
                    ValueError, "embodiment_tag.*allow_artifact_codec_override"
                ):
                    GrootConfig.from_config(changed, mode="train")
                changed.model.allow_artifact_codec_override = True
                overridden = GrootConfig.from_config(changed, mode="train")
                self.assertEqual(overridden.embodiment_id, 0)
                self.assertFalse(overridden.formalize_language)
                self.assertEqual(changed.data.normalization, "quantile")
                self.assertEqual(changed.data.transforms["action"], {"type": "absolute"})
                finetuned = GrootModel(fresh, mode="train")
            self.assertEqual(finetuned.groot_config.embodiment_id, 2)
            self.assertEqual(finetuned.groot_config.embodiment_tag, "libero_sim")
            self.assertTrue(finetuned.groot_config.formalize_language)
            self.assertEqual(finetuned.groot_config.image_size, (8, 8))
            self.assertFalse(finetuned.adapter.pipeline.mask_episode_padding)
            self.assertEqual(finetuned.adapter.pipeline.normalization, "zscore")
            self.assertEqual(finetuned.adapter.pipeline.action_transform.kind, "delta")
            np.testing.assert_array_equal(
                finetuned.adapter.pipeline.action_transform.delta_mask, [True, False]
            )
            self.assertEqual(Path(load.call_args.args[0]), artifact / "deployment/processor")
            self.assertEqual(
                finetuned.groot_config.backbone_config,
                train.core_model.backbone.backbone_config_dict(),
            )
            for key, value in finetuned.core_model.state_dict().items():
                torch.testing.assert_close(value, train.core_model.state_dict()[key])
            finetuned.training_step(
                finetuned.adapter.encode_train_batch(self.frame)
            ).loss.backward()
        extra = "backbone.model.model.language_model.layers.99.weight"
        state = torch.load(weights, weights_only=True)
        state[extra] = torch.ones(1)
        torch.save(state, weights)
        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core):
            with self.assertRaisesRegex(RuntimeError, extra):
                InferencePolicy(self.infer_config(artifact))
            with self.assertRaisesRegex(RuntimeError, extra):
                GrootModel(self.cfg, mode="train")

    def save_delta_artifact(self):
        self.cfg.model.update(
            state_dim=6, action_dim=6, max_state_dim=16, max_action_dim=16,
            action_horizon=6, image_size=[16, 16],
        )
        mask = [True, False] * 3
        self.cfg.data.normalization = "zscore"
        self.cfg.data.transforms.action.update(type="delta", delta_mask=mask)
        stats = {"mean": [0] * 6, "std": [1] * 6, "q01": [-1] * 6, "q99": [1] * 6}
        Path(self.cfg.data.norm_stats_path).write_text(
            json.dumps({"norm_stats": {"state": stats, "actions": stats}})
        )
        return self.save_artifact(self.model())

    def test_stock_training_template_inherits_artifact_codec(self):
        from dobot_nexus.core.config import clone_config, save_config

        template = ROOT / "examples/configs/train/groot.yaml"
        artifact = self.save_delta_artifact()
        mask = self.cfg.data.transforms.action.delta_mask
        checkpoint = f"model.checkpoint={artifact}"
        fresh = load_config(template, overrides=[checkpoint])
        stock = {
            "model.state_dim=14": ("state_dim", 14),
            "model.action_dim=14": ("action_dim", 14),
            "model.action_horizon=40": ("action_horizon", 40),
            "model.image_size=[256,256]": ("image_size", (256, 256)),
            "data.transforms.action.type=absolute": ("type", "absolute"),
            "data.transforms.action={'type': 'absolute'}": ("type", "absolute"),
        }
        for override, (field, expected) in stock.items():
            with self.subTest(override=override):
                explicit = load_config(template, [checkpoint, override])
                with self.assertRaisesRegex(ValueError, f"{field}.*allow_artifact_codec_override"):
                    GrootConfig.from_config(explicit, mode="train")
                allowed = load_config(template, [
                    checkpoint, override, "model.allow_artifact_codec_override=true",
                ])
                resolved = GrootConfig.from_config(allowed, mode="train")
                if field == "type":
                    self.assertEqual(allowed.data.transforms.action, {"type": expected})
                else:
                    self.assertEqual(getattr(resolved, field), expected)

        changed = clone_config(fresh)
        changed.model.action_horizon = 40
        with self.assertRaisesRegex(ValueError, "action_horizon.*allow_artifact_codec_override"):
            GrootConfig.from_config(changed, mode="train")
        changed = clone_config(fresh)
        changed.model["state_dim"] = 14
        with self.assertRaisesRegex(ValueError, "state_dim.*allow_artifact_codec_override"):
            GrootConfig.from_config(changed, mode="train")
        changed = clone_config(fresh)
        changed.model.image_size[:] = [256, 256]
        with self.assertRaisesRegex(ValueError, "image_size.*allow_artifact_codec_override"):
            GrootConfig.from_config(changed, mode="train")
        changed = clone_config(fresh)
        changed.data.transforms.action = fresh.data.transforms.action
        self.assertIsNot(changed.data.transforms.action, fresh.data.transforms.action)
        with self.assertRaisesRegex(ValueError, "action.type.*allow_artifact_codec_override"):
            GrootConfig.from_config(clone_config(changed), mode="train")

        recipe = self.root / "recipe.yaml"
        base = f"extends: {template}\nmodel:\n  checkpoint: {artifact}\n"
        recipe.write_text(base + "  action_horizon: 40\n")
        with self.assertRaisesRegex(ValueError, "action_horizon.*allow_artifact_codec_override"):
            GrootConfig.from_config(load_config(recipe), mode="train")
        recipe.write_text(base)
        inherited_recipe = GrootConfig.from_config(load_config(recipe), mode="train")
        self.assertEqual(inherited_recipe.action_horizon, 6)
        standalone = self.root / "standalone.yaml"
        save_config(fresh, standalone)
        with self.assertRaisesRegex(ValueError, "state_dim.*allow_artifact_codec_override"):
            GrootConfig.from_config(load_config(standalone), mode="train")
        auto = load_config(template, [checkpoint, "model.action_horizon=null"])
        self.assertEqual(GrootConfig.from_config(auto, mode="train").action_horizon, 6)
        transfer = clone_config(fresh)
        conflicting = clone_config(fresh)
        conflicting.data.transforms.action.update(type="delta", delta_mask=[True] * 6)
        with self.assertRaisesRegex(ValueError, "delta_mask.*allow_artifact_codec_override"):
            GrootConfig.from_config(conflicting, mode="train")
        different_norm = clone_config(fresh)
        different_norm.data.normalization = "quantile"
        with self.assertRaisesRegex(
            ValueError, "data.normalization.*allow_artifact_codec_override"
        ):
            GrootConfig.from_config(different_norm, mode="train")
        shapes = {"state_dim": 5, "action_dim": 5, "action_horizon": 4, "image_size": [8, 8]}
        for field, value in shapes.items():
            with self.subTest(field=field):
                changed = clone_config(fresh)
                changed.model[field] = value
                message = rf"model\.{field}.*allow_artifact_codec_override"
                with self.assertRaisesRegex(ValueError, message):
                    GrootConfig.from_config(changed, mode="train")
        omitted = clone_config(fresh)
        omitted.model.update(dict.fromkeys(shapes))
        inherited = GrootConfig.from_config(omitted, mode="train")
        self.assertEqual(
            (inherited.state_dim, inherited.action_dim, inherited.action_horizon), (6, 6, 6)
        )
        self.assertEqual(inherited.image_size, (16, 16))
        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core):
            model = GrootModel(fresh, mode="train", processor=StubProcessor())
            cfg = model.groot_config
            self.assertEqual((cfg.state_dim, cfg.action_dim, cfg.action_horizon), (6, 6, 6))
            self.assertEqual(cfg.image_size, (16, 16))
            self.assertEqual(cfg.embodiment_id, 2)
            self.assertEqual(model.adapter.pipeline.normalization, "zscore")
            self.assertEqual(model.adapter.pipeline.action_transform.kind, "delta")
            np.testing.assert_array_equal(model.adapter.pipeline.action_transform.delta_mask, mask)

            transfer.model.update(
                shapes, allow_artifact_codec_override=True, embodiment_tag="simpler_env_google"
            )
            transfer.data.normalization = "quantile"
            model = GrootModel(transfer, mode="train", processor=StubProcessor())
            cfg = model.groot_config
            self.assertEqual((cfg.state_dim, cfg.action_dim, cfg.action_horizon), (5, 5, 4))
            self.assertEqual(cfg.image_size, (8, 8))
            self.assertEqual(cfg.embodiment_id, 0)
            self.assertEqual(model.adapter.pipeline.normalization, "quantile")
            self.assertEqual(model.adapter.pipeline.action_transform.kind, "absolute")
            self.assertNotIn("delta_mask", transfer.data.transforms.action)

    def test_user_yaml_alongside_stock_template_keeps_explicit_horizon(self):
        from dobot_nexus.core.config import save_config

        artifact = self.save_delta_artifact()
        template = ROOT / "examples/configs/train/groot.yaml"
        cfg = load_config(template, [
            f"model.checkpoint={artifact}", "model.state_dim=6", "model.action_dim=6",
            "model.image_size=[16,16]", "data.transforms.action.type=delta",
        ])
        with tempfile.NamedTemporaryFile(dir=template.parent, suffix=".yaml", delete=False) as f:
            user_yaml = Path(f.name)
        try:
            for horizon in (32, 40):
                cfg.model.action_horizon = horizon
                save_config(cfg, user_yaml)
                with self.subTest(horizon=horizon), self.assertRaisesRegex(
                    ValueError, "model.action_horizon.*allow_artifact_codec_override"
                ):
                    GrootConfig.from_config(load_config(user_yaml), mode="train")
        finally:
            user_yaml.unlink()

    def test_checkout_template_camera_order_and_artifact_horizon(self):
        from dobot_nexus.models.groot import train_template_path

        checkpoint = f"model.checkpoint={self.save_delta_artifact()}"
        template = train_template_path().read_bytes()
        checkout = self.root / "examples/configs/train/groot.yaml"
        checkout.parent.mkdir(parents=True)
        checkout.write_bytes(template)
        config = load_config(checkout, [checkpoint])
        self.assertEqual(GrootConfig.from_config(config, mode="train").action_horizon, 6)

        lines = template.splitlines(keepends=True)
        base = next(i for i, line in enumerate(lines) if line.lstrip().startswith(b"base: "))
        lines[base], lines[base + 1] = lines[base + 1], lines[base]
        checkout.write_bytes(b"".join(lines))
        # Match the two dimensions so the horizon itself must trigger the conflict.
        config = load_config(checkout, [checkpoint, "model.state_dim=6", "model.action_dim=6"])
        self.assertEqual(list(config.data.field_mapping.images)[:2], ["left_wrist", "base"])
        with self.assertRaisesRegex(ValueError, "action_horizon.*allow_artifact_codec_override"):
            GrootConfig.from_config(config, mode="train")

        checkout.write_bytes(template.replace(b"batch_size: 64", b"batch_size: 7"))
        with patch("dobot_nexus.core.config._CHECKOUT_GROOT_TRAIN_TEMPLATE", checkout.resolve()):
            config = load_config(checkout, [checkpoint])
        self.assertEqual(config.data.batch_size, 7)
        resolved = GrootConfig.from_config(config, mode="train")
        self.assertEqual((resolved.state_dim, resolved.action_dim, resolved.action_horizon),
                         (6, 6, 6))

    def test_mapping_replacement_and_partial_updates_during_finetuning(self):
        from dobot_nexus.core.config import clone_config, is_template_default

        artifact = self.save_delta_artifact()
        template = ROOT / "examples/configs/train/groot.yaml"
        checkpoint = f"model.checkpoint={artifact}"
        cfg = load_config(template, [checkpoint])
        other = load_config(template, [checkpoint])
        cfg.model = other.model
        self.assertTrue(is_template_default(other.model, "state_dim"))
        self.assertFalse(is_template_default(cfg.model, "state_dim"))
        shallow = cfg.copy()
        self.assertIs(shallow.model, cfg.model)
        for candidate in (cfg, shallow, clone_config(shallow), dict(cfg)):
            with self.assertRaisesRegex(
                ValueError, "model.state_dim.*allow_artifact_codec_override"
            ):
                GrootConfig.from_config(candidate, mode="train")

        other.model |= {"precision": "bf16"}
        resolved = GrootConfig.from_config(other, mode="train")
        self.assertEqual((resolved.state_dim, resolved.action_horizon), (6, 6))
        mask = self.cfg.data.transforms.action.delta_mask
        matching = load_config(template, [checkpoint, f"data.transforms.action.delta_mask={mask}"])
        GrootConfig.from_config(matching, mode="train")
        self.assertEqual(matching.data.transforms.action, {"type": "delta", "delta_mask": mask})
        mismatch = load_config(template, [
            checkpoint, f"data.transforms.action.delta_mask={[True] * 6}",
        ])
        with self.assertRaisesRegex(ValueError, "delta_mask.*allow_artifact_codec_override"):
            GrootConfig.from_config(mismatch, mode="train")

    def test_mapping_unions_and_packaged_template_during_finetuning(self):
        from dobot_nexus.cli.main import main
        from dobot_nexus.core.config import Config, clone_config
        from dobot_nexus.models.groot import train_template_path

        checkpoint = f"model.checkpoint={self.save_delta_artifact()}"
        with patch("dobot_nexus.cli.train.BCTrainer") as trainer:
            main(["train", "--config", "groot", checkpoint])
        cfg = trainer.call_args.args[0]
        self.assertEqual(Path(cfg.exp.config_path), train_template_path())
        resolved = GrootConfig.from_config(clone_config(cfg), mode="train")
        self.assertEqual((resolved.state_dim, resolved.action_dim, resolved.action_horizon),
                         (6, 6, 6))
        self.assertEqual(resolved.image_size, (16, 16))

        cfg.model.update(state_dim=6, action_dim=6)
        other = clone_config(cfg)
        replaced = cfg | {"model": other.model}
        overlay = Config({"model": other.model})
        for candidate in (replaced, clone_config(replaced), {"model": other.model} | cfg,
                          cfg | overlay, overlay | cfg):
            with self.assertRaisesRegex(
                ValueError, "action_horizon.*allow_artifact_codec_override"
            ):
                GrootConfig.from_config(candidate, mode="train")

        for candidate in (cfg | {"exp": {"seed": 7}}, {"exp": {"seed": 7}} | cfg,
                          Config() | cfg, Config({"exp": Config(seed=7)}) | cfg,
                          dict(cfg, model=cfg.model | {"precision": "bf16"})):
            updated = clone_config(candidate)
            self.assertEqual(GrootConfig.from_config(updated, mode="train").action_horizon, 6)
            self.assertEqual(updated.data.transforms.action, self.cfg.data.transforms.action)

    def test_bc_trainer_writes_reloadable_resolved_finetuning_config(self):
        from dobot_nexus.training.bc_trainer import BCTrainer

        artifact = self.save_delta_artifact()
        cfg = load_config(ROOT / "examples/configs/train/groot.yaml", [
            f"model.checkpoint={artifact}", f"exp.output_dir={self.root}", "runtime.device=cpu",
            "model.precision=fp32", "runtime.precision=fp32", "train.max_steps=1",
            "train.save_every=1", "train.gradient_checkpointing=false", "data.num_workers=0",
            "data.batch_size=1", f"data.norm_stats_path={self.cfg.data.norm_stats_path}",
            "tracking.tensorboard.enabled=false",
        ])
        frame = {
            **dict.fromkeys(cfg.data.field_mapping.images.values(), self.frame["rgb"]),
            "task": "Move", "observation.state": np.zeros(6), "action": np.zeros((6, 6)),
        }
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core),
            patch("dobot_nexus.models.groot.data.pipeline._load_processor",
                  return_value=StubProcessor()),
            patch("dobot_nexus.models.groot.data.pipeline.GrootPipeline.build_source",
                  return_value=[frame]),
        ):
            result = BCTrainer(cfg).run()
            run_path = Path(result.run_dir) / "config_resolved.yaml"
            saved = load_config(run_path)
            self.assertEqual(saved, load_config(Path(result.checkpoint) / "config_resolved.yaml"))
            resolved = GrootConfig.from_config(saved, mode="train")
            self.assertEqual((resolved.state_dim, resolved.action_dim, resolved.action_horizon),
                             (6, 6, 6))
            self.assertEqual(resolved.image_size, (16, 16))
            self.assertEqual(saved.data.transforms.action, self.cfg.data.transforms.action)

            cfg.train.update(resume_from="auto", trust_resume_checkpoint=True)
            self.assertEqual(BCTrainer(cfg).run().global_step, 1)
            self.assertEqual(cfg.train.resume_from, "auto")
            self.assertEqual(load_config(run_path).train.resume_from, str(result.checkpoint))

    def test_bc_trainer_export_and_camera_order_resume_fingerprint(self):
        from dobot_nexus.core.artifacts import resume_fingerprint
        from dobot_nexus.core.config import clone_config
        from dobot_nexus.training.bc_trainer import BCTrainer

        cfg = self.cfg
        cfg.data.field_mapping.images = {"wrist": "rgb", "base": "rgb2"}
        self.frame["rgb2"] = self.frame["rgb"]
        initial = self.model().core_model.state_dict()
        checkpoint = self.root / "initial.pt"
        torch.save(initial, checkpoint)
        cfg.model.checkpoint = str(checkpoint)
        cfg.exp.output_dir = str(self.root)
        cfg.runtime.update(device="cpu", launcher="local")
        cfg.runtime.fsdp.enabled = False
        cfg.train.update(max_steps=2, log_every=1, save_every=2, resume_limit=1)
        cfg.tracking.tensorboard.enabled = False
        cfg.data.update(num_workers=0, batch_size=1)
        cfg.scheduler.name = "constant"
        cfg.optim.lr = 0.01

        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=StubProcessor(),
            ),
            patch(
                "dobot_nexus.models.groot.data.pipeline.GrootPipeline.build_source",
                return_value=[self.frame],
            ),
        ):
            result = BCTrainer(cfg).run()
            resumed = clone_config(cfg)
            resumed.train.update(resume_from=str(result.checkpoint), trust_resume_checkpoint=True)
            self.assertEqual(BCTrainer(resumed).run().global_step, 2)
            self.assertEqual(resumed.model.camera_names, ["wrist", "base"])
            fingerprint = resume_fingerprint(resumed)
            resumed.data.field_mapping.images = {"base": "rgb2", "wrist": "rgb"}
            with self.assertRaisesRegex(ValueError, "model.camera_names"):
                GrootConfig.from_config(resumed, mode="train")
            del resumed.model["camera_names"]  # Resolve the order from the new training config.
            with self.assertRaisesRegex(ValueError, "Resume checkpoint is incompatible"):
                BCTrainer(resumed).run()
            self.assertEqual(resumed.model.camera_names, ["base", "wrist"])
            self.assertNotEqual(fingerprint, resume_fingerprint(resumed))
        self.assertEqual(result.global_step, 2)
        state = torch.load(
            Path(result.checkpoint) / "deployment/pytorch/full_weights.pt", weights_only=True
        )
        key = "action_head.action_decoder.layer2.b"
        self.assertFalse(torch.equal(initial[key], state[key]))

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

    def test_observation_positional_capacity_after_tokenization(self):
        from dobot_nexus.models.groot.data_adapter_groot import GrootDataAdapter

        class UnmaskedProcessor(StubProcessor):
            def __call__(self, **kwargs):
                result = super().__call__(**kwargs)
                del result["attention_mask"]
                return result

        class LeftPaddedProcessor(StubProcessor):
            def __call__(self, **kwargs):
                result = super().__call__(**kwargs)
                for key in ("attention_mask", "input_ids"):
                    result[key] = torch.nn.functional.pad(result[key], (2, 0))
                return result

        for options, capacity in (({"max_num_positional_embeddings": 4}, 4), ({}, 512)):
            self.cfg.model.vl_self_attention_cfg = dict(
                num_layers=1, positional_embeddings="sinusoidal", **options
            )
            cfg = GrootConfig.from_config(self.cfg, mode="train")
            for processor in (StubProcessor(), UnmaskedProcessor(), LeftPaddedProcessor()):
                with self.subTest(processor=type(processor).__name__, capacity=capacity):
                    adapter = GrootDataAdapter(cfg, self.cfg, processor=processor)
                    # The stub emits one image token in addition to the prompt tokens.
                    self.obs.prompt = [" ".join(["move"] * (capacity - 1))]
                    encoded = adapter.encode_observation(self.obs)
                    self.assertEqual(encoded.vl_input["attention_mask"].sum().item(), capacity)
                    self.assertEqual(encoded.vl_input["input_ids"].shape, (1, capacity))
                    self.obs.prompt[0] += " now"
                    message = rf"{capacity + 1} valid tokens.*capacity of {capacity}"
                    with self.assertRaisesRegex(ValueError, message):
                        adapter.encode_observation(self.obs)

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

    def test_rotary_buffers_retain_original_frequency_values_across_casts(self):
        from dobot_nexus.models.groot.torch_core.qwen3_backbone import Qwen3Backbone

        backbone = Qwen3Backbone.__new__(Qwen3Backbone)
        nn.Module.__init__(backbone)
        qwen = backbone.model = nn.Module()
        qwen.visual, qwen.language_model = nn.Module(), nn.Module()
        visual = qwen.visual.rotary_pos_emb = nn.Module()
        text = qwen.language_model.rotary_emb = nn.Module()
        qwen.language_model.embed_tokens = nn.Embedding(3, 8)
        original = torch.tensor([1.0, 0.039810717, 0.001584893])
        for rotary in (visual, text):
            rotary.register_buffer("inv_freq", original.clone(), persistent=False)
        text.original_inv_freq = original * 2
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            backbone.to(dtype=dtype)
            self.assertEqual(qwen.language_model.embed_tokens.weight.dtype, dtype)
            for value, expected in (
                (visual.inv_freq, original),
                (text.inv_freq, original),
                (text.original_inv_freq, original * 2),
            ):
                torch.testing.assert_close(value, expected, atol=0, rtol=0)

    def test_cuda_probe_is_once_only_under_concurrent_initialization(self):
        from dobot_nexus.models.groot.torch_core import attention

        for failure in (None, RuntimeError("cuDNN Frontend error: No valid execution plans built")):
            with (
                patch.object(attention, "_CONFIGURED", False),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.backends.cuda.cudnn_sdp_enabled", return_value=True),
                patch.object(attention, "_probe_cuda_sdpa", side_effect=failure) as probe,
                patch("torch.backends.cuda.enable_cudnn_sdp") as enable,
                ThreadPoolExecutor(max_workers=4) as pool,
            ):
                futures = [pool.submit(attention.configure_cuda_sdpa_for_groot) for _ in range(16)]
                for future in futures:
                    future.result()
                probe.assert_called_once_with()
                if failure is None:
                    enable.assert_not_called()
                else:
                    enable.assert_called_once_with(False)
        with (
            patch.object(attention, "_CONFIGURED", False),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.backends.cuda.cudnn_sdp_enabled", return_value=True),
            patch.object(
                attention, "_probe_cuda_sdpa", side_effect=RuntimeError("CUDA out of memory")
            ),
            self.assertRaisesRegex(RuntimeError, "out of memory"),
        ):
            attention.configure_cuda_sdpa_for_groot()

    def test_b300_probe_exercises_both_head_widths(self):
        from dobot_nexus.models.groot.torch_core.attention import _probe_cuda_sdpa

        with (
            patch("torch.cuda.get_device_capability", return_value=(10, 3)),
            patch("torch.backends.cudnn.is_available", return_value=True),
            patch("torch.cuda.is_bf16_supported", return_value=True),
            patch("torch.zeros", side_effect=lambda shape, **kwargs: torch.empty(shape)) as zeros,
            patch("torch.nn.functional.scaled_dot_product_attention") as sdpa,
            patch("torch.ops.aten._scaled_dot_product_cudnn_attention") as cudnn,
        ):
            _probe_cuda_sdpa()
        self.assertEqual([call.kwargs["device"] for call in zeros.call_args_list], ["cuda", "cuda"])
        for op in (sdpa, cudnn):
            self.assertEqual(
                [tuple(call.args[0].shape) for call in op.call_args_list],
                [(1, 1, 1, 72), (1, 1, 1, 48)],
            )

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_block_enforces_positional_capacity_before_indexing(self):
        from dobot_nexus.models.groot.torch_core.dit import BasicTransformerBlock

        block = BasicTransformerBlock(
            8, 2, 4, positional_embeddings="sinusoidal", num_positional_embeddings=4
        )
        for masked in (True, False):
            for length in (4, 5):
                states = torch.randn(2, length, 8)
                mask = torch.ones(states.shape[:2], dtype=torch.bool) if masked else None
                with self.subTest(length=length, masked=masked):
                    if length == 4:
                        self.assertEqual(block(states, attention_mask=mask).shape, states.shape)
                    else:
                        with self.assertRaisesRegex(ValueError, "length 5.*capacity of 4"):
                            block(states, attention_mask=mask)

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_sinusoidal_positions_with_fp32_buffers_and_bf16_parameters(self):
        from dobot_nexus.models.groot.torch_core.dit import BasicTransformerBlock

        block = BasicTransformerBlock(
            8, 2, 4, positional_embeddings="sinusoidal", num_positional_embeddings=8
        )
        positions = block.pos_embed.pe
        block.bfloat16()
        block.pos_embed.pe = positions
        states = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        padded = torch.tensor([[False, True, True], [True, True, True]])
        for mask in (None, padded):
            with torch.autocast("cpu", enabled=False):
                out = block(states, attention_mask=mask)
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertTrue(out.isfinite().all())
        self.assertEqual(block.pos_embed.pe.dtype, torch.float32)

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_eager_and_sdpa_attention_can_run_concurrently(self):
        from threading import Barrier

        from diffusers.models.attention_processor import AttnProcessor

        from dobot_nexus.models.groot.torch_core.dit import BasicTransformerBlock

        eager = BasicTransformerBlock(8, 2, 4).eval()
        sdpa = BasicTransformerBlock(8, 2, 4).eval()
        sdpa.load_state_dict(eager.state_dict())
        eager.force_math_sdpa = True
        self.assertIsInstance(eager.attn1.processor, AttnProcessor)
        states = torch.randn(2, 4, 8)
        mask = torch.tensor([[False, True, True, True], [False, False, False, False]])
        barrier = Barrier(2)
        initial = torch.backends.cuda.cudnn_sdp_enabled()

        def predict(block):
            with torch.no_grad():
                barrier.wait(timeout=10)
                for _ in range(3):
                    result = block(states, attention_mask=mask)
                    self.assertEqual(torch.backends.cuda.cudnn_sdp_enabled(), initial)
                return result

        with (
            patch(
                "torch.backends.cuda.enable_cudnn_sdp",
                side_effect=AssertionError("global cuDNN mutation"),
            ),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            results = list(pool.map(predict, (eager, sdpa)))
        torch.testing.assert_close(*results)

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_masked_tail_cannot_affect_valid_flow_predictions_or_gradients(self):
        for alternate in (True, False):
            self.cfg.model.update(
                diffusion_model_cfg=tiny_diffusion_config(), use_alternate_vl_dit=alternate
            )
            core = Gr00tN1d7Core(
                Gr00tN1d7CoreConfig.from_dict(self.cfg.model), backbone=StubBackbone()
            )
            model = GrootModel(self.cfg, mode="train", core_model=core, processor=StubProcessor())
            batch = model.adapter.encode_train_batch([self.frame, self.frame])
            inputs = batch["action_input"]
            inputs["action_mask"][:, -1] = 0
            original = inputs["action"]
            noise = torch.randn_like(original)
            predictions = []

            def capture(_module, _inputs, output, collected=predictions):
                collected.append(output.detach().clone())

            losses = []
            with core.action_head.action_decoder.register_forward_hook(capture):
                # Perturb targets and noise separately to exercise both masking stages.
                for target_shift, noise_shift in ((0.0, 0.0), (10000.0, 0.0), (0.0, 10000.0)):
                    target = original.clone()
                    target[:, -1] += target_shift
                    inputs["action"] = target.requires_grad_()
                    flow_noise = noise.clone()
                    flow_noise[:, -1] += noise_shift
                    with patch(
                        "dobot_nexus.models.groot.torch_core.groot_n1d7._noise",
                        return_value=flow_noise,
                    ):
                        loss = core.compute_loss(
                            batch["vl_input"], inputs, rng=torch.Generator().manual_seed(73)
                        )["loss"]
                    (grad,) = torch.autograd.grad(loss, target)
                    self.assertFalse(grad[:, -1].any())
                    self.assertTrue(grad[:, 0].any())
                    losses.append(loss.detach())
            for i in (1, 2):
                torch.testing.assert_close(
                    predictions[0][:, :-1], predictions[i][:, :-1], rtol=0, atol=0
                )
                torch.testing.assert_close(losses[0], losses[i], rtol=0, atol=0)

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_native_sampling_invariant_to_left_padded_batch(self):
        self.cfg.model.diffusion_model_cfg = tiny_diffusion_config()
        self.cfg.model.vl_self_attention_cfg = dict(
            num_layers=2, num_attention_heads=2, attention_head_dim=4, dropout=0.0
        )
        multiple = ObservationBatch.from_value(
            dict(
                state=np.repeat(self.obs.state, 2, axis=0),
                images={"wrist": np.repeat(self.obs.images["wrist"], 2, axis=0)},
                prompt=["Move", "Move the other object"],
            )
        )
        options = SamplingOptions(noise=torch.zeros(2, 4), num_steps=2)
        for alternate in (True, False):
            torch.manual_seed(11)
            self.cfg.model.use_alternate_vl_dit = alternate
            core = Gr00tN1d7Core(
                Gr00tN1d7CoreConfig.from_dict(self.cfg.model), backbone=StubBackbone()
            )
            with torch.no_grad():
                # Make masking errors observable at deployment tolerance with these tiny projectors.
                core.action_head.action_decoder.layer1.W.mul_(20)
                core.action_head.action_decoder.layer2.W.mul_(20)
            model = GrootModel(self.cfg, mode="infer", core_model=core, processor=StubProcessor())
            encoded = model.adapter.encode_observation(multiple)
            self.assertEqual(encoded.vl_input["attention_mask"][0].tolist(), [0, 0, 0, 1, 1])
            alone = model.predict_action_chunk(self.obs, options).actions[0]
            batch = model.predict_action_chunk(multiple, options).actions
            np.testing.assert_allclose(alone, batch[0], atol=1e-5, rtol=0)
            self.assertGreater(float(np.abs(batch[0] - batch[1]).max()), 1e-5)
            if alternate:
                block = core.action_head.model.transformer_blocks[2]
                states = torch.randn(1, 3, 8)
                features = torch.randn(1, 4, 8)
                kwargs = dict(
                    encoder_attention_mask=torch.zeros(1, 4, dtype=torch.bool),
                    temb=torch.zeros(1, 8),
                )
                result = block(states, encoder_hidden_states=features, **kwargs)
                torch.testing.assert_close(
                    result, block(states, encoder_hidden_states=features + 100, **kwargs)
                )
                self.assertTrue(result.isfinite().all())

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_native_rng_controls_state_dropout_time_and_noise(self):
        self.cfg.model.update(state_dropout_prob=0.5, diffusion_model_cfg=tiny_diffusion_config())
        core = Gr00tN1d7Core(Gr00tN1d7CoreConfig.from_dict(self.cfg.model), backbone=StubBackbone())
        model = GrootModel(self.cfg, mode="train", core_model=core, processor=StubProcessor())
        frame = {**self.frame, "observation.state": np.array([2.0, 3.0])}
        batch = model.adapter.encode_train_batch([frame] * 16)
        global_state = torch.get_rng_state()

        def compute(seed):
            return core.compute_loss(
                batch["vl_input"], batch["action_input"], rng=torch.Generator().manual_seed(seed)
            )

        first = compute(5)
        second = compute(5)
        for key in ("state_features", "action_loss", "loss"):
            torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
        kept = first["state_features"].flatten(1).any(1)
        self.assertTrue(kept.any() and not kept.all())
        self.assertFalse(torch.equal(first["state_features"], compute(6)["state_features"]))
        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))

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
        find_spec("diffusers")
        and find_spec("transformers")
        and find_spec("transformers.models.qwen3_vl"),
        "requires the GR00T Transformers and Diffusers environment",
    )
    def test_qwen_safetensors_and_standalone_artifact(self):
        import shutil

        from safetensors.torch import save_file
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from dobot_nexus.inference.policy import InferencePolicy
        from dobot_nexus.models.groot.torch_core.qwen3_backbone import (
            Qwen3Backbone,
            _patch_qwen3_vl_b300_nvrtc,
        )

        base = self.root / "qwen"
        base.mkdir()
        tokenizer = save_tiny_processor(base)
        config = Qwen3VLConfig(
            text_config=dict(
                vocab_size=len(tokenizer),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
                tie_word_embeddings=True,
            ),
            vision_config=dict(
                depth=1,
                hidden_size=16,
                intermediate_size=32,
                num_heads=2,
                patch_size=2,
                temporal_patch_size=1,
                spatial_merge_size=2,
                out_hidden_size=16,
                num_position_embeddings=16,
                deepstack_visual_indexes=[],
            ),
            image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
            video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
            vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
            vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"),
            tie_word_embeddings=True,
        )
        backbone = Qwen3VLForConditionalGeneration(config)
        native_rotary = backbone.model.visual.rot_pos_emb.__func__
        native_features = backbone.model.get_image_features.__func__
        backbone.save_pretrained(base, max_shard_size="4KB")
        self.assertTrue((base / "model.safetensors.index.json").is_file())
        self.cfg.model.pop("backbone_embedding_dim")
        self.cfg.model.update(
            checkpoint=str(base),
            init_from_backbone_only=True,
            select_layer=1,
            attention_backend="sdpa",
            tune_llm=True,
            tune_visual=True,
            diffusion_model_cfg=tiny_diffusion_config(),
        )
        self.cfg.train.gradient_checkpointing = True
        train = GrootModel.from_config(self.cfg, mode="train")
        self.assertTrue(
            set(self.cfg.runtime.fsdp.transformer_layer_cls_to_wrap).issubset(
                {type(module).__name__ for module in train.modules()}
            )
        )
        self.assertEqual(train.core_config.backbone_embedding_dim, 16)
        self.assertEqual(len(train.core_model.backbone.model.language_model.layers), 1)
        self.assertIs(
            train.core_model.backbone.model.lm_head.weight,
            train.core_model.backbone.model.language_model.embed_tokens.weight,
        )
        patched = train.core_model.backbone.model.model
        rotary, features = patched.visual.rot_pos_emb, patched.get_image_features
        self.assertIsNot(rotary.__func__, native_rotary)
        self.assertIsNot(features.__func__, native_features)
        self.assertIs(backbone.model.visual.rot_pos_emb.__func__, native_rotary)
        self.assertIs(backbone.model.get_image_features.__func__, native_features)
        _patch_qwen3_vl_b300_nvrtc(patched)
        self.assertIs(patched.visual.rot_pos_emb, rotary)
        self.assertIs(patched.get_image_features, features)
        batch = train.adapter.encode_train_batch(self.frame)
        train.to("cuda" if torch.cuda.is_available() else "cpu")
        attention = train.core_model.backbone.model.language_model.layers[0].self_attn
        flags = []
        with attention.register_forward_pre_hook(
            lambda *_: flags.append(torch.backends.cuda.cudnn_sdp_enabled())
        ):
            out = train.training_step(batch)
            self.assertTrue(torch.isfinite(out.loss))
            self.assertEqual(len(flags), 1)
            out.loss.backward()
        self.assertGreater(len(flags), 1)
        self.assertEqual(len(set(flags)), 1)
        train.cpu()
        self.assertEqual(
            [name for name, p in train.named_parameters() if p.requires_grad and p.grad is None], []
        )
        qwen = train.core_model.backbone
        for cfg in (
            qwen.model.config,
            qwen.model.config.vision_config,
            qwen.model.config.text_config,
        ):
            self.assertEqual(cfg._attn_implementation, "sdpa")
        self.assertFalse(qwen.model.language_model.norm.weight.requires_grad)
        backbone.language_model.layers.pop(-1)
        with torch.no_grad():
            reference = backbone.eval()(
                **batch["vl_input"], output_hidden_states=True, use_cache=False
            )
            torch.testing.assert_close(
                qwen.eval()(batch["vl_input"])["backbone_features"], reference.hidden_states[-1]
            )
        untied_config = qwen.backbone_config_dict()
        untied_config["tie_word_embeddings"] = untied_config["text_config"][
            "tie_word_embeddings"
        ] = False
        untied = Qwen3Backbone(backbone_config=untied_config, tune_llm=True, tune_visual=True)
        self.assertIsNot(
            untied.model.lm_head.weight, untied.model.language_model.embed_tokens.weight
        )
        self.assertFalse(untied.model.lm_head.weight.requires_grad)
        untied(batch["vl_input"])["backbone_features"].square().mean().backward()
        self.assertEqual(
            [name for name, p in untied.named_parameters() if p.requires_grad and p.grad is None],
            [],
        )

        # The head-only N1.7 distribution uses the standalone Qwen shards as its backbone.
        gr00t = self.root / "n1d7"
        gr00t.mkdir()
        train.core_config.to_json_file(gr00t / "config.json")
        save_file(
            {
                k: v
                for k, v in train.core_model.state_dict().items()
                if k.startswith("action_head.")
            },
            gr00t / "model.safetensors",
        )
        self.cfg.model.update(
            checkpoint=str(gr00t), backbone_path=str(base), init_from_backbone_only=False
        )
        strict = GrootModel.from_config(self.cfg, mode="train")
        for name, value in train.core_model.state_dict().items():
            torch.testing.assert_close(strict.core_model.state_dict()[name], value)
        strict.core_model.eval()
        expected = strict.core_model.sample_actions(
            batch["vl_input"],
            batch["action_input"],
            num_steps=2,
            rng=torch.Generator().manual_seed(42),
        )["action_pred"]
        expected = strict.adapter.decode_actions(expected, aux=batch).actions
        shutil.rmtree(base)
        shutil.rmtree(gr00t)
        artifact = self.save_artifact(strict)
        self.cfg.model.update(
            checkpoint=str(artifact / "deployment/pytorch/full_weights.pt"), backbone_path=None
        )
        finetuned = GrootModel(self.cfg, mode="train")
        for name, value in strict.core_model.state_dict().items():
            torch.testing.assert_close(finetuned.core_model.state_dict()[name], value)
        Path(self.cfg.data.norm_stats_path).unlink()
        with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
            policy = InferencePolicy(self.infer_config(artifact))
            actual = policy.predict_chunk(self.obs).actions
            cfg = self.infer_config(artifact)
            cfg.model.precision = "bf16"
            bf16 = InferencePolicy(cfg).model.core_model.backbone
            self.assertEqual({p.dtype for p in bf16.parameters()}, {torch.bfloat16})
            for rotary, original in (
                (bf16.model.visual.rotary_pos_emb, qwen.model.visual.rotary_pos_emb),
                (bf16.model.language_model.rotary_emb, qwen.model.language_model.rotary_emb),
            ):
                self.assertEqual(rotary.inv_freq.dtype, torch.float32)
                torch.testing.assert_close(rotary.inv_freq, original.inv_freq, atol=0, rtol=0)
            self.assertEqual(
                bf16.model.language_model.rotary_emb.original_inv_freq.dtype, torch.float32
            )
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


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


def save_tiny_processor(path):
    from transformers import (
        Qwen2TokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    specials = [
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
    ]
    vocab = {token: i for i, token in enumerate([*specials, *"Move"])}
    (path / "vocab.json").write_text(json.dumps(vocab))
    (path / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = Qwen2TokenizerFast(
        vocab_file=str(path / "vocab.json"),
        merges_file=str(path / "merges.txt"),
        additional_special_tokens=specials,
    )
    template = (
        "{% for item in messages[0]['content'] %}{% if item['type'] == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ item['text'] }}"
        "{% endif %}{% endfor %}"
    )
    processor = Qwen3VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(
            patch_size=2, merge_size=2, temporal_patch_size=1, min_pixels=64, max_pixels=64
        ),
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=template,
    )
    processor.save_pretrained(path)
    return tokenizer
