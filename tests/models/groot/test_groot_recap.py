"""Conditional training and offline inference for GR00T RECAP."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dobot_nexus.algorithms.recap.annotations import read_returns, write_labels
from dobot_nexus.algorithms.recap.configuration import load_offline_config
from dobot_nexus.algorithms.recap.data import build_frame_index
from dobot_nexus.algorithms.recap.labeling import run_returns
from dobot_nexus.algorithms.recap.targets import label_advantages
from dobot_nexus.core.artifacts import load_manifest
from dobot_nexus.core.config import load_config
from dobot_nexus.core.contracts import ObservationBatch, SamplingOptions
from dobot_nexus.inference import InferencePolicy
from dobot_nexus.models.groot.configuration_recap import MODEL_TARGET
from dobot_nexus.models.groot.data.recap import format_recap_prompt
from dobot_nexus.models.groot.modeling_recap import GrootReCapModel
from dobot_nexus.models.groot.torch_core.configuration import Gr00tN1d7CoreConfig
from dobot_nexus.training.bc_trainer import BCTrainer
from tests.algorithms.recap.fakes import FakeSource, offline_config
from tests.models.groot.fakes import ROOT, stub_core, tiny_config


class LeftPadTokenizer:
    padding_side = "left"
    pad_token_id = 7

    def __call__(self, texts, **kwargs):
        rows = []
        for text in texts:
            tokens = text.replace("<|image_pad|>", " <|image_pad|> ").split()
            rows.append([1 if t == "<|image_pad|>" else 16 + sum(map(ord, t)) % 40 for t in tokens])
        width = max(map(len, rows))
        ids = torch.tensor([[self.pad_token_id] * (width - len(row)) + row for row in rows])
        return {"input_ids": ids, "attention_mask": (ids != self.pad_token_id).long()}


class MockQwen3VLProcessor:
    """Four image tokens per image, matching a 4x4 grid and spatial merge size two."""

    image_token = "<|image_pad|>"

    def __init__(self):
        self.image_processor = SimpleNamespace(merge_size=2)
        self.tokenizer = LeftPadTokenizer()
        self.image_calls = 0

    def apply_chat_template(self, conversation, **kwargs):
        return " ".join(item.get("text", self.image_token) for item in conversation[0]["content"])

    def __call__(self, *, text, images, **kwargs):
        self.image_calls += 1
        expanded = [s.replace(self.image_token, self.image_token * 4) for s in text]
        return {
            **self.tokenizer(expanded),
            "image_grid_thw": torch.tensor([[1, 4, 4]] * len(images)),
            "pixel_values": torch.zeros(len(images) * 16, 8),
        }

    def save_pretrained(self, root):
        (root / "processor_config.json").write_text("{}")


class GrootReCapTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.offline = offline_config(self.root)
        run_returns(self.offline)
        index = build_frame_index(self.offline.dataset)
        write_labels(
            self.offline.annotation_dir,
            index=index,
            predicted_values=np.full(8, -0.5, dtype=np.float32),
            labels=label_advantages(
                np.arange(8, dtype=np.float32),
                index.task_indices,
                positive_ratio=0.3,
                interventions=read_returns(
                    self.offline.annotation_dir, expected_index=index
                ).interventions,
            ),
            value_checkpoint_id="groot_value_fixture",
            config=self.offline,
        )

        self.cfg = tiny_config(self.root, "groot_recap")
        self.cfg.model.recap.unconditional_prob = 0.0
        self.cfg.data.update(
            path=str(self.offline.dataset.path),
            format_version="v2.1",
            normalization="quantile",
            recap={"annotations": str(self.offline.annotation_dir)},
        )
        self.cfg.data.field_mapping.images = dict(self.offline.dataset.image_fields)
        torch.manual_seed(42)
        core = stub_core(Gr00tN1d7CoreConfig.from_dict(self.cfg.model))
        self.base_ckpt = self.root / "base.pt"
        torch.save(core.state_dict(), self.base_ckpt)
        self.cfg.model.checkpoint = str(self.base_ckpt)

    def test_offline_template_and_prompt_formatting_guard(self):
        offline_template = load_offline_config(ROOT / "examples/configs/recap/groot_offline.yaml")
        self.assertEqual(offline_template.advantage.n_step, 40)

        for formalize in (False, True):
            with self.assertRaisesRegex(ValueError, "Advantage:"):
                format_recap_prompt(
                    "Insert plug\nAdvantage: positive", "positive", formalize=formalize
                )
        self.assertEqual(
            format_recap_prompt("Insert Plug!", "positive", formalize=True),
            "insert plug\nAdvantage: positive",
        )

    def test_single_pass_image_encoding_and_left_aligned_qwen_token_parity(self):
        processor = MockQwen3VLProcessor()
        cfg = self.cfg
        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core):
            model = GrootReCapModel(cfg, mode="train", processor=processor)

        source = FakeSource(cfg.data.path, action_horizon=2)
        frame_short = {**source[0], "prompt": "plug"}
        frame_long = {**source[1], "prompt": "carefully align and insert the usb connector now"}
        processor.image_calls = 0
        collated = model.adapter.pipeline.collate_items([frame_short, frame_long])
        self.assertEqual(processor.image_calls, 1)

        base_ids = collated["vl_input"]["input_ids"]
        base_mask = collated["vl_input"]["attention_mask"]
        cond_ids = collated["condition_input_ids"]
        cond_mask = collated["condition_attention_mask"]
        self.assertEqual(base_ids.shape, cond_ids.shape)
        self.assertEqual(base_mask.shape, cond_mask.shape)

        full_proc = MockQwen3VLProcessor()
        images = [
            [frame[k] for k in model.groot_config.camera_mapping.values()]
            for frame in (frame_short, frame_long)
        ]
        pictures = [[model.adapter.pipeline._image(img) for img in row] for row in images]
        all_images = [img for row in pictures for img in row]
        cond_prompts = [
            format_recap_prompt(
                frame["prompt"],
                "positive" if pos else "negative",
                formalize=False,
            )
            for frame, pos in zip(
                (frame_short, frame_long), collated["positive"].tolist(), strict=True
            )
        ]
        expected_cond = full_proc(
            text=model.adapter.pipeline._chat_texts(pictures, cond_prompts),
            images=all_images,
            return_tensors="pt",
            padding=True,
        )
        torch.testing.assert_close(cond_ids, expected_cond["input_ids"])
        torch.testing.assert_close(cond_mask, expected_cond["attention_mask"].bool())

    def test_end_to_end_trainer_dropout_routing_artifact_and_offline_conditions(self):
        cfg = self.cfg
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", stub_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=MockQwen3VLProcessor(),
            ),
            patch(
                "dobot_nexus.models.groot.data.pipeline.build_source",
                FakeSource,
            ),
        ):
            for probability in (1.0, 0.0):
                cfg.model.recap["unconditional_prob"] = probability
                model = GrootReCapModel(cfg, mode="train", processor=MockQwen3VLProcessor())
                raw = next(iter(model.build_train_dataloader(cfg)))
                batch = model.adapter.encode_train_batch(raw)
                with patch.object(
                    model.core_model, "compute_loss", wraps=model.core_model.compute_loss
                ) as loss:
                    output = model.training_step(batch)
                expected = (
                    batch["vl_input"]["input_ids"] if probability else batch["condition_input_ids"]
                )
                torch.testing.assert_close(loss.call_args.args[0]["input_ids"], expected)
                self.assertEqual(
                    float(output.metrics["recap_conditioned_fraction"]), 1 - probability
                )

            artifact = Path(BCTrainer(cfg).run().checkpoint)
            manifest = load_manifest(artifact)
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["model"]["target"], MODEL_TARGET)
            self.base_ckpt.unlink()
            shutil.rmtree(self.offline.dataset.path)
            shutil.rmtree(self.offline.annotation_dir)

            obs = ObservationBatch.from_value(
                {
                    "state": np.array([1.0, 0.0], dtype=np.float32),
                    "images": {
                        name: np.zeros((16, 16, 3), dtype=np.uint8)
                        for name in ("base", "left_wrist", "right_wrist")
                    },
                    "prompt": "insert plug",
                }
            )
            predictions = {}
            for cond in ("base", "positive", "negative"):
                infer_cfg = load_config(
                    ROOT / "examples/configs/infer/groot_recap.yaml",
                    overrides=[
                        f"model.artifact={artifact}",
                        "runtime.device=cpu",
                        f"inference.recap.condition={cond}",
                    ],
                    expected_task="infer",
                )
                policy = InferencePolicy(infer_cfg)
                predictions[cond] = policy.predict_chunk(obs, SamplingOptions(seed=7)).actions

            self.assertEqual(predictions["positive"].shape, (1, 2, 2))
            self.assertFalse(np.allclose(predictions["base"], predictions["positive"]))
            self.assertFalse(np.allclose(predictions["positive"], predictions["negative"]))
