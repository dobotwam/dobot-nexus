"""Unit, integration, and adversarial contract tests for native GR00T-N1.7 RECAP."""

from __future__ import annotations

import json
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
from dobot_nexus.core.config import clone_config, load_config
from dobot_nexus.core.contracts import ObservationBatch, SamplingOptions
from dobot_nexus.inference import InferencePolicy
from dobot_nexus.models.groot.configuration_recap import MODEL_TARGET
from dobot_nexus.models.groot.data.recap import format_recap_prompt, route_vl_input
from dobot_nexus.models.groot.modeling_groot import GrootModel
from dobot_nexus.models.groot.modeling_recap import GrootReCapModel
from dobot_nexus.models.groot.torch_core.configuration import Gr00tN1d7CoreConfig
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core
from dobot_nexus.training.bc_trainer import BCTrainer
from tests.algorithms.recap.fakes import FakeSource, offline_config

ROOT = Path(__file__).resolve().parents[3]


class SensitiveStubBackbone(torch.nn.Module):
    """Backbone whose features depend deterministically on every unmasked token ID."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 8)
        self.image_token_id = 1

    def forward(self, inputs):
        ids = inputs["input_ids"].clamp(0, 63)
        mask = inputs["attention_mask"].bool()
        raw = self.embed(ids)
        features = raw * mask.unsqueeze(-1).to(dtype=raw.dtype)
        return {
            "backbone_features": features,
            "backbone_attention_mask": mask,
            "image_mask": ids == self.image_token_id,
        }

    def backbone_config_dict(self):
        return {"model_type": "test", "text_config": {"hidden_size": 8}}


class SensitiveStubDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)

    def forward(self, hidden_states, encoder_hidden_states, encoder_attention_mask=None, **kwargs):
        if encoder_attention_mask is not None:
            weights = encoder_attention_mask.to(dtype=encoder_hidden_states.dtype).unsqueeze(-1)
            pooled = (encoder_hidden_states * weights).sum(1, keepdim=True) / weights.sum(
                1, keepdim=True
            ).clamp_min(1.0)
        else:
            pooled = encoder_hidden_states.mean(1, keepdim=True)
        return self.proj(hidden_states + pooled) * 50.0


def _recap_stub_core(config, **kwargs):
    return Gr00tN1d7Core(
        config, backbone=SensitiveStubBackbone(), denoiser=SensitiveStubDenoiser()
    )


class _MockTokenizer:
    def __init__(self, tokenize_fn, *, pad_token_id: int = 0):
        self.padding_side = "left"
        self.pad_token_id = pad_token_id
        self._tokenize_fn = tokenize_fn

    def __call__(self, *args, **kwargs):
        return self._tokenize_fn(*args, **kwargs)


class MockQwen3VLProcessor:
    """Mimics Qwen3VLProcessor image-token expansion, image_processor, and left-padding."""

    image_token = "<|image_pad|>"

    def __init__(self, *, pad_token_id: int = 0):
        self.image_processor = SimpleNamespace(merge_size=2)
        self.image_calls = 0
        self.tokenizer = _MockTokenizer(self._tokenize, pad_token_id=pad_token_id)
        self._vocab = {
            "<|image_pad|>": 1,
            "Advantage:": 10,
            "positive": 11,
            "negative": 12,
        }

    def apply_chat_template(self, conversation, **kwargs):
        parts = []
        for item in conversation[0]["content"]:
            if item["type"] == "image":
                parts.append(self.image_token)
            else:
                parts.append(item["text"])
        return " ".join(parts)

    def _encode_one(self, text: str) -> list[int]:
        # Expand contiguous <|image_pad|><|image_pad|> occurrences cleanly too
        normalized = text.replace(self.image_token, f" {self.image_token} ")
        ids = []
        for token in normalized.split():
            if token in self._vocab:
                ids.append(self._vocab[token])
            else:
                ids.append(16 + (sum( map(ord, token) ) % 40))
        return ids

    def _tokenize(self, texts, *, return_tensors="pt", padding=True, **kwargs):
        rows = [self._encode_one(t) for t in texts]
        width = max(map(len, rows)) if padding else len(rows[0])
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.tensor(
            [[pad_id] * (width - len(r)) + r for r in rows], dtype=torch.long
        )
        attention_mask = torch.tensor(
            [[0] * (width - len(r)) + [1] * len(r) for r in rows], dtype=torch.long
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def __call__(self, *, text, images, return_tensors="pt", padding=True, **kwargs):
        self.image_calls += 1
        # Each image produces a (1, 4, 4) grid -> (1*4*4)//(2^2) = 4 image tokens
        grid = torch.tensor([[1, 4, 4]] * len(images), dtype=torch.long)
        merge_length = self.image_processor.merge_size**2
        expanded = []
        idx = 0
        for item in text:
            rendered = item
            while self.image_token in rendered:
                count = int(grid[idx].prod().item()) // merge_length
                rendered = rendered.replace(self.image_token, "<|placeholder|>" * count, 1)
                idx += 1
            expanded.append(rendered.replace("<|placeholder|>", self.image_token))
        tok = self._tokenize(expanded, return_tensors=return_tensors, padding=padding)
        return {
            **tok,
            "pixel_values": torch.zeros(len(images) * 16, 8, dtype=torch.float32),
            "image_grid_thw": grid,
        }

    def save_pretrained(self, root: Path):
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

        self.cfg = load_config(ROOT / "examples/configs/train/groot_recap.yaml")
        self.cfg.model.update(
            state_dim=2,
            action_dim=2,
            action_horizon=2,
            image_size=[16, 16],
            max_state_dim=4,
            max_action_dim=4,
            hidden_size=8,
            input_embedding_dim=8,
            backbone_embedding_dim=8,
            max_num_embodiments=4,
            embodiment_tag="libero_sim",
            precision="fp32",
            parameter_precision="fp32",
            recap={"schema_version": 2, "recipe": "dobot_acp_v1", "unconditional_prob": 0.0},
        )
        self.cfg.runtime.update(device="cpu", launcher="local", precision="fp32")
        self.cfg.runtime.fsdp.enabled = False
        self.cfg.train.update(
            gradient_checkpointing=False, max_steps=2, log_every=1, save_every=2, resume_limit=1
        )
        self.cfg.tracking.tensorboard.enabled = False
        self.cfg.scheduler.name = "constant"
        self.cfg.optim.lr = 1e-2
        self.cfg.data.update(
            path=str(self.offline.dataset.path),
            format_version="v2.1",
            batch_size=2,
            num_workers=0,
            drop_last=False,
            normalization="quantile",
            norm_stats_path=str(self.root / "stats.json"),
            recap={"annotations": str(self.offline.annotation_dir)},
        )
        self.cfg.data.field_mapping.images = dict(self.offline.dataset.image_fields)
        stats = dict(mean=[0.0, 0.0], std=[1.0, 1.0], q01=[-1.0, -2.0], q99=[4.0, 8.0])
        Path(self.cfg.data.norm_stats_path).write_text(
            json.dumps({"norm_stats": {"state": stats, "actions": stats}})
        )

        # Save initial base checkpoint
        base_cfg = clone_config(self.cfg)
        base_cfg.model.target = "dobot_nexus.models.groot.modeling_groot:GrootModel"
        base_cfg.model.pop("recap", None)
        base_cfg.data.pop("recap", None)
        torch.manual_seed(42)
        core = _recap_stub_core(Gr00tN1d7CoreConfig.from_dict(base_cfg.model))
        base_model = GrootModel(
            base_cfg, mode="train", core_model=core, processor=MockQwen3VLProcessor()
        )
        self.base_ckpt = self.root / "base_recap.pt"
        torch.save(base_model.core_model.state_dict(), self.base_ckpt)
        self.cfg.model.checkpoint = str(self.base_ckpt)

    def test_offline_template_and_prompt_formatting_adversarial_cases(self):
        offline_template = load_offline_config(ROOT / "examples/configs/recap/groot_offline.yaml")
        self.assertEqual(offline_template.advantage.n_step, 40)
        train_template = load_config(ROOT / "examples/configs/train/groot_recap.yaml")
        self.assertEqual(train_template.data.format_version, "v2.1")

        for formalize in (False, True):
            with self.assertRaisesRegex(ValueError, "Advantage:"):
                format_recap_prompt(
                    "Insert plug\nAdvantage: positive", "positive", formalize=formalize
                )
            with self.assertRaisesRegex(ValueError, "Advantage:"):
                format_recap_prompt("advantage : cheat", "base", formalize=formalize)

        with self.assertRaisesRegex(ValueError, "empty after formalize_language"):
            format_recap_prompt("!!! ???", "positive", formalize=True)

        self.assertEqual(
            format_recap_prompt("Insert Plug!", "positive", formalize=True),
            "insert plug\nAdvantage: positive",
        )
        self.assertEqual(
            format_recap_prompt("Insert Plug!", "negative", formalize=False),
            "Insert Plug!\nAdvantage: negative",
        )

    def test_single_pass_image_encoding_and_left_aligned_qwen_token_parity(self):
        processor = MockQwen3VLProcessor(pad_token_id=7)
        cfg = clone_config(self.cfg)
        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _recap_stub_core):
            model = GrootReCapModel(cfg, mode="train", processor=processor)

        source = FakeSource(cfg.data.path, action_horizon=2)
        # Use variable-length prompts in the same batch to stress left-padding alignment
        frame_short = {**source[0], "prompt": "plug"}
        frame_long = {**source[1], "prompt": "carefully align and insert the usb connector now"}
        processor.image_calls = 0
        collated = model.adapter.pipeline.collate_items([frame_short, frame_long])
        # Image processor ran ONCE for the batch, not twice!
        self.assertEqual(processor.image_calls, 1)

        base_ids = collated["vl_input"]["input_ids"]
        base_mask = collated["vl_input"]["attention_mask"]
        cond_ids = collated["condition_input_ids"]
        cond_mask = collated["condition_attention_mask"]
        self.assertEqual(base_ids.shape, cond_ids.shape)
        self.assertEqual(base_mask.shape, cond_mask.shape)

        # Verify fast image_grid_thw token expansion matches full processor.__call__ exactly
        full_proc = MockQwen3VLProcessor(pad_token_id=7)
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

        # Every sample's <|image_pad|> count (token id 1) must stay invariant under routing
        routed = route_vl_input(
            collated["vl_input"],
            cond_ids,
            cond_mask,
            torch.tensor([True, False], dtype=torch.bool),
        )
        self.assertEqual(
            (routed["input_ids"] == 1).sum(dim=1).tolist(),
            (base_ids == 1).sum(dim=1).tolist(),
        )
        self.assertIs(routed["pixel_values"], collated["vl_input"]["pixel_values"])

        # Over-capacity sequence must raise ValueError
        over_cfg = clone_config(cfg)
        over_cfg.model.vl_self_attention_cfg = {
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "max_num_positional_embeddings": 8,
            "positional_embeddings": "sinusoidal",
        }
        over_core = _recap_stub_core(Gr00tN1d7CoreConfig.from_dict(over_cfg.model))
        over_model = GrootReCapModel(
            over_cfg,
            mode="train",
            core_model=over_core,
            processor=MockQwen3VLProcessor(),
        )
        with self.assertRaisesRegex(ValueError, "positional embedding capacity"):
            over_model.adapter.pipeline.collate_items([frame_short, frame_long])

    def test_route_vl_input_and_config_adversarial_validations(self):
        vl = {
            "input_ids": torch.ones(2, 4, dtype=torch.long),
            "attention_mask": torch.ones(2, 4, dtype=torch.long),
        }
        with self.assertRaisesRegex(ValueError, "disagree"):
            route_vl_input(
                vl,
                torch.ones(2, 5, dtype=torch.long),
                torch.ones(2, 4, dtype=torch.bool),
                torch.ones(2, dtype=torch.bool),
            )
        with self.assertRaisesRegex(ValueError, "disagree"):
            route_vl_input(
                vl,
                torch.ones(2, 4, dtype=torch.long),
                torch.ones(2, 4, dtype=torch.long),  # non-bool mask
                torch.ones(2, dtype=torch.bool),
            )

        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _recap_stub_core):
            bad_horizon = clone_config(self.cfg)
            bad_horizon.model.action_horizon = 5
            with self.assertRaisesRegex(ValueError, "n_step"):
                GrootReCapModel(bad_horizon, mode="train", processor=MockQwen3VLProcessor())

            bad_cam = clone_config(self.cfg)
            imgs = bad_cam.data.field_mapping.images
            imgs["left_wrist"], imgs["right_wrist"] = imgs["right_wrist"], imgs["left_wrist"]
            with self.assertRaisesRegex(ValueError, "image_fields|camera mapping"):
                GrootReCapModel(bad_cam, mode="train", processor=MockQwen3VLProcessor())

            # Order-only swap (preserving exact camera->column pairs) must ALSO fail!
            reordered_cam = clone_config(self.cfg)
            orig_imgs = dict(self.cfg.data.field_mapping.images)
            reordered_cam.data.field_mapping.images = {
                k: orig_imgs[k] for k in ("base", "right_wrist", "left_wrist")
            }
            with self.assertRaisesRegex(ValueError, "camera mapping and order must match"):
                GrootReCapModel(reordered_cam, mode="train", processor=MockQwen3VLProcessor())

            bad_norm = clone_config(self.cfg)
            bad_norm.data.normalization = "zscore"
            with self.assertRaisesRegex(ValueError, "quantile"):
                GrootReCapModel(bad_norm, mode="train", processor=MockQwen3VLProcessor())

            bad_cfg = clone_config(self.cfg)
            bad_cfg["inference"] = {"guidance_scale": 2.0}
            with self.assertRaisesRegex(ValueError, "guidance_scale"):
                GrootReCapModel(bad_cfg, mode="train", processor=MockQwen3VLProcessor())

    def test_end_to_end_trainer_dropout_routing_artifact_and_offline_conditions(self):
        cfg = clone_config(self.cfg)
        cfg.exp.output_dir = str(self.root / "runs")
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _recap_stub_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=MockQwen3VLProcessor(),
            ),
            patch(
                "dobot_nexus.models.groot.data.pipeline.build_source",
                FakeSource,
            ),
        ):
            # Verify unconditional_prob=0.0 vs 1.0 routing and model_kwargs forwarding
            model_cond = GrootReCapModel(cfg, mode="train", processor=MockQwen3VLProcessor())
            loader = model_cond.build_train_dataloader(cfg)
            raw = next(iter(loader))
            batch = model_cond.adapter.encode_train_batch(raw)

            torch.manual_seed(5)
            out_cond = model_cond.training_step(batch)
            self.assertEqual(float(out_cond.metrics["recap_conditioned_fraction"]), 1.0)
            torch.manual_seed(5)
            expected_cond = GrootModel.training_step(
                model_cond,
                {
                    "vl_input": route_vl_input(
                        batch["vl_input"],
                        batch["condition_input_ids"],
                        batch["condition_attention_mask"],
                        torch.ones_like(batch["positive"]),
                    ),
                    "action_input": batch["action_input"],
                },
            )
            # Note: select_condition draws 1 rand tensor before super().training_step; check spy
            extras = {"memory_inputs": (torch.zeros(1), torch.ones(1), torch.ones(1))}
            with patch.object(
                model_cond.core_model,
                "compute_loss",
                return_value={"loss": torch.tensor(0.5, requires_grad=True)},
            ) as spy:
                model_cond.training_step({**batch, "model_kwargs": extras})
                self.assertEqual(len(spy.call_args.kwargs["memory_inputs"]), 3)

            cfg_uncond = clone_config(cfg)
            cfg_uncond.model.recap.unconditional_prob = 1.0
            model_uncond = GrootReCapModel(
                cfg_uncond, mode="train", processor=MockQwen3VLProcessor()
            )
            out_uncond = model_uncond.training_step(batch)
            self.assertEqual(float(out_uncond.metrics["recap_conditioned_fraction"]), 0.0)
            del expected_cond

            # Full BCTrainer run -> Schema v2 Artifact -> resume
            result = BCTrainer(cfg).run()
            artifact = Path(result.checkpoint)
            manifest = load_manifest(artifact)
            self.assertEqual(manifest["model"]["target"], MODEL_TARGET)
            self.assertEqual(manifest["model"]["recap"]["unconditional_prob"], 0.0)
            self.assertEqual(
                manifest["model"]["recap"]["positive_tag"], "Advantage: positive"
            )
            self.assertIn("recap_annotations", manifest["model"])
            self.assertEqual(
                manifest["model"]["recap_annotations"]["value_checkpoint_id"],
                "groot_value_fixture",
            )

            resumed = clone_config(cfg)
            resumed.train.update(resume_from="auto", trust_resume_checkpoint=True)
            self.assertEqual(BCTrainer(resumed).run().global_step, 2)

            # Fine-tuning GrootReCapModel from a delta-action BC Artifact must preserve delta!
            bc_delta_cfg = clone_config(cfg)
            bc_delta_cfg.exp.name = "bc_delta_recap_source"
            bc_delta_cfg.model.target = "dobot_nexus.models.groot.modeling_groot:GrootModel"
            bc_delta_cfg.model.checkpoint = str(self.base_ckpt)
            bc_delta_cfg.model.pop("recap", None)
            bc_delta_cfg.data.pop("recap", None)
            bc_delta_cfg.data.transforms = {
                "action": {"type": "delta", "delta_mask": [True, False]}
            }
            bc_delta_art = Path(BCTrainer(bc_delta_cfg).run().checkpoint)

            stock_recap = load_config(
                ROOT / "examples/configs/train/groot_recap.yaml",
                overrides=[
                    f"exp.output_dir={self.root / 'runs'}",
                    "exp.name=recap_from_delta_bc",
                    f"data.path={self.cfg.data.path}",
                    f"data.norm_stats_path={self.cfg.data.norm_stats_path}",
                    f"data.recap.annotations={self.offline.annotation_dir}",
                    f"data.field_mapping.images={dict(self.offline.dataset.image_fields)!r}",
                    "data.batch_size=2",
                    "data.num_workers=0",
                    "data.drop_last=false",
                    f"model.checkpoint={bc_delta_art}",
                    "model.precision=fp32",
                    "runtime.device=cpu",
                    "runtime.launcher=local",
                    "runtime.precision=fp32",
                    "runtime.fsdp.enabled=false",
                    "train.gradient_checkpointing=false",
                    "train.max_steps=1",
                    "train.save_every=1",
                    "train.resume_limit=0",
                    "tracking.tensorboard.enabled=false",
                ],
                expected_task="train",
            )
            recap_delta_art = Path(BCTrainer(stock_recap).run().checkpoint)
            saved_recap_delta = load_config(
                recap_delta_art / "config_resolved.yaml", expected_task="train"
            )
            self.assertEqual(saved_recap_delta.data.transforms.action.type, "delta")
            self.assertEqual(saved_recap_delta.data.transforms.action.delta_mask, [True, False])
            self.assertEqual(
                Path(saved_recap_delta.model.processor_path).resolve(),
                (bc_delta_art / "deployment/processor").resolve(),
            )
            delta_policy = InferencePolicy(
                load_config(
                    ROOT / "examples/configs/infer/groot_recap.yaml",
                    overrides=[
                        f"model.artifact={recap_delta_art}",
                        "runtime.device=cpu",
                        "inference.recap.condition=positive",
                    ],
                    expected_task="infer",
                )
            )
            dec_zero = delta_policy.model.adapter.decode_actions(
                np.zeros((1, 2, 2), dtype=np.float32),
                aux={"raw_state": torch.tensor([[0.0, 0.0]])},
            ).actions
            dec_offset = delta_policy.model.adapter.decode_actions(
                np.zeros((1, 2, 2), dtype=np.float32),
                aux={"raw_state": torch.tensor([[10.0, 20.0]])},
            ).actions
            np.testing.assert_allclose(dec_offset - dec_zero, [[[10.0, 0.0], [10.0, 0.0]]])

            # Remove source dataset & annotations: Artifact inference must be 100% standalone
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

            # Overriding trained model.recap on Artifact inference must fail
            bad_infer = load_config(
                ROOT / "examples/configs/infer/groot_recap.yaml",
                overrides=[f"model.artifact={artifact}", "runtime.device=cpu"],
                expected_task="infer",
            )
            bad_infer.model["recap"] = {"unconditional_prob": 0.5}
            with self.assertRaisesRegex(ValueError, "Cannot override the trained RECAP"):
                InferencePolicy(bad_infer)


if __name__ == "__main__":
    unittest.main()
