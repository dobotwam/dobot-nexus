"""Memory modulation, feature preparation and offline serving for GR00T."""

import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dobot_nexus.core.artifacts import load_manifest
from dobot_nexus.core.config import load_config, save_config
from dobot_nexus.inference.session import SessionOptions
from dobot_nexus.models.groot.memory import GrootMemoryModel
from dobot_nexus.models.groot.memory.checkpoint import is_memory_key
from dobot_nexus.models.groot.memory.feature_store import content_sha256
from dobot_nexus.models.groot.memory.infer import open_memory_session
from dobot_nexus.models.groot.memory.prepare import main as prepare
from dobot_nexus.models.groot.memory.server import MemoryConnection
from dobot_nexus.models.groot.memory.torch import GrootMemoryModulation
from dobot_nexus.models.groot.memory.torch_vision import TorchFrameTokenEncoder
from dobot_nexus.models.groot.torch_core.configuration import Gr00tN1d7CoreConfig
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core
from dobot_nexus.training.bc_trainer import BCTrainer
from tests.models.groot.fakes import ROOT, StubBackbone, StubProcessor, frame, tiny_config


def _write_mu_vision_npz(path: Path, *, seed: int = 7) -> str:
    """Create a valid miniature SigLIP mu/14 archive with exact Linen parameter layout."""
    rng = np.random.default_rng(seed)
    width, depth, heads, mlp_dim = 32, 1, 2, 128
    head_dim = width // heads
    num_patches = (224 // 14) ** 2
    out_dim = 2048

    def rand(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    tensors = {
        "embedding/kernel": rand(14, 14, 3, width),
        "embedding/bias": np.zeros((width,), dtype=np.float32),
        "pos_embedding": rand(1, num_patches, width),
        "Transformer/encoder_norm/scale": np.ones((width,), dtype=np.float32),
        "Transformer/encoder_norm/bias": np.zeros((width,), dtype=np.float32),
        "head/kernel": rand(width, out_dim),
        "head/bias": np.zeros((out_dim,), dtype=np.float32),
    }
    block = "Transformer/encoderblock"
    for norm in ("LayerNorm_0", "LayerNorm_1"):
        tensors[f"{block}/{norm}/scale"] = np.ones((depth, width), dtype=np.float32)
        tensors[f"{block}/{norm}/bias"] = np.zeros((depth, width), dtype=np.float32)
    tensors[f"{block}/MlpBlock_0/Dense_0/kernel"] = rand(depth, width, mlp_dim)
    tensors[f"{block}/MlpBlock_0/Dense_0/bias"] = np.zeros((depth, mlp_dim), dtype=np.float32)
    tensors[f"{block}/MlpBlock_0/Dense_1/kernel"] = rand(depth, mlp_dim, width)
    tensors[f"{block}/MlpBlock_0/Dense_1/bias"] = np.zeros((depth, width), dtype=np.float32)
    attn = f"{block}/MultiHeadDotProductAttention_0"
    for proj in ("query", "key", "value"):
        tensors[f"{attn}/{proj}/kernel"] = rand(depth, width, heads, head_dim)
        tensors[f"{attn}/{proj}/bias"] = np.zeros((depth, heads, head_dim), dtype=np.float32)
    tensors[f"{attn}/out/kernel"] = rand(depth, heads, head_dim, width)
    tensors[f"{attn}/out/bias"] = np.zeros((depth, width), dtype=np.float32)
    np.savez(path, **tensors)
    return content_sha256(path)


def _dit_core(config: Gr00tN1d7CoreConfig, **kwargs) -> Gr00tN1d7Core:
    return Gr00tN1d7Core(config, backbone=StubBackbone(), attention_backend="eager")


class GrootMemoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.vision = self.root / "vision.npz"
        self.digest = _write_mu_vision_npz(self.vision)
        self.cfg = tiny_config(self.root, "groot_memory")
        self.cfg.model.update(
            hidden_size=48,
            input_embedding_dim=48,
            attention_backend="eager",
            use_alternate_vl_dit=True,
            attend_text_every_n_blocks=1,
            diffusion_model_cfg=dict(
                positional_embeddings=None,
                num_layers=2,
                num_attention_heads=2,
                attention_head_dim=24,
                norm_type="ada_norm",
                dropout=0.0,
                final_dropout=False,
                output_dim=48,
                interleave_self_attention=True,
            ),
            memory_initialization="base",
            memory=dict(budget=32, camera="wrist", vision_checkpoint=str(self.vision)),
        )
        self.features = self.root / "features"
        self.cfg.data.update(memory_features=str(self.features), memory_dataset_id="tiny")
        self.frames = [frame(i) for i in range(4)]

    def prepare_store(self):
        meta = Path(self.cfg.data.path) / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text('{"fps": 10}')
        recipe = self.root / "recipe.yaml"
        save_config(self.cfg, recipe)
        with (
            patch.object(TorchFrameTokenEncoder, "_default_variant", "mu/14"),
            patch("dobot_nexus.models.groot.memory.prepare.build_source", return_value=self.frames),
        ):
            prepare(["--config", str(recipe), "--device", "cpu", "--batch-size", "2"])

    def test_zero_gate_and_two_step_learning(self):
        modulation = GrootMemoryModulation(hidden_dim=48)
        query = torch.randn(1, 3, 48)
        history = torch.randn(1, 5, 1024)
        mask = torch.tensor([[True, True, False, False, True]])
        torch.testing.assert_close(modulation(query, history, mask), query, rtol=0, atol=0)

        optimizer = torch.optim.SGD(modulation.parameters(), lr=0.1)
        for step in range(2):
            optimizer.zero_grad()
            modulation(query, history, mask).square().mean().backward()
            self.assertTrue(modulation.modulation.weight.grad.any())
            self.assertEqual(bool(modulation.attention.kv_weight.grad.any()), step == 1)
            optimizer.step()

        with torch.no_grad():
            expected = modulation(query, history, mask)
            cached = modulation.attention.prepare_memory(history)
            torch.testing.assert_close(modulation(query, history, mask, cached_kv=cached), expected)

    def test_frozen_encoder_and_prepare_cli_manifest(self):
        encoder = TorchFrameTokenEncoder(self.vision, expected_sha256=self.digest, _variant="mu/14")
        self.assertFalse(encoder.model.training)
        self.assertFalse(any(p.requires_grad for p in encoder.model.parameters()))
        tokens = encoder([self.frames[0]["rgb"]])
        self.assertEqual(tokens.shape, (1, 16, 2048))
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            TorchFrameTokenEncoder(self.vision, expected_sha256="0" * 64)

        self.prepare_store()
        manifest = json.loads((self.features / "manifest.json").read_text())
        self.assertEqual(manifest["feature_spec"]["vision_sha256"], self.digest)
        episode = manifest["episodes"]["0"]
        self.assertEqual(episode["frames"], len(self.frames))
        self.assertEqual(content_sha256(self.features / episode["file"]), episode["sha256"])
        np.testing.assert_allclose(
            np.load(self.features / episode["file"])[0], tokens[0], atol=1e-5
        )

    @unittest.skipUnless(find_spec("diffusers"), "requires GR00T Diffusers")
    def test_memory_only_training_and_offline_session(self):
        self.prepare_store()
        cfg = self.cfg
        base = _dit_core(Gr00tN1d7CoreConfig.from_dict(cfg.model))
        checkpoint = self.root / "base.pt"
        torch.save(base.state_dict(), checkpoint)
        cfg.model.update(
            checkpoint=str(checkpoint),
            tune_llm=False,
            tune_visual=False,
            tune_top_llm_layers=0,
            tune_projector=False,
            tune_diffusion_model=False,
            tune_vlln=False,
            tune_memory=True,
        )
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _dit_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=StubProcessor(),
            ),
            patch(
                "dobot_nexus.models.groot.data.pipeline.GrootPipeline.build_source",
                return_value=self.frames,
            ),
            patch.object(TorchFrameTokenEncoder, "_default_variant", "mu/14"),
        ):
            model = GrootMemoryModel(cfg, mode="train", processor=StubProcessor())
            trainable = [name for name, p in model.named_parameters() if p.requires_grad]
            self.assertTrue(trainable)
            self.assertTrue(all(is_memory_key(name) for name in trainable))

            artifact = Path(BCTrainer(cfg).run().checkpoint)
            manifest = load_manifest(artifact)
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(
                content_sha256(artifact / manifest["files"]["memory_vision"]), self.digest
            )
            self.vision.unlink()
            checkpoint.unlink()
            shutil.rmtree(self.features)
            infer = load_config(
                ROOT / "examples/configs/infer/groot_memory.yaml",
                [f"model.artifact={artifact}", "runtime.device=cpu"],
            )
            session = open_memory_session(
                infer, options=SessionOptions(execute_steps=1, seed=7, num_steps=3)
            )
            infer.inference["rtc"] = {
                "enabled": True, "async_execution": True, "execution_horizon": 2,
            }
            with self.assertRaisesRegex(ValueError, "MemorySession does not support"):
                open_memory_session(infer)
            obs = {
                "state": self.frames[0]["observation.state"],
                "images": {"wrist": self.frames[0]["rgb"]},
                "prompt": "Move",
            }
            blocks = session.policy.model.core_model.action_head.model.transformer_blocks
            with ExitStack() as stack:
                projections = []
                for block in blocks:
                    attention = block.memory_modulation.attention
                    spy = patch.object(attention, "prepare_memory", wraps=attention.prepare_memory)
                    projections.append(stack.enter_context(spy))
                self.assertEqual(session.predict_chunk(obs).actions.shape, (1, 2, 2))
                for project in projections:
                    project.assert_called_once()

            memory = session.policy.model.memory_config
            encoder = TorchFrameTokenEncoder(memory.vision_checkpoint, expected_sha256=self.digest)
            conn = MemoryConnection(
                session.policy, encoder, memory, execute_steps=1, num_steps=2, seed=7
            )
            self.assertEqual(
                conn.infer(
                    {
                        "add_buffer": True,
                        "history_wire_camera": conn.history_wire_camera,
                        "history_frames": [self.frames[0]["rgb"]],
                        "step_indices": [0],
                        "prompt": "Move",
                    }
                ),
                {"add_buffer_finished": True},
            )
            reply = conn.infer({**obs, "protocol": "nexus", "step_index": 1})
            self.assertEqual(reply["actions"].shape, (1, 2, 2))
            self.assertEqual(conn.infer({"reset": True}), {"reset_finished": True})

            weights = artifact / manifest["files"]["weights"]
            torch.save(base.state_dict(), weights)
            cfg.model.checkpoint = str(weights)
            cfg.model.memory["vision_checkpoint"] = str(
                artifact / manifest["files"]["memory_vision"]
            )
            with self.assertRaisesRegex(RuntimeError, "Missing GR00T checkpoint keys: .*memory"):
                GrootMemoryModel(cfg, mode="train", processor=StubProcessor())
