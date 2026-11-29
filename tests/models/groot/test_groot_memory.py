"""Unit, integration, and adversarial contract tests for native GR00T-N1.7 Memory."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from dobot_nexus.core.artifacts import load_manifest
from dobot_nexus.core.config import clone_config, load_config
from dobot_nexus.core.contracts import ObservationBatch, SamplingOptions
from dobot_nexus.inference import InferencePolicy
from dobot_nexus.inference.session import SessionOptions
from dobot_nexus.models.groot.memory import (
    GrootMemoryModel,
    MemoryConfig,
    MemoryObservationBatch,
    MemorySession,
    MemorySnapshot,
)
from dobot_nexus.models.groot.memory.checkpoint import export_memory_artifacts, is_memory_key
from dobot_nexus.models.groot.memory.feature_store import content_sha256, write_episode
from dobot_nexus.models.groot.memory.infer import open_memory_session
from dobot_nexus.models.groot.memory.prepare import prepare_features
from dobot_nexus.models.groot.memory.server import MemoryConnection, MemoryWebsocketServer
from dobot_nexus.models.groot.memory.torch import (
    GrootMemoryAttention,
    GrootMemoryModulation,
    apply_rope,
)
from dobot_nexus.models.groot.memory.torch_vision import SigLIPViT, TorchFrameTokenEncoder
from dobot_nexus.models.groot.modeling_groot import GrootModel
from dobot_nexus.models.groot.torch_core.configuration import Gr00tN1d7CoreConfig
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core
from dobot_nexus.training.bc_trainer import BCTrainer

from .test_groot_bc import StubBackbone, StubProcessor

ROOT = Path(__file__).resolve().parents[3]
HAS_DIFFUSERS = find_spec("diffusers") is not None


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


@unittest.skipUnless(
    HAS_DIFFUSERS or os.environ.get("NEXUS_REQUIRE_GROOT_DEPS") == "1",
    "diffusers is required for GR00T DiT Memory tests",
)
class GrootMemoryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vision_npz = self.root / "vision.npz"
        self.vision_sha = _write_mu_vision_npz(self.vision_npz)
        self.features_dir = self.root / "features"
        self.dataset_id = "groot_memory_fixture_v1"

        self.cfg = load_config(ROOT / "examples/configs/train/groot_memory.yaml")
        self.cfg.model.update(
            state_dim=2,
            action_dim=2,
            action_horizon=2,
            image_size=[16, 16],
            max_state_dim=4,
            max_action_dim=4,
            hidden_size=48,
            input_embedding_dim=48,
            backbone_embedding_dim=8,
            max_num_embodiments=4,
            embodiment_tag="libero_sim",
            precision="fp32",
            parameter_precision="fp32",
            attention_backend="eager",
            use_alternate_vl_dit=True,
            attend_text_every_n_blocks=1,
            diffusion_model_cfg={
                "positional_embeddings": None,
                "num_layers": 2,
                "num_attention_heads": 2,
                "attention_head_dim": 24,
                "norm_type": "ada_norm",
                "dropout": 0.0,
                "final_dropout": False,
                "output_dim": 48,
                "interleave_self_attention": True,
            },
            memory_initialization="base",
            memory={
                "budget": 32,
                "window_frames": None,
                "max_frames": 64,
                "camera": "base",
                "vision_checkpoint": str(self.vision_npz),
            },
        )
        self.cfg.runtime.update(device="cpu", launcher="local", precision="fp32")
        self.cfg.runtime.fsdp.enabled = False
        self.cfg.train.update(gradient_checkpointing=False, resume_limit=1)
        self.cfg.tracking.tensorboard.enabled = False
        self.cfg.data.update(
            path=str(self.root / "dataset"),
            batch_size=2,
            num_workers=0,
            drop_last=False,
            normalization="quantile",
            memory_features=str(self.features_dir),
            memory_dataset_id=self.dataset_id,
            norm_stats_path=str(self.root / "stats.json"),
        )
        self.cfg.data.field_mapping.images = {"base": "observation.images.top_camera"}
        stats = dict(mean=[0.0, 0.0], std=[1.0, 1.0], q01=[-1.0, -2.0], q99=[1.0, 2.0])
        Path(self.cfg.data.norm_stats_path).write_text(
            json.dumps({"norm_stats": {"state": stats, "actions": stats}})
        )

        # Write 2 episodes into FrameFeatureStore schema v2
        mem_cfg = MemoryConfig(
            budget=32,
            camera="base",
            vision_checkpoint=str(self.vision_npz),
            vision_sha256=self.vision_sha,
        )
        rng = np.random.default_rng(11)
        for ep, length in ((0, 4), (1, 3)):
            write_episode(
                self.features_dir,
                ep,
                rng.standard_normal((length, 16, 2048)).astype(np.float32),
                [0] * length,
                config=mem_cfg,
                dataset_id=self.dataset_id,
                image_field="observation.images.top_camera",
                language_field="task",
                schema_version=2,
            )

        self.frames = [
            {
                "episode_index": 0,
                "frame_index": idx,
                "observation.state": np.array([0.2 * idx, -0.1 * idx], dtype=np.float32),
                "observation.images.top_camera": np.full(
                    (16, 16, 3), 20 * (idx + 1), dtype=np.uint8
                ),
                "action": np.array([[0.5, -0.5], [0.25, 0.75]], dtype=np.float32),
                "task": "Press the red button",
            }
            for idx in range(4)
        ]

        # Save a clean base GR00T BC checkpoint for initialization tests
        base_cfg = load_config(ROOT / "examples/configs/train/groot.yaml")
        for key in (
            "state_dim",
            "action_dim",
            "action_horizon",
            "image_size",
            "max_state_dim",
            "max_action_dim",
            "hidden_size",
            "input_embedding_dim",
            "backbone_embedding_dim",
            "max_num_embodiments",
            "embodiment_tag",
            "precision",
            "parameter_precision",
            "attention_backend",
            "use_alternate_vl_dit",
            "attend_text_every_n_blocks",
            "diffusion_model_cfg",
        ):
            base_cfg.model[key] = clone_config({"v": self.cfg.model[key]})["v"]
        base_cfg.runtime.precision = "fp32"
        base_cfg.data.field_mapping.images = {"base": "observation.images.top_camera"}
        base_cfg.data.norm_stats_path = self.cfg.data.norm_stats_path
        torch.manual_seed(123)
        base_core = _dit_core(Gr00tN1d7CoreConfig.from_dict(base_cfg.model))
        self.base_model = GrootModel(
            base_cfg, mode="train", core_model=base_core, processor=StubProcessor()
        )
        self.base_ckpt = self.root / "base_bc.pt"
        torch.save(self.base_model.core_model.state_dict(), self.base_ckpt)
        self.cfg.model.checkpoint = str(self.base_ckpt)

    def test_step_zero_exact_identity_and_two_step_learning_across_widths(self):
        """Zero-initialized modulation must preserve exact BC outputs at step 0 and learn."""
        for width in (48, 1536):
            with self.subTest(dit_width=width):
                modulation = GrootMemoryModulation(apply_rope, hidden_dim=width, memory_dim=1024)
                x = torch.randn(2, 5, width)
                mem = torch.randn(2, 32, 1024)
                mask = torch.ones(2, 32, dtype=torch.bool)
                mask[:, 16:] = False
                out = modulation(x, mem, mask)
                torch.testing.assert_close(out, x, rtol=0, atol=0)

        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _dit_core):
            mem_train = GrootMemoryModel(self.cfg, mode="train", processor=StubProcessor())
            mem_ckpt = self.root / "mem_step0.pt"
            torch.save(mem_train.core_model.state_dict(), mem_ckpt)

            # Compare BC vs Memory step-0 predictions bit-for-bit
            bc_infer_cfg = clone_config(self.cfg)
            bc_infer_cfg.task = "infer"
            bc_infer_cfg.model.target = "dobot_nexus.models.groot.modeling_groot:GrootModel"
            bc_infer_cfg.model.pop("memory", None)
            bc_infer_cfg.model.pop("memory_initialization", None)
            bc_infer = GrootModel(bc_infer_cfg, mode="infer", processor=StubProcessor())

            mem_infer_cfg = clone_config(self.cfg)
            mem_infer_cfg.task = "infer"
            mem_infer_cfg.model.checkpoint = str(mem_ckpt)
            mem_infer = GrootMemoryModel(mem_infer_cfg, mode="infer", processor=StubProcessor())

            obs = ObservationBatch.from_value(
                {
                    "state": self.frames[0]["observation.state"],
                    "images": {"base": self.frames[0]["observation.images.top_camera"]},
                    "prompt": "Press the red button",
                }
            )
            snap_a = MemorySnapshot(
                features=np.ones((1, 32, 2048), dtype=np.float32),
                positions=np.zeros((1, 32, 768), dtype=np.float32),
                mask=np.array([[True] * 16 + [False] * 16], dtype=np.bool_),
            )
            mem_obs_a = MemoryObservationBatch(
                images=obs.images, state=obs.state, prompt=obs.prompt, memory=snap_a
            )
            bc_actions = bc_infer.predict_action_chunk(obs, SamplingOptions(seed=99)).actions
            mem_actions_0 = mem_infer.predict_action_chunk(
                mem_obs_a, SamplingOptions(seed=99)
            ).actions
            np.testing.assert_array_equal(mem_actions_0, bc_actions)

            # Run 2 optimizer steps so modulation.weight (step 1) and attention/encoder (step 2)
            # all update, then confirm distinct histories produce distinct predictions!
            opt = torch.optim.AdamW(mem_train.parameters(), lr=1e-2)
            batch = mem_train.adapter.encode_train_batch(self.frames[:2])
            encoder_before = mem_train.core_model.action_head.memory_encoder.pos_proj.weight.clone()
            for _ in range(2):
                opt.zero_grad()
                loss = mem_train.training_step(batch).loss
                loss.backward()
                opt.step()
            self.assertFalse(
                torch.equal(
                    encoder_before,
                    mem_train.core_model.action_head.memory_encoder.pos_proj.weight,
                )
            )
            torch.save(mem_train.core_model.state_dict(), mem_ckpt)
            trained_infer = GrootMemoryModel(
                mem_infer_cfg, mode="infer", processor=StubProcessor()
            )
            snap_b = MemorySnapshot(
                features=np.full((1, 32, 2048), -2.5, dtype=np.float32),
                positions=np.ones((1, 32, 768), dtype=np.float32),
                mask=np.ones((1, 32), dtype=np.bool_),
            )
            mem_obs_b = MemoryObservationBatch(
                images=obs.images, state=obs.state, prompt=obs.prompt, memory=snap_b
            )
            pred_a = trained_infer.predict_action_chunk(
                mem_obs_a, SamplingOptions(seed=99)
            ).actions
            pred_b = trained_infer.predict_action_chunk(
                mem_obs_b, SamplingOptions(seed=99)
            ).actions
            self.assertFalse(np.allclose(pred_a, pred_b))

    def test_kv_cache_parity_and_once_per_request_projection(self):
        from dobot_nexus.models.groot.memory.position import (
            encode_relative_positions,
            position_embeddings,
        )

        pos = encode_relative_positions([0, 4, 9])
        self.assertEqual(pos.shape, (3, 16, 768))
        torch.testing.assert_close(
            torch.from_numpy(pos), torch.from_numpy(position_embeddings([0, 4, 9]))
        )

        torch.manual_seed(7)
        attention = GrootMemoryAttention(apply_rope, hidden_dim=48, memory_dim=1024).eval()
        mask = torch.tensor([[True, True, False, True, False]])
        with torch.inference_mode():
            for q_dtype, m_dtype in (
                (torch.float32, torch.float32),
                (torch.bfloat16, torch.bfloat16),
                (torch.float32, torch.bfloat16),
                (torch.bfloat16, torch.float32),
            ):
                query = torch.randn(1, 3, 48, dtype=q_dtype)
                history = torch.randn(1, 5, 1024, dtype=m_dtype)
                cached = attention.prepare_memory(history)
                expected = attention(query, history, mask)
                actual = attention(query, history, mask, cached_kv=cached)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _dit_core):
            train_model = GrootMemoryModel(self.cfg, mode="train", processor=StubProcessor())
            ckpt = self.root / "kv_check.pt"
            torch.save(train_model.core_model.state_dict(), ckpt)
            infer_cfg = clone_config(self.cfg)
            infer_cfg.task = "infer"
            infer_cfg.model.checkpoint = str(ckpt)
            infer_model = GrootMemoryModel(infer_cfg, mode="infer", processor=StubProcessor())

        blocks = infer_model.core_model.action_head.model.transformer_blocks
        spies = []
        for block in blocks:
            spy = Mock(wraps=block.memory_modulation.attention.prepare_memory)
            block.memory_modulation.attention.prepare_memory = spy
            spies.append(spy)

        snap = MemorySnapshot(
            features=np.ones((1, 32, 2048), dtype=np.float32),
            positions=np.zeros((1, 32, 768), dtype=np.float32),
            mask=np.ones((1, 32), dtype=np.bool_),
        )
        obs = MemoryObservationBatch(
            images={"base": self.frames[0]["observation.images.top_camera"][None]},
            state=self.frames[0]["observation.state"][None],
            prompt=["Press the red button"],
            memory=snap,
        )
        infer_model.predict_action_chunk(obs, SamplingOptions(seed=5, num_steps=4))
        for spy in spies:
            # 4 denoising steps, but prepare_memory runs ONCE per block!
            self.assertEqual(spy.call_count, 1)

        # Training mode must reject history KV caching
        infer_model.core_model.action_head.train()
        with self.assertRaisesRegex(RuntimeError, "eval mode"):
            infer_model.core_model.action_head.sample_actions_with_features(
                backbone_features=torch.zeros(1, 3, 8),
                state_features=torch.zeros(1, 1, 48),
                embodiment_id=2,
                backbone_output={
                    "backbone_attention_mask": torch.ones(1, 3, dtype=torch.bool),
                    "image_mask": torch.tensor([[True, False, False]]),
                },
                memory_tokens=torch.zeros(1, 32, 1024),
                memory_mask=torch.ones(1, 32, dtype=torch.bool),
                _cache_memory=True,
            )

    def test_gradient_checkpointing_and_selective_memory_tuning(self):
        cfg_plain = clone_config(self.cfg)
        cfg_ckpt = clone_config(self.cfg)
        cfg_ckpt.train.gradient_checkpointing = True
        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _dit_core):
            torch.manual_seed(21)
            m_plain = GrootMemoryModel(cfg_plain, mode="train", processor=StubProcessor())
            # Give modulation non-zero weights so step-1 gradients flow into encoder & attention
            for block in m_plain.core_model.action_head.model.transformer_blocks:
                torch.nn.init.normal_(block.memory_modulation.modulation.weight, std=0.05)
            shared_ckpt = self.root / "shared_mem.pt"
            torch.save(m_plain.core_model.state_dict(), shared_ckpt)
            cfg_ckpt.model.checkpoint = str(shared_ckpt)
            m_ckpt = GrootMemoryModel(cfg_ckpt, mode="train", processor=StubProcessor())

            batch = m_plain.adapter.encode_train_batch(self.frames[:2])
            torch.manual_seed(99)
            loss_plain = m_plain.training_step(batch).loss
            loss_plain.backward()
            torch.manual_seed(99)
            loss_ckpt = m_ckpt.training_step(batch).loss
            loss_ckpt.backward()
            torch.testing.assert_close(loss_plain, loss_ckpt)
            for (name, p1), (_, p2) in zip(
                m_plain.named_parameters(), m_ckpt.named_parameters(), strict=True
            ):
                if p1.requires_grad:
                    self.assertIsNotNone(p1.grad, name)
                    torch.testing.assert_close(p1.grad, p2.grad, msg=name)

            # Freeze projector, DiT, VLLN, and LLM — keep ONLY memory trainable
            frozen_cfg = clone_config(self.cfg)
            frozen_cfg.train.gradient_checkpointing = True
            frozen_cfg.model.update(
                tune_llm=False,
                tune_visual=False,
                tune_top_llm_layers=0,
                tune_projector=False,
                tune_diffusion_model=False,
                tune_vlln=False,
                tune_memory=True,
            )
            m_mem_only = GrootMemoryModel(frozen_cfg, mode="train", processor=StubProcessor())
            trainable = {
                name for name, param in m_mem_only.named_parameters() if param.requires_grad
            }
            self.assertTrue(trainable)
            self.assertTrue(all(is_memory_key(name) for name in trainable))
            m_mem_only.core_model.action_head.set_frozen_modules_to_eval_mode()
            dit = m_mem_only.core_model.action_head.model
            self.assertFalse(dit.training)
            for block in dit.transformer_blocks:
                self.assertTrue(block.memory_modulation.training)
            ckpt_calls = []
            orig_ckpt = getattr(dit, "_gradient_checkpointing_func", None)
            if orig_ckpt is not None:

                def _count_ckpt(fn, *a, **kw):
                    ckpt_calls.append(1)
                    return orig_ckpt(fn, *a, **kw)

                dit._gradient_checkpointing_func = _count_ckpt
            with patch(
                "dobot_nexus.models.groot.torch_core.dit.checkpoint",
                wraps=torch.utils.checkpoint.checkpoint,
            ) as fallback_ckpt:
                loss_mem = m_mem_only.training_step(batch).loss
                loss_mem.backward()
                total_ckpt = len(ckpt_calls) + fallback_ckpt.call_count
                self.assertEqual(total_ckpt, len(dit.transformer_blocks))

    def test_checkpoint_adversarial_validation_and_vision_tamper_protection(self):
        with patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _dit_core):
            # 1. memory_initialization='trained' must reject base BC checkpoint
            trained_cfg = clone_config(self.cfg)
            trained_cfg.model.memory_initialization = "trained"
            with self.assertRaisesRegex(RuntimeError, "Missing GR00T checkpoint keys"):
                GrootMemoryModel(trained_cfg, mode="train", processor=StubProcessor())

            # 2. Invalid memory_initialization value
            bad_init = clone_config(self.cfg)
            bad_init.model.memory_initialization = "random"
            with self.assertRaisesRegex(ValueError, "memory_initialization"):
                GrootMemoryModel(bad_init, mode="train", processor=StubProcessor())

            # 3. Corrupted partial memory checkpoint must fail even under 'base'
            partial_state = torch.load(self.base_ckpt, weights_only=True)
            partial_state["action_head.memory_encoder.pos_proj.weight"] = torch.zeros(768, 768)
            partial_ckpt = self.root / "partial.pt"
            torch.save(partial_state, partial_ckpt)
            partial_cfg = clone_config(self.cfg)
            partial_cfg.model.checkpoint = str(partial_ckpt)
            with self.assertRaisesRegex(RuntimeError, "Missing GR00T checkpoint keys"):
                GrootMemoryModel(partial_cfg, mode="train", processor=StubProcessor())

            # 4. Backbone-only + memory_initialization='trained' rejected; 'base' succeeds
            bb_state = {
                k: v
                for k, v in torch.load(self.base_ckpt, weights_only=True).items()
                if k.startswith("backbone.")
            }
            bb_ckpt = self.root / "backbone_only.pt"
            torch.save(bb_state, bb_ckpt)
            bb_cfg = clone_config(self.cfg)
            bb_cfg.model.update(
                checkpoint=str(bb_ckpt),
                backbone_path=str(bb_ckpt),
                init_from_backbone_only=True,
                memory_initialization="trained",
            )
            with self.assertRaisesRegex(ValueError, "memory_initialization='base'"):
                GrootMemoryModel(bb_cfg, mode="train", processor=StubProcessor())
            bb_cfg.model.memory_initialization = "base"
            bb_model = GrootMemoryModel(bb_cfg, mode="train", processor=StubProcessor())
            self.assertFalse(any(p.is_meta for p in bb_model.parameters()))

        # 5. export_memory_artifacts protects already-exported vision.npz against tampering
        artifact_dir = self.root / "tamper_artifact"
        mem_cfg = MemoryConfig(
            budget=32,
            camera="base",
            vision_checkpoint=str(self.vision_npz),
            vision_sha256=self.vision_sha,
        )
        exported = export_memory_artifacts(artifact_dir, memory_config=mem_cfg)
        bundled = artifact_dir / exported["memory_vision"]
        self.assertEqual(content_sha256(bundled), self.vision_sha)

        tampered = self.root / "tampered_vision.npz"
        np.savez(tampered, bad=np.ones(4, dtype=np.float32))
        bad_mem_cfg = MemoryConfig(
            budget=32,
            camera="base",
            vision_checkpoint=str(tampered),
            vision_sha256=self.vision_sha,
        )
        with self.assertRaisesRegex(ValueError, "encoder changed"):
            export_memory_artifacts(artifact_dir, memory_config=bad_mem_cfg)
        self.assertEqual(content_sha256(bundled), self.vision_sha)

    def test_frozen_vision_encoder_and_prepare_features_cli_contracts(self):
        with patch(
            "dobot_nexus.models.groot.memory.torch_vision.configure_cuda_sdpa_for_groot"
        ) as sdpa_guard:
            encoder = TorchFrameTokenEncoder(
                self.vision_npz,
                device="cpu",
                expected_sha256=self.vision_sha,
                batch_size=2,
                _variant="mu/14",
            )
            self.assertEqual(sdpa_guard.call_count, 1)
        frames = [
            np.zeros((20, 30, 3), dtype=np.uint8),
            np.full((16, 16, 3), 127, dtype=np.uint8),
            np.full((24, 16, 3), 255, dtype=np.uint8),
        ]
        encoded = encoder(frames)
        self.assertEqual(encoded.shape, (3, 16, 2048))
        self.assertEqual(encoded.dtype, np.float32)
        self.assertTrue(np.isfinite(encoded).all())

        with self.assertRaisesRegex(ValueError, "empty frame batch"):
            encoder([])
        with self.assertRaisesRegex(ValueError, "uint8 HWC RGB"):
            encoder([np.zeros((16, 16), dtype=np.uint8)])
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            TorchFrameTokenEncoder(
                self.vision_npz, expected_sha256="0" * 64, _variant="mu/14"
            )
        siglip = SigLIPViT(variant="mu/14", num_classes=2048)
        with np.load(self.vision_npz) as raw_archive:
            extra_archive = {**dict(raw_archive), "unexpected/key": np.zeros(1, dtype=np.float32)}
        with self.assertRaisesRegex(ValueError, "Unexpected memory vision"):
            from dobot_nexus.models.groot.memory.torch_vision import load_vision_state

            load_vision_state(extra_archive, siglip)

        # prepare_features end-to-end + adversarial source checks
        prep_out = self.root / "prepared_store"
        prep_cfg = clone_config(self.cfg)
        prep_cfg.data.memory_features = str(prep_out)
        (self.root / "dataset/meta").mkdir(parents=True, exist_ok=True)
        (self.root / "dataset/meta/info.json").write_text(json.dumps({"fps": 10}))
        with (
            patch.object(TorchFrameTokenEncoder, "_default_variant", "mu/14"),
            patch(
                "dobot_nexus.models.groot.memory.prepare.build_source",
                return_value=self.frames,
            ),
        ):
            summary = prepare_features(
                prep_cfg, device="cpu", batch_size=2, processor=StubProcessor()
            )
            self.assertEqual(summary["episodes"], 1)
            self.assertEqual(summary["frames"], 4)
            # Non-empty output directory must be rejected
            with self.assertRaisesRegex(ValueError, "immutable"):
                prepare_features(prep_cfg, device="cpu", batch_size=2, processor=StubProcessor())

            # Non-contiguous episodes must be rejected
            bad_ep_cfg = clone_config(prep_cfg)
            bad_ep_cfg.data.memory_features = str(self.root / "bad_ep_store")
            non_contig = [
                {**self.frames[0], "episode_index": 0, "frame_index": 0},
                {**self.frames[0], "episode_index": 1, "frame_index": 0},
                {**self.frames[0], "episode_index": 0, "frame_index": 1},
            ]
            with patch(
                "dobot_nexus.models.groot.memory.prepare.build_source", return_value=non_contig
            ):
                with self.assertRaisesRegex(ValueError, "contiguous"):
                    prepare_features(
                        bad_ep_cfg, device="cpu", batch_size=2, processor=StubProcessor()
                    )

            # Sparse frame_index must be rejected
            bad_frame_cfg = clone_config(prep_cfg)
            bad_frame_cfg.data.memory_features = str(self.root / "bad_frame_store")
            sparse = [
                {**self.frames[0], "episode_index": 0, "frame_index": 0},
                {**self.frames[0], "episode_index": 0, "frame_index": 2},
            ]
            with patch(
                "dobot_nexus.models.groot.memory.prepare.build_source", return_value=sparse
            ):
                with self.assertRaisesRegex(ValueError, "dense zero-based"):
                    prepare_features(
                        bad_frame_cfg, device="cpu", batch_size=2, processor=StubProcessor()
                    )

            # Interrupted preparation after episode 0 must NOT leave a partial store behind
            interrupted_dir = self.root / "interrupted_store"
            interrupted_cfg = clone_config(prep_cfg)
            interrupted_cfg.data.memory_features = str(interrupted_dir)
            mid_fail = [
                {**self.frames[0], "episode_index": 0, "frame_index": 0},
                {**self.frames[1], "episode_index": 0, "frame_index": 1},
                {**self.frames[0], "episode_index": 1, "frame_index": 0, "task": "   "},
            ]
            with patch(
                "dobot_nexus.models.groot.memory.prepare.build_source", return_value=mid_fail
            ):
                with self.assertRaisesRegex(ValueError, "non-empty task prompt"):
                    prepare_features(
                        interrupted_cfg, device="cpu", batch_size=2, processor=StubProcessor()
                    )
            self.assertFalse(interrupted_dir.exists())
            retry_summary = prepare_features(
                interrupted_cfg, device="cpu", batch_size=2, processor=StubProcessor()
            )
            self.assertEqual(retry_summary["frames"], 4)

    def test_bc_trainer_artifact_offline_session_websocket_and_finetune(self):
        cfg = clone_config(self.cfg)
        cfg.exp.output_dir = str(self.root / "runs")
        cfg.train.update(max_steps=2, log_every=1, save_every=2, resume_limit=1)
        cfg.scheduler.name = "constant"
        cfg.optim.lr = 1e-3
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
        ):
            result = BCTrainer(cfg).run()
            artifact = Path(result.checkpoint)
            manifest = load_manifest(artifact)
            self.assertEqual(
                manifest["model"]["target"],
                "dobot_nexus.models.groot.memory.modeling_memory:GrootMemoryModel",
            )
            self.assertEqual(manifest["files"]["memory_vision"], "deployment/memory/vision.npz")
            self.assertTrue((artifact / "deployment/memory/vision.npz").is_file())
            self.assertTrue((artifact / "deployment/groot_config.json").is_file())
            self.assertTrue((artifact / "deployment/backbone_config.json").is_file())

            # Reload run-level config_resolved.yaml and resume
            run_resolved = load_config(
                Path(result.run_dir) / "config_resolved.yaml", expected_task="train"
            )
            self.assertEqual(run_resolved.model.memory.budget, 32)
            resumed = clone_config(cfg)
            resumed.train.update(resume_from="auto", trust_resume_checkpoint=True)
            self.assertEqual(BCTrainer(resumed).run().global_step, 2)

            # Fine-tune from exported Memory Artifact without external vision_npz
            self.vision_npz.unlink()
            finetune = clone_config(cfg)
            finetune.model.checkpoint = str(artifact)
            finetune.model.memory.pop("vision_checkpoint", None)
            bad_ft = clone_config(finetune)
            bad_ft.model.memory.budget = 64
            bad_ft.model.allow_artifact_codec_override = "false"
            with self.assertRaisesRegex(ValueError, "model.memory.budget conflicts"):
                GrootMemoryModel(bad_ft, mode="train", processor=StubProcessor())
            bad_ckpt_path = clone_config(finetune)
            bad_ckpt_path.model.memory.vision_checkpoint = str(self.root / "typo_missing.npz")
            with self.assertRaises(FileNotFoundError):
                GrootMemoryModel(bad_ckpt_path, mode="train", processor=StubProcessor())

            # Different valid vision encoder + matching sha must be rejected without override
            alt_vision = self.root / "alt_vision.npz"
            alt_sha = _write_mu_vision_npz(alt_vision, seed=99)
            alt_features = self.root / "alt_features"
            write_episode(
                alt_features,
                0,
                np.ones((4, 16, 2048), dtype=np.float32),
                [0, 0, 0, 0],
                config=MemoryConfig(
                    budget=32,
                    camera="base",
                    vision_checkpoint=str(alt_vision),
                    vision_sha256=alt_sha,
                ),
                dataset_id=self.dataset_id,
                image_field="observation.images.top_camera",
                language_field="task",
                schema_version=2,
            )
            swapped_enc = clone_config(finetune)
            swapped_enc.data.memory_features = str(alt_features)
            swapped_enc.model.memory.vision_checkpoint = str(alt_vision)
            swapped_enc.model.memory.vision_sha256 = alt_sha
            with self.assertRaisesRegex(
                ValueError, "conflicts with the Artifact's trained encoder"
            ):
                GrootMemoryModel(swapped_enc, mode="train", processor=StubProcessor())
            # Intentional transfer WITHOUT supplying vision_sha256 must compute replacement digest
            swapped_no_sha = clone_config(swapped_enc)
            swapped_no_sha.model.memory.pop("vision_sha256", None)
            swapped_no_sha.model.allow_artifact_codec_override = True
            transferred = GrootMemoryModel(
                swapped_no_sha, mode="train", processor=StubProcessor()
            )
            self.assertEqual(transferred.memory_config.vision_sha256, alt_sha)

            # Tampered manifest vs config_resolved.yaml digest mismatch must fail on fine-tuning
            tampered_art = self.root / "tampered_mem_art"
            shutil.copytree(artifact, tampered_art)
            manifest_file = tampered_art / "manifest.yaml"
            manifest_text = manifest_file.read_text()
            manifest_file.write_text(manifest_text.replace(self.vision_sha, "f" * 64))
            tampered_ft = clone_config(finetune)
            tampered_ft.model.checkpoint = str(tampered_art)
            with self.assertRaisesRegex(ValueError, "memory metadata disagrees"):
                GrootMemoryModel(tampered_ft, mode="train", processor=StubProcessor())

            # Incomplete Artifact copy missing manifest.yaml must NOT bypass encoder check
            incomplete_art = self.root / "incomplete_mem_art"
            shutil.copytree(artifact, incomplete_art)
            (incomplete_art / "manifest.yaml").unlink()
            # Also test Artifact root itself named 'deployment' and symlinked full_weights.pt
            named_dep_art = self.root / "holder/deployment"
            shutil.copytree(incomplete_art, named_dep_art)
            shared_pool = self.root / "shared_pool.pt"
            shutil.copyfile(incomplete_art / "deployment/pytorch/full_weights.pt", shared_pool)
            symlink_art = self.root / "symlink_incomplete_art"
            shutil.copytree(incomplete_art, symlink_art)
            sym_weights = symlink_art / "deployment/pytorch/full_weights.pt"
            sym_weights.unlink()
            sym_weights.symlink_to(shared_pool)
            two_hop_link = self.root / "two_hop_best.pt"
            two_hop_link.symlink_to(sym_weights)
            nested_step_10 = self.root / "ckpts/step_10"
            shutil.copytree(incomplete_art, nested_step_10)
            step_peer = self.root / "ckpts/step_20"
            step_peer.mkdir(parents=True)
            active_sym = self.root / "active_step"
            active_sym.symlink_to(step_peer)

            for ckpt_ref, chdir_to in (
                (str(incomplete_art), None),
                (str(incomplete_art / "deployment/pytorch/full_weights.pt"), None),
                (str(incomplete_art / "deployment/pytorch"), None),
                ("full_weights.pt", incomplete_art / "deployment/pytorch"),
                (str(named_dep_art), None),
                (str(sym_weights), None),
                (str(two_hop_link), None),
                (f"{active_sym}/../step_10", None),
            ):
                incomplete_ft = clone_config(swapped_enc)
                incomplete_ft.model.checkpoint = ckpt_ref
                incomplete_ft.model.allow_artifact_codec_override = False
                prev_cwd = Path.cwd()
                try:
                    if chdir_to is not None:
                        os.chdir(chdir_to)
                    with self.assertRaises(FileNotFoundError):
                        GrootMemoryModel(incomplete_ft, mode="train", processor=StubProcessor())
                finally:
                    os.chdir(prev_cwd)

            # Standalone base checkpoint nested inside a run directory with config_resolved.yaml
            nested_run = self.root / "outer_run"
            nested_base = nested_run / "base_ckpt_dir"
            nested_base.mkdir(parents=True)
            (nested_run / "config_resolved.yaml").write_text("schema_version: 1\ntask: train\n")
            shutil.copyfile(self.base_ckpt, nested_base / "full_weights.pt")
            nested_cfg = clone_config(cfg)
            nested_cfg.model.checkpoint = str(nested_base)
            nested_cfg.model.memory.vision_checkpoint = str(
                artifact / "deployment/memory/vision.npz"
            )
            GrootMemoryModel(nested_cfg, mode="train", processor=StubProcessor())

            ft_model = GrootMemoryModel(finetune, mode="train", processor=StubProcessor())
            self.assertEqual(ft_model.memory_config.budget, 32)

            # Fine-tuning from a delta-action BC Artifact must preserve delta decoding in export!
            bc_delta_cfg = clone_config(cfg)
            bc_delta_cfg.exp.name = "bc_delta_source"
            bc_delta_cfg.model.target = "dobot_nexus.models.groot.modeling_groot:GrootModel"
            bc_delta_cfg.model.checkpoint = str(self.base_ckpt)
            bc_delta_cfg.model.pop("memory", None)
            bc_delta_cfg.model.pop("memory_initialization", None)
            bc_delta_cfg.data.transforms = {
                "action": {"type": "delta", "delta_mask": [True, False]}
            }
            bc_delta_art = Path(BCTrainer(bc_delta_cfg).run().checkpoint)
            best_link = self.root / "runs/bc_delta_source/best.pt"
            best_link.symlink_to(bc_delta_art / "deployment/pytorch/full_weights.pt")

            bundled_vision = artifact / "deployment/memory/vision.npz"
            stock_mem = load_config(
                ROOT / "examples/configs/train/groot_memory.yaml",
                overrides=[
                    f"exp.output_dir={self.root / 'runs'}",
                    "exp.name=mem_from_delta_bc",
                    f"data.path={self.cfg.data.path}",
                    f"data.norm_stats_path={self.cfg.data.norm_stats_path}",
                    f"data.memory_features={self.features_dir}",
                    f"data.memory_dataset_id={self.dataset_id}",
                    "data.batch_size=2",
                    "data.num_workers=0",
                    "data.field_mapping.images={'base': 'observation.images.top_camera'}",
                    f"model.checkpoint={best_link}",
                    f"model.memory.vision_checkpoint={bundled_vision}",
                    "model.memory.budget=32",
                    "model.memory.max_frames=64",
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
            mem_delta_art = Path(BCTrainer(stock_mem).run().checkpoint)
            saved_mem_delta = load_config(
                mem_delta_art / "config_resolved.yaml", expected_task="train"
            )
            self.assertEqual(saved_mem_delta.data.transforms.action.type, "delta")
            self.assertEqual(saved_mem_delta.data.transforms.action.delta_mask, [True, False])
            self.assertEqual(
                Path(saved_mem_delta.model.processor_path).resolve(),
                (bc_delta_art / "deployment/processor").resolve(),
            )
            with patch.object(TorchFrameTokenEncoder, "_default_variant", "mu/14"):
                delta_infer_cfg = load_config(
                    ROOT / "examples/configs/infer/groot_memory.yaml",
                    overrides=[f"model.artifact={mem_delta_art}", "runtime.device=cpu"],
                    expected_task="infer",
                )
                s_zero = open_memory_session(
                    delta_infer_cfg, options=SessionOptions(execute_steps=1, seed=3, num_steps=2)
                )
                s_offset = open_memory_session(
                    delta_infer_cfg, options=SessionOptions(execute_steps=1, seed=3, num_steps=2)
                )
                obs_zero = {
                    "state": np.array([0.0, 0.0], dtype=np.float32),
                    "images": {"base": np.zeros((16, 16, 3), dtype=np.uint8)},
                    "prompt": "Press the red button",
                }
                obs_offset = {
                    "state": np.array([10.0, 20.0], dtype=np.float32),
                    "images": {"base": np.zeros((16, 16, 3), dtype=np.uint8)},
                    "prompt": "Press the red button",
                }
                # Same normalized state if we clamp or check raw_state offset via decode_actions:
                dec_zero = s_zero.policy.model.adapter.decode_actions(
                    np.zeros((1, 2, 2), dtype=np.float32),
                    aux={"raw_state": torch.tensor([[0.0, 0.0]])},
                ).actions
                dec_offset = s_offset.policy.model.adapter.decode_actions(
                    np.zeros((1, 2, 2), dtype=np.float32),
                    aux={"raw_state": torch.tensor([[10.0, 20.0]])},
                ).actions
                np.testing.assert_allclose(dec_offset - dec_zero, [[[10.0, 0.0], [10.0, 0.0]]])
                del obs_zero, obs_offset

        # Delete training feature store as well — Artifact inference must be 100% standalone!
        shutil.rmtree(self.features_dir)
        infer_cfg = load_config(
            ROOT / "examples/configs/infer/groot_memory.yaml",
            overrides=[f"model.artifact={artifact}", "runtime.device=cpu"],
            expected_task="infer",
        )
        with (
            patch("dobot_nexus.models.groot.modeling_groot.Gr00tN1d7Core", _dit_core),
            patch(
                "dobot_nexus.models.groot.data.pipeline._load_processor",
                return_value=StubProcessor(),
            ),
            patch.object(TorchFrameTokenEncoder, "_default_variant", "mu/14"),
        ):
            # Overriding memory.budget on Artifact inference must fail
            bad_infer = clone_config(infer_cfg)
            bad_infer["model"]["memory"] = {"budget": 64}
            with self.assertRaisesRegex(ValueError, "Cannot override trained memory.budget"):
                InferencePolicy(bad_infer)

            session = open_memory_session(
                infer_cfg, options=SessionOptions(execute_steps=1, seed=12, num_steps=2)
            )
            self.assertIsInstance(session, MemorySession)
            plain_obs = {
                "state": np.array([0.1, -0.2], dtype=np.float32),
                "images": {"base": np.zeros((16, 16, 3), dtype=np.uint8)},
                "prompt": "Press the red button",
            }
            # Direct stateless policy.predict_chunk without MemorySession must reject plain obs
            with self.assertRaisesRegex(ValueError, "MemoryObservationBatch"):
                session.policy.predict_chunk(plain_obs)

            chunk = session.predict_chunk(plain_obs)
            self.assertEqual(chunk.actions.shape, (1, 2, 2))
            step_action = session.act(plain_obs)
            self.assertEqual(step_action.shape, (1, 2))

            # Sparse step index must be rejected without corrupting session state
            with self.assertRaisesRegex(ValueError, "dense and ordered"):
                session.predict_chunk(plain_obs, step_indices=[5])
            self.assertEqual(session.predict_chunk(plain_obs).actions.shape, (1, 2, 2))

            # WebSocket MemoryConnection & Server warmup / add_buffer / infer / reset
            encoder = TorchFrameTokenEncoder(
                session.policy.model.memory_config.vision_checkpoint,
                device="cpu",
                expected_sha256=session.policy.model.memory_config.vision_sha256,
            )
            ws_server = MemoryWebsocketServer(
                session.policy,
                encoder,
                session.policy.model.memory_config,
                execute_steps=1,
                num_steps=2,
                host="127.0.0.1",
                port=12021,
                seed=7,
                warmup=True,
            )
            meta = ws_server.prepare()
            self.assertTrue(meta["use_history"])
            self.assertEqual(meta["history_camera"], "base")
            conn = MemoryConnection(
                session.policy,
                encoder,
                session.policy.model.memory_config,
                execute_steps=1,
                num_steps=2,
                seed=7,
            )
            self.assertEqual(
                conn.infer(
                    {
                        "add_buffer": True,
                        "history_wire_camera": conn.history_wire_camera,
                        "history_frames": [np.zeros((16, 16, 3), dtype=np.uint8)],
                        "step_indices": [0],
                        "prompt": "Press the red button",
                    }
                ),
                {"add_buffer_finished": True},
            )
            reply = conn.infer({**plain_obs, "protocol": "nexus", "step_index": 1})
            self.assertEqual(reply["actions"].shape, (1, 2, 2))
            self.assertEqual(conn.infer({"reset": True}), {"reset_finished": True})


if __name__ == "__main__":
    unittest.main()
