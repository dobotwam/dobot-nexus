from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dobot_nexus.core.config import (
    Config,
    clone_config,
    is_template_default,
    load_config,
    parse_override,
    resolve_autocast,
    resolve_training_runtime,
    save_config,
    to_plain_dict,
    validate_config,
)


class ConfigTest(unittest.TestCase):
    def test_autocast_accepts_yaml_and_cli_off_and_rejects_invalid_policies(self):
        import yaml

        self.assertEqual(resolve_autocast({}), "auto")
        for value, expected in (("auto", "auto"), ("off", "off"), (False, "off")):
            self.assertEqual(resolve_autocast({"runtime": {"autocast": value}}), expected)
        self.assertEqual(resolve_autocast(yaml.safe_load("runtime: {autocast: off}")), "off")
        self.assertEqual(resolve_autocast({"runtime": {"autocast": parse_override("off")}}), "off")
        for value in (True, None, 0, 1, "on", "bf16", [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "runtime.autocast"):
                resolve_autocast({"runtime": {"autocast": value}})
        config = {"schema_version": 1, "task": "infer", "model": {
            "target": "tests.fakes:DummyVLAModule", "artifact": "unused",
        }, "runtime": {"autocast": "invalid"}}
        with self.assertRaisesRegex(ValueError, "runtime.autocast"):
            validate_config(config)

    def test_auto_runtime_uses_process_count_without_mutating_template(self):
        config = Config(runtime=Config(launcher="auto", precision="bf16", fsdp=Config(
            enabled="auto", version=2, param_dtype="bf16",
        )), data=Config(batch_size=2), train=Config(grad_accum_steps=4))
        for count, launcher, fsdp in ((1, "local", False), (2, "accelerate", True),
                                      (8, "accelerate", True)):
            with self.subTest(count=count):
                resolved = resolve_training_runtime(config, world_size=count)
                self.assertEqual(resolved.launcher, launcher)
                self.assertIs(resolved.fsdp.enabled, fsdp)
                self.assertEqual(resolved.fsdp.version, 2)
                self.assertEqual(resolved.fsdp.param_dtype, "bf16")
                self.assertEqual(resolved.precision, "bf16")
        self.assertEqual(config.runtime.launcher, "auto")
        self.assertEqual(config.runtime.fsdp.enabled, "auto")
        self.assertEqual(config.data.batch_size, 2)
        self.assertEqual(config.train.grad_accum_steps, 4)

    def test_runtime_resolution_preserves_explicit_choices_and_old_configs(self):
        for count, launcher, enabled in ((1, "local", False), (1, "accelerate", False),
                                        (2, "accelerate", False), (2, "accelerate", True)):
            config = {"runtime": {"launcher": launcher, "fsdp": {"enabled": enabled}}}
            with self.subTest(config=config):
                self.assertEqual(
                    resolve_training_runtime(config, world_size=count), config["runtime"]
                )
        self.assertEqual(resolve_training_runtime({}, world_size=1), {})
        config = {"runtime": {"launcher": "auto", "fsdp": {"enabled": False}}}
        resolved = resolve_training_runtime(config, world_size=2)
        self.assertEqual(resolved.launcher, "accelerate")
        self.assertFalse(resolved.fsdp.enabled)

    def test_runtime_resolution_uses_world_size_not_visible_devices(self):
        config = {"runtime": {"launcher": "auto", "fsdp": {"enabled": "auto"}}}
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2", "CUDA_VISIBLE_DEVICES": "0"}):
            self.assertTrue(resolve_training_runtime(config).fsdp.enabled)
            self.assertFalse(resolve_training_runtime(config, world_size=1).fsdp.enabled)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1", "CUDA_VISIBLE_DEVICES": "0,1"}):
            self.assertEqual(resolve_training_runtime(config).launcher, "local")

    def test_runtime_resolution_rejects_incompatible_or_invalid_launches(self):
        for runtime, count, message in (
            ({"launcher": "local"}, 2, "exactly one"),
            ({"launcher": "auto", "fsdp": {"enabled": True}}, 1, "at least two"),
            ({"launcher": "accelerate", "fsdp": {"enabled": "false"}}, 2, "enabled"),
            ({"launcher": "unknown"}, 1, "launcher"),
            ({"fsdp": {"enabled": 1}}, 1, "enabled"),
        ):
            with self.subTest(runtime=runtime), self.assertRaisesRegex(ValueError, message):
                resolve_training_runtime({"runtime": runtime}, world_size=count)
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "world_size"):
                resolve_training_runtime({}, world_size=count)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "invalid"}):
            with self.assertRaisesRegex(ValueError, "WORLD_SIZE"):
                resolve_training_runtime({})

    def test_dimensions_can_be_omitted_for_artifact_inference(self):
        config = {"schema_version": 1, "task": "infer", "model": {
            "target": "tests.fakes:DummyVLAModule", "artifact": "unused", "state_dim": None,
        }}
        validate_config(config)
        for value in (True, 2.5, "14", 0, -1):
            config["model"]["state_dim"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "state_dim"):
                validate_config(config)
        config["model"].pop("state_dim")
        config["model"].pop("artifact")
        config["model"]["checkpoint"] = "weights.pt"
        with self.assertRaisesRegex(ValueError, "state_dim"):
            validate_config(config)
        config["task"] = "train"
        config["model"]["artifact"] = "unused"
        with self.assertRaisesRegex(ValueError, "state_dim"):
            validate_config(config)

    def test_null_training_dimensions_require_an_existing_artifact(self):
        template = Path(__file__).resolve().parents[1] / "examples/configs/train/pi05.yaml"
        fields = ("state_dim", "action_dim", "action_horizon")
        null_dims = [f"model.{field}=null" for field in fields]
        with tempfile.TemporaryDirectory() as directory:
            temp_root = Path(directory)
            root = temp_root / "checkpoints/step_10"
            sibling = temp_root / "checkpoints/step_20"
            sibling.mkdir(parents=True)
            active_link = temp_root / "active"
            active_link.symlink_to(sibling)
            weights = root / "deployment/pytorch/full_weights.pt"
            weights.parent.mkdir(parents=True)
            weights.touch()
            for path in (root, weights, f"{active_link}/../step_10"):
                with self.assertRaisesRegex(ValueError, "state_dim"):
                    load_config(template, [f"model.checkpoint={path}", *null_dims])
            for marker in (root / "manifest.yaml", root / "deployment/groot_config.json"):
                marker.touch()
                for path in (root, weights, weights.parent, f"{active_link}/../step_10"):
                    cfg = load_config(template, [f"model.checkpoint={path}", *null_dims])
                    self.assertIsNone(cfg.model.action_horizon)
                previous = Path.cwd()
                try:
                    os.chdir(weights.parent)
                    rel_cfg = load_config(
                        template, ["model.checkpoint=full_weights.pt", *null_dims]
                    )
                    self.assertIsNone(rel_cfg.model.action_horizon)
                finally:
                    os.chdir(previous)
                marker.unlink()

    def test_template_provenance_survives_copy_and_stays_out_of_serialization(self):
        from types import MappingProxyType

        from dobot_nexus.core.artifacts import resume_fingerprint

        template = Path(__file__).resolve().parents[1] / "examples/configs/train/groot.yaml"
        original = load_config(template)
        self.assertFalse(is_template_default(original.model, "precision"))
        pi05 = load_config(template.with_name("pi05.yaml"))
        self.assertFalse(is_template_default(pi05.model, "action_horizon"))
        explicit = load_config(template, [f"model.action_horizon={original.model.action_horizon}"])
        self.assertEqual(original, explicit)
        self.assertEqual(to_plain_dict(original), to_plain_dict(explicit))
        self.assertEqual(resume_fingerprint(original), resume_fingerprint(explicit))
        self.assertTrue(is_template_default(original.model, "action_horizon"))
        self.assertFalse(is_template_default(explicit.model, "action_horizon"))
        self.assertTrue(is_template_default(explicit.model, "state_dim"))
        for cloned in (
            clone_config(original), copy.deepcopy(original),
            clone_config(MappingProxyType(dict(original))),
        ):
            self.assertTrue(is_template_default(cloned.model, "action_horizon"))
            cloned.model.update(action_horizon=original.model.action_horizon)
            self.assertFalse(is_template_default(cloned.model, "action_horizon"))
            self.assertTrue(is_template_default(cloned.model, "action_dim"))
            cloned.model.image_size.reverse()
            self.assertFalse(is_template_default(cloned.model, "image_size"))
        self.assertTrue(is_template_default(original.model, "action_horizon"))
        self.assertTrue(is_template_default(original.model, "image_size"))
        self.assertFalse(is_template_default(dict(original.model), "action_horizon"))
        with tempfile.TemporaryDirectory() as directory:
            saved, second = (Path(directory) / name for name in ("saved.yaml", "explicit.yaml"))
            save_config(original, saved)
            save_config(explicit, second)
            self.assertEqual(saved.read_bytes(), second.read_bytes())
            self.assertFalse(is_template_default(load_config(saved).model, "action_horizon"))

    def test_modified_values_in_shipped_template_are_explicit(self):
        template = Path(__file__).resolve().parents[1] / "examples/configs/train/groot.yaml"
        with tempfile.TemporaryDirectory() as directory:
            edited = (Path(directory) / "groot.yaml").resolve()
            config = load_config(template)
            config.model.action_horizon = 32
            config.data.transforms.action.type = "delta"
            save_config(config, edited)
            with mock.patch("dobot_nexus.core.config._PACKAGED_GROOT_TRAIN_TEMPLATE", edited):
                reloaded = load_config(edited)
            self.assertTrue(is_template_default(reloaded.model, "action_dim"))
            self.assertFalse(is_template_default(reloaded.model, "action_horizon"))
            self.assertFalse(is_template_default(reloaded.data.transforms.action, "type"))

    def test_packaged_training_template_and_checkout_recognition(self):
        from dobot_nexus.models.groot import train_template_path

        example = Path("examples/configs/train/groot.yaml")
        shipped = (Path(__file__).resolve().parents[1] / example).read_bytes()
        self.assertEqual(train_template_path().read_bytes(), shipped)
        short = load_config("groot", expected_task="train")
        self.assertEqual(Path(short.exp.config_path), train_template_path())
        self.assertTrue(is_template_default(short, "model", "action_horizon"))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkout = root / "checkout" / example
            checkout.parent.mkdir(parents=True)
            for path in (checkout, root / "groot.yaml", checkout.with_name("custom.yaml")):
                with self.subTest(path=path):
                    path.write_bytes(shipped)
                    cfg = load_config(path, expected_task="train")
                    self.assertEqual(is_template_default(cfg, "model", "action_horizon"),
                                     path == checkout)
            checkout.write_bytes(shipped.replace(b"action_horizon: 40", b"action_horizon: 32"))
            edited = load_config(checkout, expected_task="train")
            self.assertEqual(edited.model.action_horizon, 32)
            self.assertFalse(is_template_default(edited, "model", "action_horizon"))

            # An existing file named groot still resolves as an ordinary user config.
            (root / "groot").write_bytes(shipped)
            previous = Path.cwd()
            try:
                os.chdir(root)
                local = load_config("groot", expected_task="train")
                self.assertEqual(Path(local.exp.config_path), root / "groot")
                self.assertFalse(is_template_default(local, "model", "action_horizon"))
            finally:
                os.chdir(previous)

    def test_mapping_unions_preserve_untouched_fields_and_mark_replacements_explicit(self):
        from types import MappingProxyType

        cfg = load_config("groot", expected_task="train")
        other = clone_config(cfg)
        updated = cfg.model | MappingProxyType({"precision": "fp32"})
        self.assertIsInstance(updated, Config)
        self.assertTrue(is_template_default(updated, "action_horizon"))
        self.assertEqual(updated.precision, "fp32")
        self.assertEqual(cfg.model.precision, "bf16")

        overlay = Config({"model": other.model})
        for merged in (cfg | {"model": other.model}, {"model": other.model} | cfg,
                       cfg | overlay, overlay | cfg, cfg | {"model": cfg.model}):
            self.assertIsInstance(merged, Config)
            self.assertFalse(is_template_default(merged.model, "action_horizon"))
            self.assertFalse(is_template_default(clone_config(merged), "model", "action_horizon"))
        self.assertTrue(is_template_default(other.model, "action_horizon"))
        self.assertTrue(is_template_default(cfg.model, "action_horizon"))

        left = cfg | {"exp": {"seed": 7}}
        right = {"exp": {"seed": 7}} | cfg
        for merged in (left, right, Config() | cfg, clone_config(Config() | cfg),
                       Config({"exp": Config(seed=7)}) | cfg):
            self.assertIsInstance(merged, Config)
            self.assertTrue(is_template_default(merged, "model", "action_horizon"))
        self.assertEqual(left["exp"]["seed"], 7)
        self.assertEqual(right.exp, cfg.exp)
        self.assertEqual(list(right), list({"exp": None, **dict(cfg)}))
        self.assertIs(cfg.__or__(42), NotImplemented)
        self.assertIs(cfg.__ror__(42), NotImplemented)

    def test_reflected_union_preserves_key_types_and_detaches_explicit_template_fields(self):
        keys = {1: "integer", "1": "string"}
        self.assertEqual(list((keys | Config()).items()), list(keys.items()))
        model = load_config("groot", expected_task="train").model
        left = {"nested": {1: model, "1": "string"}}
        merged = left | Config()
        self.assertEqual(list(merged["nested"]), [1, "1"])
        self.assertFalse(is_template_default(merged["nested"][1], "action_horizon"))
        self.assertTrue(is_template_default(model, "action_horizon"))

    def test_right_only_template_list_registers_the_union_as_an_owner(self):
        model = load_config("groot", expected_task="train").model
        merged = Config() | model
        self.assertTrue(is_template_default(merged, "image_size"))
        self.assertIs(merged.image_size, model.image_size)
        model.image_size[0] = 16
        self.assertFalse(is_template_default(merged, "image_size"))

    def test_config_mutations_invalidate_only_written_fields(self):
        template = Path(__file__).resolve().parents[1] / "examples/configs/train/groot.yaml"
        model = load_config(template).model
        model.setdefault("action_horizon", 1)
        self.assertTrue(is_template_default(model, "action_horizon"))
        model["action_horizon"] = model.action_horizon
        self.assertFalse(is_template_default(model, "action_horizon"))
        dim = model.pop("action_dim")
        self.assertFalse(is_template_default(model, "action_dim"))
        model.setdefault("action_dim", dim)
        self.assertFalse(is_template_default(model, "action_dim"))
        del model["state_dim"]
        self.assertFalse(is_template_default(model, "state_dim"))
        model |= {"image_size": model.image_size}
        self.assertFalse(is_template_default(model, "image_size"))
        model.clear()
        self.assertFalse(is_template_default(model, "name"))

    def test_template_lists_across_shallow_copy_and_worker_pickle(self):
        import pickle

        template = Path(__file__).resolve().parents[1] / "examples/configs/train/groot.yaml"
        config = load_config(template)
        worker = pickle.loads(pickle.dumps(config))
        alias = copy.copy(worker.model)
        shallow = worker.model.copy()
        self.assertTrue(is_template_default(worker.model, "image_size"))
        self.assertTrue(is_template_default(alias, "image_size"))
        alias.image_size[0] = 128
        self.assertFalse(is_template_default(worker.model, "image_size"))
        self.assertFalse(is_template_default(alias, "image_size"))
        self.assertFalse(is_template_default(shallow, "image_size"))
        self.assertEqual(worker.model.image_size[0], 128)
        self.assertTrue(is_template_default(config.model, "image_size"))

    def test_failed_template_list_writes_track_only_actual_changes(self):
        template = Path(__file__).resolve().parents[1] / "examples/configs/train/groot.yaml"
        model = load_config(template).model
        alias = model.copy()
        with self.assertRaises(ValueError):
            model.image_size.remove(-1)
        with self.assertRaises(IndexError):
            model.image_size.pop(99)
        self.assertTrue(is_template_default(model, "image_size"))
        self.assertTrue(is_template_default(alias, "image_size"))

        def partial_values():
            yield 32
            raise ValueError("partial write")

        with self.assertRaisesRegex(ValueError, "partial write"):
            model.image_size.extend(partial_values())
        self.assertEqual(model.image_size, [256, 256, 32])
        self.assertFalse(is_template_default(model, "image_size"))
        self.assertFalse(is_template_default(alias, "image_size"))

    def test_scalar_overrides(self):
        self.assertIs(parse_override("true"), True)
        self.assertIsNone(parse_override("null"))
        self.assertEqual(parse_override("[1, 2]"), [1, 2])

    def test_environment_and_dot_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                """schema_version: 1
task: infer
model:
  target: tests.fakes:DummyVLAModule
  checkpoint: ${env:DUMMY_CHECKPOINT,default.pt}
  state_dim: 2
  action_dim: 2
  action_horizon: 3
runtime:
  device: cpu
""",
                encoding="utf-8",
            )
            os.environ["DUMMY_CHECKPOINT"] = "weights.pt"
            try:
                config = load_config(path, ["model.action_horizon=4"])
            finally:
                os.environ.pop("DUMMY_CHECKPOINT", None)
            self.assertEqual(config.model.checkpoint, "weights.pt")
            self.assertEqual(config.model.action_horizon, 4)

    def test_resume_limit_must_be_non_negative(self):
        config = {
            "schema_version": 1,
            "task": "train",
            "model": {
                "target": "tests.fakes:DummyVLAModule",
                "state_dim": 2,
                "action_dim": 2,
                "action_horizon": 3,
            },
            "data": {},
            "train": {"resume_limit": -1},
        }
        with self.assertRaisesRegex(ValueError, "resume_limit"):
            validate_config(config)

    def test_recipe_merges_relative_bases_before_environment_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "recipes").mkdir()
            (root / "base.yaml").write_text(
                "schema_version: 1\ntask: infer\n"
                "model:\n  target: tests.fakes:DummyVLAModule\n"
                "  checkpoint: ${env:RECIPE_UNUSED_REQUIRED_PATH}\n"
                "  state_dim: 2\n  action_dim: 2\n  action_horizon: 3\n"
                "runtime:\n  device: cpu\n  fsdp:\n    enabled: true\n"
                "    transformer_layer_cls_to_wrap: [Block, Encoder1DBlock]\n"
                "inference:\n  seed: 42\n"
            )
            (root / "variant.yaml").write_text(
                "extends: base.yaml\nruntime:\n  fsdp:\n    enabled: false\n"
            )
            recipe = root / "recipes" / "task.yaml"
            recipe.write_text(
                "extends: ../variant.yaml\n"
                "model:\n  checkpoint: ${env:RECIPE_WEIGHTS,weights.pt}\n"
                "runtime:\n  fsdp:\n    transformer_layer_cls_to_wrap: [CustomBlock]\n"
                "inference:\n  seed: null\n"
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                config = load_config(recipe, ["model.action_horizon=8"], expected_task="infer")
            self.assertEqual(config.model.checkpoint, "weights.pt")
            self.assertEqual(config.model.action_horizon, 8)
            self.assertEqual(config.model.state_dim, 2)
            self.assertFalse(config.runtime.fsdp.enabled)
            self.assertEqual(config.runtime.fsdp.transformer_layer_cls_to_wrap, ["CustomBlock"])
            self.assertIsNone(config.inference.seed)
            self.assertEqual(config.exp.config_path, str(recipe))
            self.assertNotIn("extends", config)

            # Artifacts remain portable after both recipe and template disappear.
            resolved = root / "config_resolved.yaml"
            save_config(config, resolved)
            recipe.unlink()
            (root / "variant.yaml").unlink()
            (root / "base.yaml").unlink()
            self.assertEqual(load_config(resolved), config)

    def test_recipe_rejects_cycles_missing_bases_and_invalid_declarations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "a.yaml", root / "b.yaml"
            first.write_text("extends: b.yaml\n")
            second.write_text("extends: a.yaml\n")
            with self.assertRaisesRegex(ValueError, "Circular.*a.yaml.*b.yaml"):
                load_config(first)
            second.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "b.yaml"):
                load_config(first)
            for value in ("[]", "false", "null", '""'):
                first.write_text(f"extends: {value}\n")
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "one YAML"):
                    load_config(first)
            first.write_text("[]\n")
            with self.assertRaisesRegex(ValueError, "root must be a mapping"):
                load_config(first)

    def test_recipe_templates_do_not_leak_mutations_between_loads(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "examples/configs/train/pi05.yaml"
        first = load_config(source)
        first.runtime.fsdp.enabled = False
        self.assertEqual(load_config(source).runtime.fsdp.enabled, "auto")
        with self.assertRaisesRegex(ValueError, "command-line override"):
            load_config(source, ["extends=another.yaml"])


if __name__ == "__main__":
    unittest.main()
