import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dobot_nexus.core.config import Config
from dobot_nexus.core.experiment import Experiment, save_run_config
from dobot_nexus.training.bc_trainer import BCTrainer


class ExperimentTest(unittest.TestCase):
    def config(self, root):
        return Config(task="train", model=Config(name="dummy"),
                      exp=Config(name="shared", output_dir=root, auto_suffix=True))

    def test_rank_zero_shares_directory_before_any_worker_writes(self):
        with tempfile.TemporaryDirectory() as root:
            shared = []
            main = SimpleNamespace(is_main_process=True,
                                   broadcast_object=lambda value: (shared.append(value), value)[1])
            first = Experiment.from_config(self.config(root), runtime=main)
            worker = SimpleNamespace(is_main_process=False,
                                     broadcast_object=lambda value: shared.pop(0))
            with mock.patch("dobot_nexus.core.experiment.datetime") as clock, \
                 mock.patch("dobot_nexus.core.experiment.save_config") as save:
                second = Experiment.from_config(self.config(root), runtime=worker)
            clock.now.assert_not_called()
            save.assert_not_called()
            self.assertEqual(first.run_dir, second.run_dir)
            self.assertEqual(second.config.exp.run_dir, str(first.run_dir))
            self.assertTrue((second.run_dir / "config_resolved.yaml").is_file())
            self.assertEqual(len(list(Path(root).iterdir())), 1)

    def test_distributed_call_without_runtime_fails_before_creating_files(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, WORLD_SIZE="2"):
            with self.assertRaisesRegex(RuntimeError, "BCTrainer"):
                Experiment.from_config(self.config(root))
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_trainer_initializes_runtime_before_experiment(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = SimpleNamespace(is_main_process=True, broadcast_object=lambda value: value,
                                      end_training=mock.Mock())
            with mock.patch("dobot_nexus.training.bc_trainer.build_runtime", return_value=runtime):
                trainer = BCTrainer(self.config(root))
            self.assertIs(trainer.runtime, runtime)
            self.assertTrue((trainer.experiment.run_dir / "config_resolved.yaml").is_file())

    def test_directory_failure_is_reported_to_every_rank(self):
        with tempfile.TemporaryDirectory() as root:
            shared = []
            main = SimpleNamespace(is_main_process=True,
                                   broadcast_object=lambda value: (shared.append(value), value)[1])
            with mock.patch(
                "dobot_nexus.core.experiment.save_config", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(RuntimeError, "disk full"):
                    Experiment.from_config(self.config(root), runtime=main)
            worker = SimpleNamespace(is_main_process=False,
                                     broadcast_object=lambda value: shared.pop(0))
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                Experiment.from_config(self.config(root), runtime=worker)

    def test_fallback_config_writer_respects_experiment_lock(self):
        with tempfile.TemporaryDirectory() as root:
            config = self.config(root)
            with Experiment.from_config(config) as experiment:
                path = experiment.run_dir / "config_resolved.yaml"
                original = path.read_bytes()
                config.exp.name = "replacement"
                with self.assertRaisesRegex(
                    RuntimeError, r"^Another experiment writer holds the lock\.$"
                ):
                    save_run_config(config, experiment.run_dir)
                self.assertEqual(path.read_bytes(), original)
            save_run_config(config, experiment.run_dir)
            self.assertIn("replacement", path.read_text())

    def test_failed_config_refresh_keeps_previous_file_and_reports_error_on_each_rank(self):
        with tempfile.TemporaryDirectory() as root:
            config = self.config(root)
            experiment = Experiment.from_config(config)
            path = experiment.run_dir / "config_resolved.yaml"
            original = path.read_bytes()
            experiment.close()
            shared = []
            main = SimpleNamespace(is_main_process=True,
                                   broadcast_object=lambda value: (shared.append(value), value)[1])
            worker = SimpleNamespace(is_main_process=False,
                                     broadcast_object=lambda value: shared.pop(0))

            def fail_during_write(config, path):
                path.write_text("partial")
                raise OSError("disk full")

            with mock.patch("dobot_nexus.core.experiment.save_config",
                            side_effect=fail_during_write) as write:
                for runtime in (main, worker):
                    with self.assertRaisesRegex(RuntimeError, "disk full"):
                        save_run_config(config, experiment.run_dir, runtime=runtime)
                write.assert_called_once()
            self.assertEqual(path.read_bytes(), original)

    def test_failed_resume_keeps_previous_config_and_releases_writer(self):
        from tests.test_checkpoint_resume import _config

        with tempfile.TemporaryDirectory() as root:
            config = _config(root, name="resume", max_steps=1)
            checkpoint = BCTrainer(config).run().checkpoint
            path = Path(config.exp.run_dir) / "config_resolved.yaml"
            original = path.read_bytes()
            config.train.resume_from = checkpoint
            config.optim.lr *= 2
            with self.assertRaisesRegex(ValueError, "incompatible"):
                BCTrainer(config).run()
            self.assertEqual(path.read_bytes(), original)
            with Experiment.from_config(config) as retry:
                self.assertFalse(retry.resolved_config_written)
